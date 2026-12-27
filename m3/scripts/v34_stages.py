"""Gated offline PPO experiments. Never opens a robot connection or replaces R65."""

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "logs/m3/precision"
SCRIPTS = ROOT / "m3/scripts"
TEACHER = ROOT / "m3/models/v34/lateral_teacher.pt"


def assess(path):
    out = path.parent / "validation"

    def read(name):
        return json.loads((out / name).read_text())

    ranking = read("ranking.json")[path.name]
    trial = read(path.stem + "_stress.json")
    if not ranking["eligible"]:
        return None
    x = max(t["max_x"] for t in trial["trials"])
    yaw = max(t["max_yaw"] for t in trial["trials"])
    stairs = trial["stairs"]["peak_side_m"]
    print(
        path,
        "score",
        ranking["score"],
        "max drift m",
        x,
        "max yaw deg",
        yaw,
        "stair drift m",
        stairs,
        "remaining",
        ranking["issues"],
        flush=True,
    )
    # Advancement is a relative comparison with R65, not field acceptance.
    if (
        len(trial["trials"]) == 8
        and ranking["score"] < 23.58
        and x <= 0.25
        and yaw <= 9.94
        and stairs <= 0.05
    ):
        return ranking["score"]
    return None


def metrics(path):
    """Use identical legacy scores, plus per-leg and attitude diagnostics."""
    out = path.parent / "validation"

    def read(suffix):
        return json.loads((out / f"{path.stem}{suffix}.json").read_text())

    trials = read("_stress")
    starts = read("_starts_stress")["trials"]
    general = read("")
    ranking = json.loads((out / "ranking.json").read_text())[path.name]
    return {
        "score": ranking["score"],
        "drift_cm": 100 * max(t["max_x"] for t in trials["trials"]),
        "yaw_deg": max(t["max_yaw"] for t in trials["trials"]),
        "stairs_cm": 100 * trials["stairs"]["peak_side_m"],
        "roll_deg": max(t["roll_rms"] for t in trials["trials"]),
        "leg_x_mm": max(max(t["leg_x95"]) for t in starts),
        "weak_lift_mm": min(
            min(general[k]["clearance_mm"])
            for k in ("left", "right", "turn_left", "turn_right")
        ),
        "cycles": sum(
            sum(general[k]["cycles"])
            for k in ("left", "right", "turn_left", "turn_right")
        ),
    }


def choose(paths, incumbent=None):
    baseline = metrics(incumbent) if incumbent else None
    good = []
    for p in paths:
        score = assess(p)
        if score is None:
            continue
        if baseline:
            row = metrics(p)
            # Never promote a weaker long-run checkpoint just because it beats R65.
            if (
                score >= baseline["score"]
                or row["drift_cm"] > baseline["drift_cm"]
                or row["yaw_deg"] > baseline["yaw_deg"]
                or row["stairs_cm"] > baseline["stairs_cm"] + 0.5
                or row["roll_deg"] > baseline["roll_deg"] + 0.15
                or row["leg_x_mm"] > baseline["leg_x_mm"] + 1
                or row["weak_lift_mm"] < baseline["weak_lift_mm"] - 1
                or row["cycles"] < baseline["cycles"]
            ):
                print("Keeping prior candidate over", p, row, flush=True)
                continue
        good.append((score, p))
    return min(good)[1] if good else None


def run(args, log, env):
    with log.open("x") as stream:
        subprocess.run(
            args, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=True, env=env
        )


def train(folder, stage, source, count, steps, lr, save):
    label = f"m3_v34_{folder.name}_{stage}"
    print(
        datetime.now(),
        label,
        "initial",
        source,
        "envs",
        count,
        "iterations",
        steps,
        "lr",
        lr,
        flush=True,
    )
    env = dict(
        os.environ,
        BASE_CKPT=str(source),
        LR=str(lr),
        SAVE=str(save),
        M3_AUTO_EVALUATE="0",
        M3_PYTHON=sys.executable,
    )
    run(
        ["bash", SCRIPTS / "train_v34.sh", str(count), str(steps), label],
        folder / (stage + ".log"),
        env,
    )
    (directory,) = RUNS.glob("*_" + label)
    final = directory / f"model_{steps - 1}.pt"
    if not final.exists():
        raise RuntimeError("Incomplete stage, refusing to start another run")
    return final


def evaluate(folder, path):
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
    )
    log = folder / (path.parent.name + "_" + path.stem + ".log")
    run([sys.executable, SCRIPTS / "select_model.py", path], log, env)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "baseline_run", type=Path, help="Completed and scored 512 x 200 V34 run"
    )
    ap.add_argument("--long-envs", choices=(2048, 4096), type=int, default=2048)
    args = ap.parse_args()
    folder = ROOT / "logs/validation/v34" / datetime.now().strftime("%m%d_%H%M%S")
    folder.mkdir(parents=True, exist_ok=False)
    print("Stage logs", folder, flush=True)
    run_dir = args.baseline_run.resolve()
    if not run_dir.is_relative_to(RUNS) or "v34" not in run_dir.name:
        ap.error("Expected a V34 training directory")
    source = choose([run_dir / f"model_{i}.pt" for i in (100, 199)])
    if source is None:
        p = train(folder, "retry", TEACHER, 512, 200, 2e-7, 100)
        options = [p.with_name("model_100.pt"), p]
        for option in options:
            evaluate(folder, option)
        source = choose(options)
    for name, count, steps, lr, save in [
        ("medium", 1024, 500, 2e-7, 250),
        ("verify", 1024, 1000, 1e-7, 500),
        ("long", args.long_envs, 10000, 5e-8, 500),
    ]:
        if source is None:
            print("HOLD: no checkpoint met the baseline comparison", flush=True)
            return
        (folder / "last_qualified.txt").write_text(str(source) + "\n")
        end = train(folder, name, source, count, steps, lr, save)
        choices = [end] if name == "long" else [end.with_name(f"model_{save}.pt"), end]
        for path in choices:
            evaluate(folder, path)
        source = choose(choices, incumbent=source)
    if source:
        (folder / "qualified_final.txt").write_text(str(source) + "\n")
    print("Final comparison", source, flush=True)


if __name__ == "__main__":
    main()
