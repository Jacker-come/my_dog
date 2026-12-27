"""Screen confirmed V35 gait improvements and advance only the current stage."""

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "logs/m3/precision"
LOGS = ROOT / "logs/validation/v35"
DOC = Path.home() / "桌面/V31-V33变更交接.md"


def record(text):
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(now, text, flush=True)
    if DOC.is_file():
        with DOC.open("a", encoding="utf-8") as f:
            f.write(f"\n- {now} {text}\n")


def read(path):
    return json.loads(path.read_text())


def metrics(p, gait):
    out = p.parent / "validation"
    ranking = read(out / "ranking.json")[p.name]
    stress = read(out / (p.stem + "_stress.json"))
    starts = read(out / (p.stem + "_starts_stress.json"))["trials"]
    held = read(gait)
    rows = stress["trials"] + [
        dict(t, sign=sign)
        for t, sign in zip(held["holdout"], (1, -1, 1, -1), strict=True)
    ]
    motions = held["motion"]
    assert len(rows) == 12 and len(motions) == 4 and len(starts) == 24
    if any("failed" in t for t in rows + motions):
        return {"qualified": False, "reason": "回归或起步测试失败"}
    drift = max(t["max_x"] for t in rows) * 100
    avg = mean(t["max_x"] for t in rows) * 100
    yaw = max(t["max_yaw"] for t in rows)
    roll = max(t["roll_rms"] for t in rows)
    stairs = stress["stairs"]["peak_side_m"] * 100
    left, right = [t["radius"] * 100 for t in motions[2:]]
    pivot = max(left, right)
    # A single lucky contact does not count as a repeatable gait.
    by_direction = [sum(n >= 2 for n in t["cycles"]) for t in motions]
    coverage = sum(by_direction)
    quality = mean(min(t["quality"]) for t in motions)
    skew = max(max(t["leg_x95"]) for t in starts)
    speed = max(abs(t["vy"] - 0.3 * t["sign"]) for t in rows)
    # Promotion to further optimization is separate from final acceptance.
    stable = (
        ranking["eligible"]
        and stress["stairs"]["passed"]
        and stairs <= 5
        and drift <= 30
        and avg <= 16
        and yaw <= 9.94
        and roll <= 3.75
        and pivot <= 14
        and skew <= 29
        and speed <= 0.09
        and quality >= 0.12
    )
    ok = stable and min(by_direction) >= 1
    target = (
        ok
        and drift <= 15
        and yaw <= 5
        and roll <= 2
        and stairs <= 4
        and pivot <= 10
        and coverage == 16
        and speed <= 0.03
        and skew <= 15
    )
    score = (
        drift / 15
        + avg / 10
        + yaw / 5
        + roll / 2
        + stairs / 4
        + pivot / 10
        + skew / 15
        + speed / 0.05
        + ranking["onset_score"] / 7
        - 4 * quality
        - coverage / 4
    )
    return {
        "qualified": ok,
        "stable": stable,
        "regression": ranking["regression"],
        "onset_failed": "onset" in ranking["issues"],
        "directions": by_direction,
        "target": target,
        "score": score,
        "drift": drift,
        "avg": avg,
        "yaw": yaw,
        "roll": roll,
        "stairs": stairs,
        "left": left,
        "right": right,
        "skew": skew,
        "speed": speed,
        "coverage": coverage,
        "quality": quality,
    }


def report(p, gait):
    m = metrics(p, gait)
    dest = gait.with_name("summary_" + gait.stem + ".json")
    dest.write_text(json.dumps({"model": str(p), **m}, indent=2, allow_nan=False))
    msg = f"{p.parent.name}/{p.name} "
    if "score" in m:
        msg += (
            f"12 组最差漂移 {m['drift']:.2f} cm，偏航 {m['yaw']:.2f}°，横滚 {m['roll']:.2f}°，"
            f"楼梯侧偏 {m['stairs']:.2f} cm，左右转漂移 {m['left']:.2f}/{m['right']:.2f} cm，"
            f"重复达标跨步 {m['coverage']}/16，左右移与左右转各 {m['directions']}，短训筛选{'通过' if m['qualified'] else '未通过'}，"
            f"最终目标{'通过' if m['target'] else '未达到'}。"
        )
    else:
        msg += m["reason"]
    record(msg)
    return m


def run(args, log, **env):
    with log.open("a") as f:
        subprocess.run(
            args,
            cwd=ROOT,
            stdout=f,
            stderr=subprocess.STDOUT,
            check=True,
            env={
                **os.environ,
                "CUDA_VISIBLE_DEVICES": "",
                "OMP_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
                **env,
            },
        )


def evaluate(p, folder, src):
    i = p.stem.split("_")[-1]
    log = folder / f"select_{i}.log"
    gait = folder / f"gait_{i}.json"
    run([sys.executable, "m3/tests/check_v35.py", src, p], log)
    run([sys.executable, "m3/scripts/select_model.py", p], log)
    run([sys.executable, "m3/tests/bench_v35.py", p, gait], log)
    run(
        [
            sys.executable,
            "m3/scripts/export.py",
            p,
            "--output",
            folder / (p.stem + ".onnx"),
        ],
        log,
    )
    return report(p, gait)


def train(root, name, src, count, steps, lr, profile):
    folder = root / name
    folder.mkdir()
    label = f"m3_v35_{root.name}_{name}"
    save = min(steps // 2, 500)
    record(
        f"{label} 从 {src.parent.name}/{src.name} 启动 {count} 环境 × {steps} 轮，学习率 {lr}，训练配置 {profile}。"
    )
    run(
        ["bash", "m3/scripts/train_v35.sh", str(count), str(steps), label],
        folder / "train.log",
        CUDA_VISIBLE_DEVICES="0",
        BASE_CKPT=str(src),
        M3_PYTHON=sys.executable,
        LR=str(lr),
        SAVE=str(save),
        M3_AUTO_EVALUATE="0",
        M3_GAIT_PROFILE=profile,
        OMP_NUM_THREADS="2",
    )
    (directory,) = RUNS.glob("*_" + label)
    end = directory / f"model_{steps - 1}.pt"
    if not end.is_file():
        raise RuntimeError(f"Incomplete training {directory}")
    return [
        (p, evaluate(p, folder, src))
        for p in (directory / f"model_{steps // 2}.pt", end)
    ]


def advance(row, stage, prior=None):
    if (
        not row.get("qualified")
        or len(row.get("directions", [])) != 4
        or min(row["directions"]) < 1
        or sum(row["directions"]) != row["coverage"]
    ):
        return False
    required = {"probe": 4, "medium": 8, "verify": 12, "integrate": 16, "long": 16}[
        stage
    ]
    if row["coverage"] < required:
        return False
    if prior and (
        row["coverage"] < prior["coverage"]
        or row["drift"] > prior["drift"] + 1
        or row["yaw"] > prior["yaw"] + 0.3
        or row["roll"] > prior["roll"] + 0.05
        or row["stairs"] > prior["stairs"] + 0.5
    ):
        return False
    if (
        prior
        and row["coverage"] == prior["coverage"]
        and row["score"] >= prior["score"]
    ):
        return False
    if stage in ("integrate", "long"):
        return row["target"]
    return True


def select(results, stage, prior=None):
    options = [(p, m) for p, m in results if advance(m, stage, prior)]
    return min(
        options, key=lambda pair: (-pair[1]["coverage"], pair[1]["score"]), default=None
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "candidate", type=Path, help="Trained V35 policy with standard evaluation files"
    )
    ap.add_argument("gait", type=Path, help="Independent per-leg evaluation JSON")
    ap.add_argument("--profile", choices=("stride", "cadence"), required=True)
    args = ap.parse_args()
    src = args.candidate.resolve()
    if (
        not src.is_relative_to(RUNS)
        or "v35" not in src.parent.name
        or not src.is_file()
    ):
        ap.error("Expected a saved V35 checkpoint inside logs/m3/precision")
    if read(args.gait).get("checkpoint") != str(src):
        ap.error("Require a new bench_v35 run on this checkpoint")
    row = report(src, args.gait.resolve())
    if not advance(row, "probe"):
        record(
            "HOLD 四个方向必须各有一条腿至少两次完整达标，且通过基础回归。返回短训诊断。"
        )
        return
    root = LOGS / datetime.now().strftime("%m%d_%H%M%S")
    root.mkdir(parents=True)
    (LOGS / "current.txt").write_text(str(root) + "\n")
    for stage, count, steps, lr in [
        ("medium", 1024, 500, 1e-6),
        ("verify", 1024, 1000, 5e-7),
        ("integrate", 2048, 3000, 2e-7),
        ("long", 2048, 10000, 1e-7),
    ]:
        (root / "best_candidate.txt").write_text(str(src) + "\n")
        results = train(root, stage, src, count, steps, lr, args.profile)
        chosen = select(results, stage, row)
        if not chosen:
            record(
                f"HOLD {stage} 核心指标未达到晋级条件，保留上阶段模型，不复用旧候选扩训。"
            )
            return
        src, row = chosen
        record(f"{stage} 通过，晋级模型 {src}。")
    (root / "accepted.txt").write_text(str(src) + "\n")
    (root / "best_candidate.txt").write_text(str(src) + "\n")
    record("长训与复测结束，未部署实机。")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        record(f"V35 训练异常退出 {exc!r}")
        raise
