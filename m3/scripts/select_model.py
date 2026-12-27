"""CPU-only offline ranking. A recommendation is relative, not a pass certificate."""
import json
import os
from pathlib import Path
import sys


def publish(path, general, line, starts=None):
    import fcntl
    folder = path.parent / "validation"
    folder.mkdir(exist_ok=True)
    result = dict(model=path.name, score=line["score"], regression=general["issues"],
                  issues=line["issues"])
    result["eligible"] = (not result["regression"] and not
                          {"fell", "stairs"}.intersection(result["issues"]))
    if starts:
        result["onset_score"] = starts["score"]
        result["score"] += 2*starts["score"]
        if any(max(t["leg_x95"]) > 15 for t in starts["trials"]):
            result["issues"] = [*result["issues"],"stride_axis"]
        if any(t["stall"] > 0 or t["delay"] > .7 for t in starts["trials"] if t["mode"]=="initial"):
            result["issues"] = [*result["issues"],"onset"]
            result["eligible"] = False
    result["passed"] = result["eligible"] and not result["issues"]

    def write(file, value):
        tmp = file.with_suffix(".tmp")
        tmp.write_text(value)
        tmp.replace(file)

    with (folder / "ranking.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        ranking = folder / "ranking.json"
        rows = json.loads(ranking.read_text()) if ranking.exists() else {}
        rows[path.name] = result
        write(ranking, json.dumps(rows, indent=2, allow_nan=False))
        options = [r for r in rows.values() if r["eligible"] and (path.parent/r["model"]).is_file()]
        preferred = folder / "recommended.txt"
        if options:
            best = min(options, key=lambda r: (not r["passed"], r["score"]))
            write(preferred, best["model"] + "\n")
            print("Best eligible checkpoint in this run", best, flush=True)
        else:
            preferred.unlink(missing_ok=True)
            print("No eligible checkpoint", flush=True)


def enqueue(checkpoint):
    import subprocess
    path = Path(checkpoint).resolve()
    if not path.stem.removeprefix("model_").isdigit() or os.getenv("M3_AUTO_EVALUATE",os.getenv("M3_V32_EVALUATE")) != "1":
        return
    folder = path.parent / "validation"
    folder.mkdir(exist_ok=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    with (folder / f"{path.stem}.log").open("a") as stream:
        subprocess.Popen([sys.executable, "-u", str(Path(__file__).resolve()), str(path)],
                         stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                         start_new_session=True, env=env)


def evaluate(path):
    import multiprocessing as mp
    import torch
    from evaluate import report
    from bench_line import measure
    torch.set_num_threads(1)
    from bench_onset import measure_starts
    from evaluate import Actor
    starts = None
    with mp.get_context("fork").Pool(3) as pool:
        if Actor(path).version in (33,34,35):
            starts = measure_starts(path,pool,(1.1,.8,1.4))
            out = path.parent/"validation"
            out.mkdir(exist_ok=True)
            (out/f"{path.stem}_starts_stress.json").write_text(json.dumps(starts,indent=2,allow_nan=False))
        line = measure(path, pool, [(1.1, 0), (.8, 48), (1.4, 104), (1.1, 168)])
    folder = path.parent / "validation"
    folder.mkdir(exist_ok=True)
    (folder / f"{path.stem}_stress.json").write_text(json.dumps(line, indent=2, allow_nan=False))
    general = report(path)
    publish(path, general, line, starts)


if __name__ == "__main__":
    os.nice(8)
    evaluate(Path(sys.argv[1]).resolve())
