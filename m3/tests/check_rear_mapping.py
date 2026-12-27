"""File-only test of rear hip conventions in an isolated V33 package copy."""
import argparse
import importlib.util
import json
import hashlib
from pathlib import Path
import shutil
import sys
import tempfile
import types

import numpy as np


def disabled(*args, **kwargs):
    raise RuntimeError("Hardware transport disabled in this test")


def check(package, report, fixtures=None, onnx=None):
    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root))
    from m3.scripts.deploy_pack.rear_candidate import candidate
    stub = types.ModuleType("live_inputs")
    for name in ("Inputs", "Pad", "request", "classify", "write_all"):
        setattr(stub, name, disabled)
    stub.Inputs = type("DisabledInputs", (), {"__init__": disabled})
    sys.modules["live_inputs"] = stub
    with tempfile.TemporaryDirectory() as temp:
        base = Path(temp)
        shutil.copytree(package / "shadow", base / "shadow")
        runtime = base / "runtime" / "m3.py"
        runtime.parent.mkdir()
        shutil.copyfile(root / "m3/runtime/deploy/jetson/runtime/m3.py", runtime)
        spec = importlib.util.spec_from_file_location("offline_runtime", runtime)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        actor = module.Actor(package / "offline")
        config = candidate(actor.cfg)
        if fixtures:
            if json.loads((fixtures / "mapping.json").read_text()) != config:
                raise ValueError("Fixture configuration mismatch")
            folder = base / "offline"
            folder.mkdir()
            config["checkpoint"] = onnx.stem + ".pt"
            (folder / "mapping.json").write_text(json.dumps(config))
            shutil.copyfile(onnx, folder / "policy.onnx")
            (folder / "SHA256SUMS").write_text("".join(
                hashlib.sha256((folder / n).read_bytes()).hexdigest() + "  " + n + "\n"
                for n in ("mapping.json", "policy.onnx")))
            actor = module.Actor(folder)
        else:
            actor.cfg = config
        rows = actor.cfg["motors"]
        for name in ("flat", "stairs", "ramp", "turn"):
            path = base / "shadow" / (name + ".npz")
            if fixtures:
                shutil.copyfile(fixtures / path.name, path)
                continue
            with np.load(path, allow_pickle=False) as f:
                arrays = dict(f)
            # Synthetic raw position, rate and torque only. Keep all expected
            # policy inputs, outputs and control events unchanged.
            arrays["raw"][:, [9, 13, 25, 29, 41, 45]] *= -1
            np.savez(path, **arrays)
        for slot in (8, 12):
            rows[slot]["sign"] = 1
            try:
                module.check(actor)
            except ValueError as exc:
                if str(exc) != "motor sign mismatch":
                    raise
            else:
                raise AssertionError("Single-hip sign fault went undetected")
            rows[slot]["sign"] = -1
        module.check(actor)
        report.write_text(json.dumps({"simulation_only": True,
                                      "candidate_signs": {r["name"]: r["sign"] for r in rows}},
                                     indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("--fixtures", type=Path)
    parser.add_argument("--onnx", type=Path)
    args = parser.parse_args()
    if bool(args.fixtures) != bool(args.onnx):
        parser.error("Pass both --fixtures and --onnx")
    check(args.package.resolve(), args.report, args.fixtures, args.onnx)
