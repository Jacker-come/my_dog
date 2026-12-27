"""Verify the R65 release with synthetic sensors only. No Jetson drivers needed."""
import argparse
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import types


def disabled(*args, **kwargs):
    raise RuntimeError("Physical I/O disabled in R65 verification")


def check(folder):
    subprocess.run(["sha256sum", "--quiet", "-c", "MANIFEST"], cwd=folder, check=True)
    for script in ("offline/verify_offline.py", "shadow/test_shadow.py"):
        subprocess.run([sys.executable, "-B", folder / script], check=True)
    stub = types.ModuleType("live_inputs")
    for name in ("Pad", "request", "classify", "write_all"):
        setattr(stub, name, disabled)
    stub.Inputs = type("DisabledInputs", (), {"__init__": disabled})
    sys.modules["live_inputs"] = stub
    spec = importlib.util.spec_from_file_location("r65_runtime", folder / "runtime/m3.py")
    runtime = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runtime)
    actor = runtime.Actor(folder / "offline")
    profile = "m3_rear_outward_minus_plus"
    if actor.cfg.get("profile") != profile or actor.cfg.get("simulation_only"):
        raise ValueError("Expected the field-verified motor profile")
    contract = json.loads((folder / "deploy.json").read_text())
    if contract["profile"] != profile or contract["checkpoint"] != actor.cfg["checkpoint"]:
        raise ValueError("Wrong deployment contract")
    runtime.check_motor_map(actor.cfg)
    for slot in range(16):
        bad = deepcopy(actor.cfg)
        bad["motors"][slot]["sign"] *= -1
        try:
            runtime.check_motor_map(bad)
        except ValueError as exc:
            if str(exc) != "motor sign mismatch":
                raise
        else:
            raise AssertionError(f"Accepted reversed motor slot {slot}")
    print("All 16 single-axis sign errors rejected")
    runtime.check(actor)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    check(parser.parse_args().package.resolve())
