"""Build a deployable M3 package from a model directory. No SSH or motor access."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
JETSON = ROOT / "m3/runtime/deploy/jetson"


def digest(path):
    with path.open("rb") as stream:
        return sha256(stream.read()).hexdigest()


def checksums(folder, paths):
    return "".join(f"{digest(p)}  {p.relative_to(folder)}\n" for p in sorted(paths))


def verify(path, expected):
    if digest(path) != expected:
        raise ValueError(f"Release mismatch: {path.name}")


def build(model, out):
    contract = json.loads((model / "release.json").read_text())
    hashes = contract.pop("sha256")
    extra = contract.pop("source", {})
    checkpoint = model / contract["checkpoint"]
    onnx = model / "policy.onnx"
    for path in (checkpoint, onnx):
        verify(path, hashes[path.name])

    offline, shadow, runtime = (out / name for name in ("offline", "shadow", "runtime"))

    def run(script, *args):
        subprocess.run([sys.executable, "-B", HERE / script, *args], cwd=ROOT, check=True)

    run("build_offline.py", checkpoint, ROOT / "m3/config/base.yaml", offline)
    verify(offline / "mapping.json", hashes["mapping.json"])
    cfg = json.loads((offline / "mapping.json").read_text())
    if any(cfg[k] != contract[k] for k in ("checkpoint", "profile", "turn_threshold")):
        raise ValueError(f"{contract.get('label', model.name)} contract does not match hardware map")
    shutil.copyfile(onnx, offline / onnx.name)
    (offline / "SHA256SUMS").write_text(checksums(offline, offline.iterdir()))
    run("package_shadow.py", shadow)
    run("capture_shadow.py", checkpoint, offline, shadow)
    monitor = shadow / "monitor"
    monitor.mkdir()
    for name in ("live_inputs.py", "live_shadow.py"):
        shutil.copyfile(JETSON / name, monitor / name)
    runtime.mkdir()
    for source in (JETSON / "runtime").glob("*.py"):
        shutil.copyfile(source, runtime / source.name)
    launcher = out / "start_real.sh"
    shutil.copyfile(JETSON / "runtime/start_real.sh", launcher)
    launcher.chmod(0o755)
    (out / "deploy.json").write_text(json.dumps(contract, indent=2) + "\n")
    source = dict(path=str(checkpoint.relative_to(ROOT)), sha256=hashes[checkpoint.name],
                  profile=cfg["profile"], **extra)
    (out / "source.json").write_text(json.dumps(source, indent=2) + "\n")
    (out / "MANIFEST").write_text(checksums(out, (p for p in out.rglob("*") if p.is_file())))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="Model folder containing release.json")
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    dest = args.dest.absolute()
    if dest.exists() or dest.is_symlink():
        parser.error(f"Choose a new destination. Already exists: {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp) / "package"
        stage.mkdir()
        build(args.model.absolute(), stage)
        stage.rename(dest)
    print(f"Built {dest}")


if __name__ == "__main__":
    main()
