"""Create an inference-only V20 package from the calibrated V19 weights."""
from pathlib import Path
import hashlib
import sys
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from common.snapshot import write_snapshot

SOURCE = ROOT / "logs/m3/precision/2026-12-21_21-56-11_m3_v19_rolling/model_50.pt"
# Hub cap, reach, return rate, hub floor, damping, speed gain, yaw ramp gain, forward damping.
PARAMETERS = [.675, .378, .106, .088, 1.283, 8., 2., 5.]


def build(dest):
    state = torch.load(SOURCE, map_location="cpu", weights_only=True)
    info = dict(state["infos"])
    assert info["m3_task"] == "M3-Precision" and info["turn_threshold"] == .08
    assert "rolling_v19" in info
    info.update(stride_v20=PARAMETERS, source=str(SOURCE.relative_to(ROOT)),
                source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest())
    dest.mkdir(parents=True,exist_ok=True)
    with (dest/SOURCE.name).open("xb") as f:
        torch.save(dict(actor_state_dict=state["actor_state_dict"], infos=info),f)
    write_snapshot(dest.absolute(),extra=info)
    print(dest/SOURCE.name)


if __name__ == "__main__":
    build(Path(sys.argv[1]))
