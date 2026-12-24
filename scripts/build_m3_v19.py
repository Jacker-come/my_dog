"""Create an inference-only V19 package from the calibrated V18 weights."""
from pathlib import Path
import hashlib
import sys
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from common.snapshot import write_snapshot

SOURCE = ROOT / "logs/m3/precision/2026-12-21_21-32-13_check_m3_v18_support/model_50.pt"
# Pitch sine, wheel error (rad/s), calf spread, front sweep per policy tick,
# front offset, fold, rear mixing, damping, reach, positive-yaw wheel trim.
PARAMETERS = [.065, 1.4, .32, .07, .20, 1.1, .08, .65, .38, -.08]


def build(dest):
    state = torch.load(SOURCE, map_location="cpu", weights_only=True)
    info = dict(state["infos"])
    assert info["m3_task"] == "M3-Precision" and info["turn_threshold"] == .08
    info.update(rolling_v19=PARAMETERS, source=str(SOURCE.relative_to(ROOT)),
                source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest())
    dest.mkdir(parents=True,exist_ok=True)
    with (dest/SOURCE.name).open("xb") as f:
        torch.save(dict(actor_state_dict=state["actor_state_dict"], infos=info),f)
    write_snapshot(dest.absolute(),extra=info)
    print(dest/SOURCE.name)


if __name__ == "__main__":
    build(Path(sys.argv[1]))
