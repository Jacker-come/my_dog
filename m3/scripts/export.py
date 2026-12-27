"""Export a normalized, action-clipped M3-Blind actor for deployment."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import onnx
from onnx.reference import ReferenceEvaluator
import torch

from m3.runtime.deploy.policy import Actor
from m3.runtime.deploy.scene import ACTION_NAMES, JOINTS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    dest = args.output or args.checkpoint.with_suffix(".onnx")
    if dest.suffix != ".onnx":
        parser.error("output must end with .onnx")
    actor = Actor(args.checkpoint)
    inputs = torch.randn(1, 315, generator=torch.Generator().manual_seed(123))
    import io
    buf = io.BytesIO()
    torch.onnx.export(actor, inputs, buf, input_names=["observations"],
                      output_names=["actions"], opset_version=17, dynamo=False)
    model = onnx.load_model_from_string(buf.getvalue())
    onnx.helper.set_model_props(model, {
        "lateral_handover": str(actor.lateral_handover),
        "velocity_profile": actor.profile, "task": actor.task, "turn_threshold": str(actor.turn_threshold), "history": "5 frames per term, oldest first",
        "action_order": ",".join(ACTION_NAMES), "joint_observation_order": ",".join(JOINTS),
        "normalization": "embedded", "control_dt": "0.02",
        "leg_position_scale": "0.5", "wheel_velocity_scale": "10",
    })
    onnx.checker.check_model(model)
    runtime = ReferenceEvaluator(model)
    for x in (inputs, inputs*actor.std + actor.mean, torch.zeros_like(inputs)):
        actual = runtime.run(None, {"observations": x.numpy()})[0]
        np.testing.assert_allclose(actual, actor(x).detach().numpy(), atol=2e-5, rtol=2e-5)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("xb") as f:
        f.write(model.SerializeToString())
    print(f"Validated {actor.task} 315 -> 16: {dest}")


if __name__ == "__main__":
    main()
