"""Run M3-Blind in the standalone deployment simulator."""
import argparse
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import torch
from m3.runtime.deploy.scene import Scene
from m3.runtime.deploy.controller import Controller
from m3.runtime.deploy.policy import Actor
from m3.runtime.deploy.viewer import Viewer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-file", type=Path, required=True)
    parser.add_argument("--spawn", type=int, choices=[1,2,3], default=1)
    parser.add_argument("--follow-camera", action="store_true")
    parser.add_argument("--sensors", action="store_true", help="Use estimated feedback instead of simulator truth")
    args = parser.parse_args()
    torch.set_num_threads(1)
    actor = Actor(args.checkpoint_file)
    controller = Controller(Scene(args.sensors), actor, args.spawn)
    follow = args.follow_camera or os.getenv("ROBOT_REPLAY_FOLLOW_CAMERA") == "1"
    Viewer(controller, args.checkpoint_file, follow).run()


if __name__ == "__main__":
    main()
