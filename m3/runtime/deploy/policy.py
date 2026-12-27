"""M3-Blind 63 x 5 observations, in MJLab term-major order."""
import torch
from torch import nn

from .rolling import rolling_policy
from .stride import stride_policy
from .history import History as NumpyHistory
from .model_config import TURN_THRESHOLD


class Actor(nn.Module):
    def __init__(self, path):
        super().__init__()
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        info = checkpoint.get("infos") or {}
        self.version = info.get("m3_version")
        self.lateral_handover = float(info.get("lateral_handover",1.))
        if not .55 <= self.lateral_handover <= 1.:
            raise ValueError("invalid lateral handover duration")
        self.turn_threshold = info.get("turn_threshold", TURN_THRESHOLD)
        self.profile = info.get("velocity_profile", "raw")
        self.task = info.get("m3_task", "M3-Blind")
        rolling = None
        if "rolling_v19" in info:
            cfg = torch.tensor(info["rolling_v19"], dtype=torch.float32)
            if self.task != "M3-Precision" or cfg.shape != (10,) or not cfg.isfinite().all():
                raise ValueError("invalid V19 calibration")
            rolling = cfg.unsqueeze(0)
        self.register_buffer("rolling", rolling)
        stride = None
        if "stride_v20" in info:
            cfg = torch.tensor(info["stride_v20"], dtype=torch.float32)
            if rolling is None or cfg.shape != (8,) or not cfg.isfinite().all():
                raise ValueError("invalid V20 calibration")
            stride = cfg.unsqueeze(0)
        self.register_buffer("stride", stride)
        state = checkpoint["actor_state_dict"]
        self.register_buffer("mean", state["obs_normalizer._mean"])
        self.register_buffer("std", state["obs_normalizer._std"])
        self.mlp = nn.Sequential(nn.Linear(315, 256), nn.ELU(), nn.Linear(256, 128),
                                 nn.ELU(), nn.Linear(128, 64), nn.ELU(), nn.Linear(64, 16))
        self.mlp.load_state_dict({k[4:]: v for k, v in state.items() if k.startswith("mlp.")})
        self.eval()

    def forward(self, x):
        act = self.mlp((x - self.mean) / (self.std + .01)).clamp(-1., 1.)
        if self.rolling is not None:
            act = rolling_policy(x, act, self.rolling)
        return act if self.stride is None else stride_policy(x, act, self.stride)


class History(NumpyHistory):
    def observe(self, scene, cmd, last):
        return torch.from_numpy(super().observe(scene, cmd, last))
