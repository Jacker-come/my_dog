"""Original V31 sampling and explicit ground-shuffle training recipe."""
import os
import torch
from ..training.precision import PrecisionJoystick, PrecisionCfg
from . import shuffle



class V31Joystick(PrecisionJoystick):
    """Precision joystick that spends more time on pure sideways and turning commands."""

    def _resample_command(self, env_ids):
        PrecisionJoystick._resample_command(self, env_ids)
        count = len(env_ids)
        draw = torch.rand((count, 3), device=self.device)
        command = self.desired[env_ids]
        pure_x = (command[:, 0].abs() > 0.03) & (command[:, 1:].abs().amax(1) < 0.03)
        sustained_forward = pure_x & (self.time_left[env_ids] > 20.0)
        standing = command.abs().amax(1) < 0.03
        # Keep straight/reverse sampling; only use half of long forward holds
        # and half of standing samples for extra side/turn practice.
        convert = (standing | sustained_forward) & (draw[:, 0] < 0.5)
        if convert.any():
            ids = env_ids[convert]
            lateral = draw[:, 1][convert] < 0.5
            sign = torch.where(draw[:, 2][convert] < 0.5, -1.0, 1.0)
            goal = torch.zeros_like(command[convert])
            goal[:, 1] = torch.where(lateral, sign, 0.0) * 0.30
            goal[:, 2] = torch.where(lateral, 0.0, sign) * 0.30
            self.desired[ids] = goal
            self.time_left[ids] = 4.0 + 3.0 * draw[:, 0][convert]
            self.pause_at[ids] = -1.0
            self.reanchor[ids] = True



class ShuffleCfg(PrecisionCfg):
    def build(self, env):
        return V31Joystick(self, env)


def rewards():
    from .builder import shared_rewards, term
    return {
        **shared_rewards(),
        "v31_velocity_error": term(shuffle.velocity_error, -1.0),
        "v31_flat_progress": term(shuffle.flat_progress, 6.0),
        "v31_shuffle_effort": term(shuffle.shuffle_effort, 5.0),
        "v31_flat_contact_hold": term(shuffle.flat_contact_hold, -2.5),
        "v31_leg_direction": term(shuffle.leg_direction, -1.5),
        "v31_lateral_yaw_drift": term(shuffle.lateral_yaw_drift, -1.2),
        "v31_limb_phase_balance": term(shuffle.limb_phase_balance, 2.5),
        "v31_straight_posture": term(shuffle.straight_posture, -2.5),
        "v31_turn_drift": term(shuffle.turn_drift, -5.0),
        "v31_pivot_start": term(shuffle.pivot_start, -2.0),
        "v31_wheel_reliance": term(shuffle.wheel_reliance, -20.0),
        "v31_jitter": term(shuffle.jitter, -0.8),
        "v31_flat_tilt": term(shuffle.flat_tilt, -1.5),
    }


def recipe():
    from .builder import Recipe
    from ..training.transfer import TransferLegCfg, TransferWheelCfg
    from common.scene.terrain import missed_stair_corridor
    zero = os.environ.get("M3_V31_ZERO_WHEEL_INIT", "1").lower() not in ("0", "false", "no")
    return Recipe(version=31,command=ShuffleCfg,leg_action=TransferLegCfg,
                  wheel_action=TransferWheelCfg,teacher=shuffle.StairTeacher,mask=('stairs','flat'),
                  last_action=shuffle.last_action,rewards=rewards,randomize=shuffle._randomization,
                  corridor=missed_stair_corridor,width=3.2,zero_wheels=zero,std=.08)


def configure_v31(cfg):
    from .builder import build
    return build(cfg,recipe())
