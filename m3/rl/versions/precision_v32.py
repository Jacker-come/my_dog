"""Long-hold training recipe."""
from . import shuffle
from .lateral import LongCfg, LineTeacher, component, corridor, durations, lateral_line


def rewards():
    from .builder import shared_rewards, term
    return {
        **shared_rewards(),
        "v31_velocity_error": term(shuffle.velocity_error, -1.0),
        "v31_flat_progress": term(shuffle.flat_progress, 6.0),
        "v31_shuffle_effort": term(shuffle.shuffle_effort, 5.0),
        "v31_flat_contact_hold": term(shuffle.flat_contact_hold, -2.5),
        "v31_leg_direction": term(shuffle.leg_direction, -1.5),
        "v31_limb_phase_balance": term(shuffle.limb_phase_balance, 2.5),
        "v31_straight_posture": term(shuffle.straight_posture, -2.5),
        "v31_turn_drift": term(shuffle.turn_drift, -5.0),
        "v31_pivot_start": term(shuffle.pivot_start, -2.0),
        "v31_wheel_reliance": term(shuffle.wheel_reliance, -20.0),
        "v31_jitter": term(shuffle.jitter, -0.8),
        "v31_flat_tilt": term(shuffle.flat_tilt, -1.5),
        "side_line": term(lateral_line, -1.),
        "side_match": term(component, 2.5, key="side_match"),
        "side_level": term(component, -.85, key="side_level"),
    }


def recipe():
    from .builder import Recipe
    from ..training.transfer import TransferLegCfg, TransferWheelCfg
    from ..training.proprio import executed
    return Recipe(version=32,command=LongCfg,leg_action=TransferLegCfg,
                  wheel_action=TransferWheelCfg,teacher=LineTeacher,mask=('stairs','flat'),
                  last_action=executed,rewards=rewards,randomize=shuffle._randomization,
                  corridor=corridor,width=16.,zero_wheels=False,std=.045)


def configure_v32(cfg):
    from .builder import build
    return build(cfg,recipe())
