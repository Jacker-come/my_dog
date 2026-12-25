"""Register the M3 baseline tasks with MJLab."""

from mjlab.tasks.registry import register_mjlab_task

from common.train.ppo import make_ppo_cfg
from common.train.runner import RobotRunner
from .pair_training import M3BlindRunner
from ..env.task import make_env

HYBRID_TASK = "M3-Hybrid"
STAIRS_TASK = "M3-Stairs"
BLIND_TASK = "M3-Blind"
FOUNDATION_TASK = "M3-Stairs-Foundation"
TASKS = ("M3-Flat", "M3-Rough", HYBRID_TASK, STAIRS_TASK, FOUNDATION_TASK, BLIND_TASK)


for task in TASKS:
    rough = task == "M3-Rough"
    stairs = task in (STAIRS_TASK, FOUNDATION_TASK, BLIND_TASK)
    hybrid = task in (HYBRID_TASK, STAIRS_TASK, FOUNDATION_TASK, BLIND_TASK)
    blind = task == BLIND_TASK
    register_mjlab_task(
        task,
        env_cfg=make_env(rough, hybrid=hybrid, stairs=stairs, foundation=task == FOUNDATION_TASK, blind=blind),
        play_env_cfg=make_env(rough, play=True, hybrid=hybrid, stairs=stairs, blind=blind),
        rl_cfg=make_ppo_cfg(task.split("-", 1)[1].lower().replace("-", "_"), stairs),
        runner_cls=M3BlindRunner if blind else RobotRunner,
    )

from .training.proprio import configure, ProprioRunner
TASKS += ("M3-Proprio",)
register_mjlab_task(
    "M3-Proprio",
    env_cfg=configure(make_env(hybrid=True, stairs=True, blind=True),False),
    play_env_cfg=configure(make_env(play=True, hybrid=True, stairs=True, blind=True),True),
    rl_cfg=make_ppo_cfg("proprio",True), runner_cls=ProprioRunner,
)

from .training.maneuver import TASK as MANEUVER_TASK, ManeuverRunner, maneuver_env
TASKS += (MANEUVER_TASK,)
register_mjlab_task(
    MANEUVER_TASK,
    env_cfg=maneuver_env(make_env(hybrid=True, stairs=True, blind=True), False),
    play_env_cfg=maneuver_env(make_env(play=True, hybrid=True, stairs=True, blind=True), True),
    rl_cfg=make_ppo_cfg("maneuver", True), runner_cls=ManeuverRunner,
)

from .training.crest import TASK as CREST_TASK, CrestRunner, crest_env
TASKS += (CREST_TASK,)
crest_rl = make_ppo_cfg("crest", True)
crest_rl.algorithm.learning_rate = .00008
crest_rl.algorithm.schedule = "fixed"
crest_rl.actor.distribution_cfg["init_std"] = .10
register_mjlab_task(
    CREST_TASK,
    env_cfg=crest_env(make_env(hybrid=True, stairs=True, blind=True), False),
    play_env_cfg=crest_env(make_env(play=True, hybrid=True, stairs=True, blind=True), True),
    rl_cfg=crest_rl, runner_cls=CrestRunner,
)

from .training.precision import TASK as PRECISION_TASK, PrecisionRunner, precision_env
TASKS += (PRECISION_TASK,)
precision_rl = make_ppo_cfg("precision", True)
precision_rl.algorithm.learning_rate = .00005
precision_rl.algorithm.schedule = "fixed"
precision_rl.actor.distribution_cfg["init_std"] = .085
register_mjlab_task(
    PRECISION_TASK,
    env_cfg=precision_env(make_env(hybrid=True, stairs=True, blind=True), False),
    play_env_cfg=precision_env(make_env(play=True, hybrid=True, stairs=True, blind=True), True),
    rl_cfg=precision_rl, runner_cls=PrecisionRunner,
)
