"""Register the VD baseline tasks with MJLab."""

from mjlab.tasks.registry import register_mjlab_task

from common.train.ppo import make_ppo_cfg
from common.train.runner import RobotRunner
from ..env.task import make_env

HYBRID_TASK = "VD-Hybrid"
STAIRS_TASK = "VD-Stairs"
BLIND_TASK = "VD-Blind"
FOUNDATION_TASK = "VD-Stairs-Foundation"
TASKS = ("VD-Flat", "VD-Rough", HYBRID_TASK, STAIRS_TASK, FOUNDATION_TASK, BLIND_TASK)


for task in TASKS:
    rough = task == "VD-Rough"
    stairs = task in (STAIRS_TASK, FOUNDATION_TASK, BLIND_TASK)
    hybrid = task in (HYBRID_TASK, STAIRS_TASK, FOUNDATION_TASK, BLIND_TASK)
    blind = task == BLIND_TASK
    register_mjlab_task(
        task,
        env_cfg=make_env(rough, hybrid=hybrid, stairs=stairs, foundation=task == FOUNDATION_TASK, blind=blind),
        play_env_cfg=make_env(rough, play=True, hybrid=hybrid, stairs=stairs, blind=blind),
        rl_cfg=make_ppo_cfg(task.split("-", 1)[1].lower().replace("-", "_"), stairs),
        runner_cls=RobotRunner,
    )
