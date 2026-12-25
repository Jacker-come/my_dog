"""Shared PPO defaults for wheeled-quadruped tasks."""

from dataclasses import dataclass

from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg


@dataclass
class StairRunnerCfg(RslRlOnPolicyRunnerCfg):
    initial_actor: str | None = None
    """Optional checkpoint used to initialize the stair actor."""
    teacher_actor: str | None = None
    """Optional reference actor for training-only auxiliary losses."""


def make_ppo_cfg(experiment: str, stairs: bool) -> RslRlOnPolicyRunnerCfg:
    cls = StairRunnerCfg if stairs else RslRlOnPolicyRunnerCfg
    distribution = {"class_name": "GaussianDistribution", "init_std": 0.6, "std_type": "scalar"}
    if stairs:
        distribution.update(init_std=0.18, std_range=(0.04, 0.25))
    return cls(
        experiment_name=experiment,
        logger="tensorboard",
        clip_actions=1.0,
        save_interval=500,
        num_steps_per_env=24,
        max_iterations=3000,
        actor=RslRlModelCfg(
            hidden_dims=(256, 128, 64), obs_normalization=True,
            distribution_cfg=distribution,
        ),
        critic=RslRlModelCfg(hidden_dims=(256, 128, 64), obs_normalization=True),
        algorithm=RslRlPpoAlgorithmCfg(
            num_learning_epochs=5, num_mini_batches=4, learning_rate=0.0003 if stairs else 0.0005,
            gamma=0.99, lam=0.95, clip_param=0.2, desired_kl=0.01,
            entropy_coef=0.0003 if stairs else 0.005,
        ),
    )
