"""Run a VD or M3 task with the standard MJLab training CLI."""

from dataclasses import replace
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import mjlab
import tyro
from mjlab.scripts.train import TrainConfig, launch_training

from common.registry import TASKS, package_for_task, training_cli


def main() -> None:
    argv = sys.argv[1:]
    if not argv or argv[0] in ("-h", "--help"):
        print(f"Usage: {sys.argv[0]} {{{','.join(TASKS)}}} [options]")
        print("Run with a task followed by --help to see its options.")
        return
    task_name, options = argv[0], argv[1:]
    configure = None
    if task_name in TASKS:
        module = training_cli(task_name)
        if module is not None:
            options, configure = module.prepare_training(task_name, options)
    task, options = tyro.cli(
        tyro.extras.literal_type_from_choices(TASKS),
        args=[task_name, *options],  # Keep version flags in sys.argv for source snapshots.
        add_help=False,
        return_unknown_args=True,
        config=mjlab.TYRO_FLAGS,
    )
    log_root = ROOT / "logs" / package_for_task(task)
    defaults = replace(TrainConfig.from_task(task), log_root=str(log_root))
    factory = getattr(configure, "env_factory", None)
    if factory is not None:
        defaults = replace(defaults, env=factory())
    cfg = tyro.cli(
        TrainConfig,
        args=options,
        default=defaults,
        prog=f"{sys.argv[0]} {task}",
        config=mjlab.TYRO_FLAGS,
    )
    if configure is not None:
        configure(cfg)
    launch_training(task, cfg)


if __name__ == "__main__":
    main()
