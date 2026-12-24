"""Run a VD task with the standard MJLab training CLI."""

from dataclasses import replace
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import mjlab
import tyro
from mjlab.scripts.train import TrainConfig, launch_training

from common.registry import TASKS, package_for_task


def main() -> None:
    if len(sys.argv) == 1 or sys.argv[1] in ("-h", "--help"):
        print(f"Usage: {sys.argv[0]} {{{','.join(TASKS)}}} [options]")
        print("Run with a task followed by --help to see its options.")
        return

    v29 = "--m3-v29" in sys.argv[2:]
    if v29:
        if "--m3-v28" in sys.argv:
            raise SystemExit("Choose one M3 training version")
        sys.argv[sys.argv.index("--m3-v29")] = "--m3-v28"
    v28 = "--m3-v28" in sys.argv[2:]
    if v28:
        if "--m3-v25" in sys.argv:
            raise SystemExit("Choose one M3 training version")
        sys.argv[sys.argv.index("--m3-v28")] = "--m3-v25"
    v25 = "--m3-v25" in sys.argv[2:]
    if v25:
        if sys.argv[1] != "M3-Precision" or "--m3-policy-only" in sys.argv:
            raise SystemExit("--m3-v25 requires M3-Precision and includes policy-only training")
        sys.argv[sys.argv.index("--m3-v25")] = "--m3-policy-only"
    policy_only = "--m3-policy-only" in sys.argv[2:]
    if policy_only:
        if sys.argv[1] != "M3-Precision" or {"--m3-balance", "--m3-transfer"}.intersection(sys.argv):
            raise SystemExit("--m3-policy-only is a standalone M3-Precision training mode")
        sys.argv.remove("--m3-policy-only")
    balance = "--m3-balance" in sys.argv[2:]
    if balance:
        if sys.argv[1] != "M3-Precision" or "--m3-transfer" in sys.argv:
            raise SystemExit("--m3-balance requires M3-Precision and includes transfer")
        sys.argv.remove("--m3-balance")
    transfer = "--m3-transfer" in sys.argv[2:]
    if transfer:
        if sys.argv[1] != "M3-Precision":
            raise SystemExit("--m3-transfer requires M3-Precision")
        sys.argv.remove("--m3-transfer")
    task, options = tyro.cli(
        tyro.extras.literal_type_from_choices(TASKS),
        add_help=False,
        return_unknown_args=True,
        config=mjlab.TYRO_FLAGS,
    )
    log_root = ROOT / "logs" / package_for_task(task)
    cfg = tyro.cli(
        TrainConfig,
        args=options,
        default=replace(TrainConfig.from_task(task), log_root=str(log_root)),
        prog=f"{sys.argv[0]} {task}",
        config=mjlab.TYRO_FLAGS,
    )
    if transfer:
        from m3.transfer import configure_transfer
        configure_transfer(cfg.env)
    if balance:
        from m3.balance import configure_balance
        configure_balance(cfg.env)
    if v28:
        from m3.precision_v28 import configure_v28
        if v29:
            from m3.precision_v29 import configure_v29
            configure_v29(cfg.env)
        else:
            configure_v28(cfg.env)
        cfg.agent.actor.distribution_cfg["init_std"] = .05
    elif v25:
        from m3.precision_v25 import configure_v25
        configure_v25(cfg.env)
        cfg.agent.actor.distribution_cfg["init_std"] = .055
    elif policy_only:
        from m3.policy_training import configure_policy_training
        configure_policy_training(cfg.env)
    launch_training(task, cfg)

if __name__ == "__main__":
    main()
