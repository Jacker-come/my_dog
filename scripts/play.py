"""Replay VD or M3 checkpoints by dispatching to the task's robot package."""

import importlib
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common.registry import TASKS, package_for_task


def main() -> None:
    args = sys.argv[1:]
    task = next((arg for arg in args if arg in TASKS), None)
    if task is None:
        if not args or args[0] in ("-h", "--help"):
            print(f"Usage: {sys.argv[0]} {{{','.join(TASKS)}}} [options]")
            print("Run a task name followed by --help to see its options.")
            return
        print(f"Unknown task. Available tasks: {', '.join(TASKS)}", file=sys.stderr)
        raise SystemExit(2)
    importlib.import_module(f"{package_for_task(task)}.play").main()


if __name__ == "__main__":
    main()
