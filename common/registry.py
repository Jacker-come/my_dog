"""Discover task registries from parallel robot packages."""

from __future__ import annotations

import importlib
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_PREFERRED_PACKAGES = ("vd", "m3")


def _discover_packages() -> tuple[str, ...]:
    found = [
        child.name for child in sorted(_PROJECT_ROOT.iterdir(), key=lambda item: item.name)
        if child.is_dir()
        and child.name != "common"
        and (child / "__init__.py").is_file()
        and (child / "registry.py").is_file()
    ]
    ordered = [name for name in _PREFERRED_PACKAGES if name in found]
    return tuple(ordered + [name for name in found if name not in ordered])


ROBOT_PACKAGES = _discover_packages()


def _registry(package: str):
    name = f"{package}.registry"
    try:
        return importlib.import_module(name)
    except ModuleNotFoundError as error:
        if error.name in (name, package):
            return None
        raise


def package_for_path(path) -> str:
    parts = Path(path).resolve().parts
    for package in reversed(ROBOT_PACKAGES):
        if package in parts:
            return package
    return ROBOT_PACKAGES[0]


def package_for_task(task: str) -> str:
    for package in ROBOT_PACKAGES:
        registry = _registry(package)
        if registry is not None and task in registry.TASKS:
            return package
    raise KeyError(f"未找到任务 {task} 对应的机器人包")


def discover_tasks() -> tuple[str, ...]:
    tasks: list[str] = []
    for package in ROBOT_PACKAGES:
        registry = _registry(package)
        if registry is not None:
            tasks.extend(registry.TASKS)
    return tuple(tasks)


TASKS = discover_tasks()


def training_cli(task: str):
    """Return a robot package's optional training CLI hook, if present."""
    package = package_for_task(task)
    name = f"{package}.rl.cli"
    try:
        return importlib.import_module(name)
    except ModuleNotFoundError as error:
        if error.name in (name, f"{package}.rl", package):
            return None
        raise
