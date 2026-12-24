"""Discover task registries from parallel robot packages."""

from __future__ import annotations

import importlib
from pathlib import Path

ROBOT_PACKAGES = ("vd", "m3")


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
