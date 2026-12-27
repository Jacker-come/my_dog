"""Archive and restore project source code for a training run."""

from __future__ import annotations

import argparse
from datetime import datetime
from importlib.metadata import PackageNotFoundError, version
import hashlib
import json
from pathlib import Path
import sys
import zipfile

PROJECT = Path(__file__).resolve().parents[2]
SOURCES = ("common", "vd", "m3")
ROOT_FILES = ("pyproject.toml", "README.md", "AGENTS.md")
SUFFIXES = {".py", ".sh", ".md", ".urdf", ".stl", ".xml", ".toml", ".yaml"}
SNAPSHOT_NAME = "source.zip"
MANIFEST_NAME = "source_manifest.json"
DEPENDENCIES = ("mjlab", "mujoco", "mujoco-warp", "rsl-rl-lib", "torch")


def _is_core_file(path: Path, project: Path) -> bool:
    try:
        relative = path.relative_to(project)
    except ValueError:
        return False
    if any(part in ("__pycache__", ".venv", ".git", "logs") or part.startswith(".")
           for part in relative.parts[:-1]):
        return False
    # Include the small, pinned teacher weights, never arbitrary training logs.
    if relative.as_posix() in ("m3/models/r65/model_65.pt", "m3/models/v34/lateral_teacher.pt", "m3/models/v35/turn_teacher.pt"):
        return True
    if relative.name in ROOT_FILES:
        return True
    return relative.parts[0] in SOURCES and path.suffix.lower() in SUFFIXES


def collect_files(project: Path = PROJECT, include_assets: bool = True) -> list[Path]:
    files = [project / name for name in ROOT_FILES if (project / name).is_file()]
    for folder in SOURCES:
        root = project / folder
        if root.is_dir():
            files.extend(sorted(path for path in root.rglob("*")
                                if path.is_file() and _is_core_file(path, project)))
    if not include_assets:
        files = [path for path in files if "meshes" not in path.relative_to(project).parts]
    return sorted(set(files))


def _versions() -> dict[str, str]:
    versions = {}
    for name in DEPENDENCIES:
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = "unavailable"
    return versions


def _normalize_log_dir(value: str | Path, project: Path) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = project / path
    if path.exists() and not path.is_dir():
        raise NotADirectoryError(f"不是目录: {path}")
    return path.resolve()


def write_snapshot(log_dir: str | Path, *, project: Path = PROJECT, include_assets: bool = True,
                   overwrite: bool = True, extra: dict | None = None) -> Path:
    """Write source.zip and source_manifest.json into log_dir."""
    log_dir = Path(log_dir).expanduser()
    if not log_dir.is_absolute():
        log_dir = project / log_dir
    log_dir.mkdir(parents=True, exist_ok=True)
    snapshot = log_dir / SNAPSHOT_NAME
    manifest_file = log_dir / MANIFEST_NAME
    if snapshot.exists() and not overwrite:
        return snapshot
    files = collect_files(project, include_assets=include_assets)
    extra = dict(extra or {})
    experiment = extra.pop("experiment", None)
    initial_actor = extra.pop("initial_actor", None)
    manifest = {
        "experiment": experiment,
        "initial_actor": initial_actor,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "command": sys.argv,
        "include_assets": include_assets,
        "versions": _versions(),
        "sha256": {path.relative_to(project).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
                   for path in files},
        **extra,
    }
    pending = snapshot.with_suffix(".zip.tmp")
    try:
        with zipfile.ZipFile(pending, "w", zipfile.ZIP_DEFLATED) as archive:
            for path in files:
                archive.write(path, path.relative_to(project).as_posix())
            archive.writestr("command.json", json.dumps(sys.argv, ensure_ascii=False, indent=2))
        pending.replace(snapshot)
    finally:
        pending.unlink(missing_ok=True)
    manifest_file.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return snapshot


def _resolve_snapshot(value: str | Path, project: Path) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = project / path
    if path.is_dir():
        path = path / SNAPSHOT_NAME
    if not path.is_file():
        raise FileNotFoundError(f"找不到代码快照: {path}")
    return path.resolve()


def verify_snapshot(value: str | Path, project: Path = PROJECT) -> tuple[bool, list[str]]:
    snapshot = _resolve_snapshot(value, project)
    manifest_file = snapshot.parent / MANIFEST_NAME
    if not manifest_file.is_file():
        return False, [f"缺少 {MANIFEST_NAME}"]
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    expected = manifest.get("sha256", {})
    problems = []
    with zipfile.ZipFile(snapshot) as archive:
        actual = {name: hashlib.sha256(archive.read(name)).hexdigest()
                  for name in archive.namelist() if not name.endswith("/") and name != "command.json"}
    for name, digest in expected.items():
        if name not in actual:
            problems.append(f"缺少文件: {name}")
        elif actual[name] != digest:
            problems.append(f"哈希不一致: {name}")
    for name in sorted(set(actual) - set(expected)):
        problems.append(f"清单外文件: {name}")
    return not problems, problems


def restore_snapshot(value: str | Path, *, project: Path = PROJECT, backup: bool = True,
                     dry_run: bool = False) -> list[str]:
    """Restore code files from a snapshot into project. Returns restored relative paths."""
    snapshot = _resolve_snapshot(value, project)
    with zipfile.ZipFile(snapshot) as archive:
        names = sorted(name for name in archive.namelist()
                       if not name.endswith("/") and name != "command.json")
        for name in names:
            target = (project / name).resolve()
            if project.resolve() not in target.parents and target != project.resolve():
                raise ValueError(f"快照包含非法路径: {name}")
        if dry_run:
            return names
        if backup:
            stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
            backup_dir = project / "logs" / "validation" / f"{stamp}_restore_before"
            write_snapshot(backup_dir, project=project, overwrite=True,
                           extra={"restore_from": str(snapshot)})
        for name in names:
            target = project / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(archive.read(name))
    return names


def latest_run(project: Path = PROJECT) -> Path:
    candidates = []
    logs = project / "logs"
    if not logs.is_dir():
        raise FileNotFoundError(f"日志目录不存在: {logs}")
    skipped = {"validation", "console", "rsl_rl", "tracking", "git", "params"}
    for run in logs.rglob("*"):
        if not run.is_dir():
            continue
        relative = run.relative_to(logs)
        if any(part in skipped for part in relative.parts):
            continue
        files = list(run.glob("model_*.pt")) + list(run.glob("events.out.tfevents.*"))
        if files:
            candidates.append((max(path.stat().st_mtime for path in files), run))
    if not candidates:
        raise FileNotFoundError("logs 下没有找到训练记录")
    return max(candidates, key=lambda item: item[0])[1]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    snap = sub.add_parser("snapshot", help="为某个训练日志目录生成代码快照")
    snap.add_argument("log_dir", nargs="?", type=Path, help="默认取 logs 下最新一次训练记录")
    snap.add_argument("--no-assets", action="store_true", help="不包含 STL 网格，仅保存代码与配置")
    snap.add_argument("--no-overwrite", action="store_true", help="已有 source.zip 时跳过")

    restore = sub.add_parser("restore", help="从快照恢复代码到当前项目（默认先备份当前代码）")
    restore.add_argument("snapshot", help="source.zip 路径或包含它的训练目录")
    restore.add_argument("--dry-run", action="store_true", help="只列出将恢复的文件")
    restore.add_argument("--no-backup", action="store_true", help="恢复前不备份当前代码")

    verify = sub.add_parser("verify", help="校验快照与 source_manifest.json 的哈希")
    verify.add_argument("snapshot", help="source.zip 路径或包含它的训练目录")

    args = parser.parse_args(argv)
    if args.command == "snapshot":
        run_dir = _normalize_log_dir(args.log_dir, PROJECT) if args.log_dir else latest_run()
        path = write_snapshot(run_dir, include_assets=not args.no_assets, overwrite=not args.no_overwrite)
        print(path)
    elif args.command == "restore":
        files = restore_snapshot(args.snapshot, backup=not args.no_backup, dry_run=args.dry_run)
        action = "将恢复" if args.dry_run else "已恢复"
        print(f"{action} {len(files)} 个代码文件:")
        for name in files:
            print(f"  {name}")
    elif args.command == "verify":
        ok, problems = verify_snapshot(args.snapshot)
        if ok:
            print("快照校验通过")
        else:
            print("\n".join(problems))
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
