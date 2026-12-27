"""Build each training recipe with all other version modules blocked."""
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.registry import training_cli
from m3.rl import cli


def test_flags():
    assert training_cli('VD-Blind') is None
    assert training_cli('M3-Precision') is cli
    for task, flags in [('VD-Blind', ['--m3-v32']),
                        ('M3-Precision', ['--m3-v31', '--m3-v32']),
                        ('M3-Precision', ['--m3-v30'])]:
        try:
            cli.prepare_training(task, flags)
        except SystemExit:
            continue
        raise AssertionError((task, flags))


def test_isolation():
    names = {f'm3.rl.versions.{p.stem}' for p in
             (Path(__file__).resolve().parents[1]/'rl/versions').glob('precision_v*.py')}
    for flag, version in cli.RECIPES.items():
        chosen = f'm3.rl.versions.precision_v{version}'
        with patch.dict(sys.modules, {key: None for key in names - {chosen}}):
            args, configure = cli.prepare_training('M3-Precision',[flag,'--env.scene.num-envs','4'])
            assert args == ['--env.scene.num-envs','4']
            agent = SimpleNamespace(actor=SimpleNamespace(distribution_cfg={}))
            cfg = SimpleNamespace(env=configure.env_factory(),agent=agent)
            configure(cfg)
            assert cfg.env.m3_version == version
            assert cfg.env.m3_recipe.rewards.__module__ == chosen
            assert cfg.env.m3_recipe.teacher is not None
            print(f'PASS V{version} with other version modules blocked')


if __name__ == '__main__':
    test_flags()
    test_isolation()
