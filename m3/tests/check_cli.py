"""Unit checks for M3 training CLI flags and hook discovery."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.registry import training_cli
from m3.rl import cli


def test_flags():
    cases = [
        (['--m3-v31', '--env.scene.num-envs', '4'], ['--env.scene.num-envs', '4']),
        (['--m3-v30', '--env.scene.num-envs', '4'], ['--env.scene.num-envs', '4']),
        (['--m3-v29', '--x', '1'], ['--x', '1']),
        (['--m3-v28'], []),
        (['--m3-v25'], []),
        (['--m3-policy-only'], []),
        (['--m3-balance'], []),
        (['--m3-transfer'], []),
    ]
    for args, expected in cases:
        out, configure = cli.prepare_training('M3-Precision', args)
        assert out == expected, (args, out, expected)
        assert callable(configure)
    for args in (
        ['--m3-v31', '--m3-v30'],
        ['--m3-v31', '--m3-v25'],
        ['--m3-v31', '--m3-policy-only'],
        ['--m3-v31', '--m3-balance'],
        ['--m3-v30', '--m3-v29'],
        ['--m3-v30', '--m3-v25'],
        ['--m3-v25', '--m3-policy-only'],
        ['--m3-policy-only', '--m3-balance'],
    ):
        try:
            cli.prepare_training('M3-Precision', args)
        except SystemExit:
            pass
        else:
            raise AssertionError(('not rejected', args))
    try:
        cli.prepare_training('VD-Blind', ['--m3-v25'])
    except SystemExit:
        pass
    else:
        raise AssertionError('VD-Blind accepted M3 flag')
    assert training_cli('VD-Blind') is None
    assert training_cli('M3-Precision') is cli


if __name__ == '__main__':
    test_flags()
    print('PASS M3 CLI flags, rejection cases and hook discovery')
