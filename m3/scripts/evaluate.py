"""CPU closed-loop evaluation. Never use the results to edit motor outputs."""
import json
import sys
from pathlib import Path
import torch
root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
sys.path.insert(0, str(root))
from bench_crest import Actor, Scene, stairs
from bench_tracking import check


COMMANDS = {'left':(0,.3,0),'right':(0,-.3,0),'turn_left':(0,0,.6),
            'turn_right':(0,0,-.6),'forward':(.3,0,0),'reverse':(-.3,0,0),
            'idle':(0,0,0)}


def report(path):
    actor = Actor(path)
    result = {'checkpoint':str(path),'profile':actor.profile}
    issues = []
    for name,cmd in COMMANDS.items():
        try:
            row = result[name] = check(actor,cmd)
        except (RuntimeError, AssertionError, FloatingPointError) as exc:
            issues.append(str(exc))
            continue
        x,y,w = row['velocity']
        if cmd[2]:
            ok = w*cmd[2]>0 and .22<=abs(w)<=.40 and (x*x+y*y)**.5<.065
        elif cmd[1]:
            ok = y*cmd[1]>0 and .16<=abs(y)<=.38 and abs(x)<.06 and abs(w)<.08
        elif cmd[0]:
            ok = x*cmd[0]>0 and .20<=abs(x)<=.38 and abs(y)<.05 and abs(w)<.08
        else:
            ok = max(abs(x),abs(y),abs(w))<.03
        if not ok:
            issues.append(name+' tracking')
        allow_shuffle = getattr(actor, 'profile', 'raw') != 'v28_dq_15_20'
        if not allow_shuffle and (cmd[1] or cmd[2]) and min(row['cycles'])<1:
            issues.append(name+' incomplete lift')
        if row['hf_rad']>(.008 if cmd[1] or cmd[2] else .002):
            issues.append(name+' vibration')
    result['stairs'] = stairs(Scene(True),actor)
    if not result['stairs']['passed'] or result['stairs']['peak_side_m']>.10:
        issues.append('stairs')
    result['issues'] = issues
    folder = path.parent/'validation'
    folder.mkdir(exist_ok=True)
    output = folder/(path.stem+'.json')
    output.write_text(json.dumps(result,indent=2,allow_nan=False))
    print('M3 regression',output,issues or 'PASS',flush=True)
    return result


if __name__=='__main__':
    torch.set_num_threads(1)
    for path in sys.argv[1:]:
        report(Path(path))
