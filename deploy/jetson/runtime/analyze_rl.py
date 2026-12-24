"""Read existing RL traces only. Estimates refer to proposed targets, not measured loads."""
import csv, sys
from pathlib import Path

def analyze(f):
    with f.open() as stream:
        reader=csv.DictReader(stream)
        names=[n.removesuffix('_estimated_Nm') for n in reader.fieldnames if n.endswith('_estimated_Nm')]
        if len(names)!=12:
            raise ValueError('expected twelve leg channels')
        peak=0.
        first=None
        for row in reader:
            for name in names:
                tau=float(row[name+'_estimated_Nm'])
                peak=max(peak,abs(tau))
                if abs(tau)>=55 and first is None:
                    first=(row['elapsed_s'],name,tau,row[name+'_feedback_Nm'],
                           [row[k] for k in ('cmd_x','cmd_y','cmd_yaw')])
        print(f.name,'peak request Nm',peak,'first >=55 (seconds, joint, estimate, feedback, cmd)',first)
        return first

if __name__=='__main__':
    folder=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parents[1]/"logs/rl"
    logs=sorted(folder.glob('rl_*.csv'))
    if not logs:
        print('No recorded RL samples.')
    for path in logs:
        try: analyze(path)
        except (OSError,ValueError,TypeError,KeyError) as error: print(path.name,error)
