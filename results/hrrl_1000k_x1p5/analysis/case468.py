from env import Insertion
from pathlib import Path
import csv
import numpy as np
out=Path(__file__).parent
e=Insertion("hrrl","both",90001)
for _ in range(469):pose=e.course.sample(e.rng)
e.reset(pose)
with np.load('results/hrrl_1000k_x1p5/holdout/C.npz') as arc:
    actions=arc['468']
rows=[]
while not e.reason:
    phase=e.fsm.name
    e.tick(actions[e.count] if e.active else None)
    if phase=='search' and not e.reason:
        p,R=e.r.pose(True)
        fx=(R@e.r.force[:3])[0]
        z=(e.fsm.contact[2]-p[2])*1000
        depth=-1000*(e.rotation.T@(e.p-e.hole))[2]
        rows.append(dict(time_ms=round(1000*e.r.data.time),drop_feedback_mm=z,fx_N=fx,
            blocked_ticks=e.fsm.blocked,depth_true_mm=depth))
assert e.reason=='overload'
with (out/'case_468_fsm.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=rows[0].keys())
    w.writeheader()
    w.writerows(rows)
low=[r for r in rows if r['drop_feedback_mm']>1.5]
print('number',len(rows),'over drop',len(low),'min fx',min(r['fx_N']for r in rows),'blocked',max(r['blocked_ticks']for r in rows))
if low:print('min fx at drop',min(r['fx_N']for r in low))
print(rows[-2:])
