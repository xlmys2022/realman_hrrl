"""从工程根目录运行。只重放已保存的动作，逐毫秒诊断轨迹。"""
import csv
import multiprocessing as mp
from pathlib import Path
import numpy as np
import yaml
from controllers.residual import TORQUE_SCALE, ANGLE_SCALE
from env import Insertion, Curriculum, NOMINAL
from settings import DT, SUBSTEPS, CONFIG

dest = Path(__file__).resolve().parent
old = Path('results/hrrl_1000k')
new = Path('results/hrrl_1000k_x1p5')
base = yaml.safe_load(Path("config.yaml").read_text())
high = yaml.safe_load(Path("config_1p5.yaml").read_text())
assert CONFIG == base
def write(path, rows):
    with path.open("w", newline="") as f:
        w=csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

def replay(job):
    variant, case, pose, actions=job
    for name, scale in [('torque',TORQUE_SCALE),('angle',ANGLE_SCALE)]:
        scale[:] = (high if variant=='C' else base)['residual'][name]
        if variant=='B':
            scale[:] *= 1.5
    idx=int(case['case'])
    e=Insertion('hrrl','both',90001)
    e.reset(pose)
    log=variant=='C' and idx==468
    original=e.r.step
    search=[]
    insert=[]
    trace=[]
    start=np.nan
    max_pen=0.0
    def monitor():
        nonlocal max_pen
        t0=e.r.cmd.phase[0]
        for j in range(SUBSTEPS):
            e.r.cmd.phase[:]=t0+DT*j
            status=original(1)
            d=e.r.data
            pen=max(0,-d.contact.dist.min()*1000) if d.ncon else 0.
            max_pen=max(max_pen,pen)
            # 以下孔坐标只用于离线分析，策略和状态机均无法读取。
            if e.active or log:
                p=e.rotation.T@(e.r.pose()[0]-e.hole)*1000
                if e.fsm.name=='search':search.append(p)
                if e.fsm.name=='insert':insert.append(p)
                if log:
                    trace.append(dict(ms=len(trace)+1,stage=e.fsm.name,force_N=np.linalg.norm(e.r.force[:3]),
                        raw_sensor_N=np.linalg.norm(d.sensordata[:3]),contacts=d.ncon,penetration_mm=pen,
                        depth_mm=-p[2],lateral_mm=np.linalg.norm(p[:2]),max_speed=np.max(abs(d.qvel)),status=status))
            if status:return status
    e.r.step=monitor
    while not e.reason:
        stage=e.fsm.name
        if stage=='insert' and not insert:
            start=np.linalg.norm((e.rotation.T@(e.p-e.hole))[:2])*1000
        e.tick(actions[e.count] if e.active else None)
    assert e.reason==case['reason'] and e.ticks==int(case['ticks']) and e.count==len(actions),(idx,variant,e.reason)
    assert abs(e.r.state[-2]-float(case['peak_force_N']))<1e-6,(idx,variant,e.r.state[-2],case['peak_force_N'])
    depth=-1000*(e.rotation.T@(e.p-e.hole))[2]
    assert abs(depth-float(case['depth_mm']))<1e-6
    if log:write(dest/'case_468_1ms.csv',trace)
    s=np.array(search)
    r=np.linalg.norm(s[:,:2],axis=1) if len(s) else None
    n=e.stage_ticks.get('search',0)
    row=dict(variant=variant,case=idx,reason=e.reason,dx_mm=case['dx_mm'],dy_mm=case['dy_mm'],
        tilt_rad=np.arccos(float(case['nz'])),peak_N=e.r.state[-2],penetration_mm=max_pen,
        search_min_r_mm=r.min() if len(s) else None,
        search_min_x_mm=abs(s[:,0]).min() if len(s) else None,
        search_min_y_mm=abs(s[:,1]).min() if len(s) else None,
        search_y_span_mm=np.ptp(s[:,1]) if len(s) else None,
        search_in_aperture_ms=np.sum(r<12.9) if len(s) else None,
        search_max_depth_mm=-s[:,2].min() if len(s) else None,
        search_end_r_mm=r[-1] if len(s) else None,insert_start_r_mm=start if len(insert) else None,
        insert_max_depth_mm=-np.array(insert)[:,2].min() if len(insert) else None)
    for stage,a in [('search',actions[:n]),('insert',actions[n:])]:
        for channel,values,scale in [('torque',a[:,:6],TORQUE_SCALE),('angle',a[:,6:],ANGLE_SCALE)]:
            row[stage+'_'+channel+'_normalized_rms']=np.sqrt(np.mean(values**2)) if len(a) else None
            row[stage+'_'+channel+'_rms']=np.sqrt(np.mean((values*scale)**2)) if len(a) else None
    return row

if __name__=='__main__':
    rng=np.random.default_rng(90001)
    c=Curriculum("both",False)
    poses=[c.sample(rng) for _ in range(600)]
    paths=[old/'hrrl_both.csv',old/'hrrl_both_x1.5.csv',new/'hrrl_both.csv']
    jobs=[]
    for v,path in zip('ABC',paths):
        for start,file in [(0,path),(300,new/'holdout'/(v+'.csv'))]:
            with file.open() as f, np.load(file.with_suffix('.npz')) as data:
                cases=list(csv.DictReader(f))
                assert len(cases)==300
                for i,row in enumerate(cases,start):
                    hole,R=poses[i]
                    assert int(row['case'])==i
                    np.testing.assert_array_equal([float(row[k]) for k in ['dx_mm','dy_mm','nx','ny','nz']],np.r_[(hole-NOMINAL)[:2]*1000,R[:,2]])
                    assert (np.hypot(70-float(row['depth_mm']),float(row['lateral_mm']))<5)==(row['success']=='1')
                    a=data.get(str(i),np.empty((0,12)))
                    assert len(a)==int(row['decisions'])
                    jobs.append((v,row,poses[i],a))
    print('Case sequences, success criteria and action counts verified.')
    with mp.get_context('fork').Pool(9) as pool:
        rows=[]
        for i,r in enumerate(pool.imap(replay,jobs,chunksize=4),1):
            rows.append(r)
            if i%300==0:print(i,'matched')
    write(dest/'trace.csv',rows)

