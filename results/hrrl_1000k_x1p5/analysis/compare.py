from pathlib import Path
from collections import Counter
import numpy as np
from scipy.stats import binomtest
from plot import read, col, write_rows, plt, save, PercentFormatter
dest=Path(__file__).parent
run=Path('runs/hrrl/both/seed_0001_1000k_x1p5')
old=Path('results/hrrl_1000k')
new=Path('results/hrrl_1000k_x1p5')
labels=['A','B','C','C_best_600k']
paths=[old/'hrrl_both.csv',old/'hrrl_both_x1.5.csv',new/'hrrl_both.csv',new/'hrrl_best_both.csv']
X=[read(p) for p in paths]
Y=[read(new/'holdout'/(v+'.csv')) for v in 'ABC']
allrows=[x+y for x,y in zip(X,Y)]
totals=[];pairs=[];groups=[]
for name,arr in [('original',X),('holdout',Y),('pooled',allrows)]:
    dy=abs(col(arr[0],'dy_mm'))
    tilt=np.arccos(col(arr[0],'nz'))
    for label,rows in zip(labels,arr):
        for k in ['case','dx_mm','dy_mm','nx','ny','nz']:
            np.testing.assert_array_equal(col(arr[0],k),col(rows,k))
        cnt=Counter(r['reason']for r in rows)
        s=col(rows,'success').astype(bool)
        ins=col(rows,'insert_s')>0
        f=col(rows,'peak_force_N')
        assert np.all(~s|ins)
        totals.append(dict(sample=name,variant=label,n=len(rows),success=s.sum(),rate=s.mean(),
            approach_timeout=cnt['approach_timeout'],search_timeout=cnt['search_timeout'],
            entered_insert=ins.sum(),insert_timeout=cnt['insert_timeout'],insert_success=s[ins].mean(),
            overload=cnt['overload'],joint_limit=cnt['joint_limit'],force_median_N=np.median(f),
            force_p95_N=np.percentile(f,95),force_p99_N=np.percentile(f,99),force_max_N=max(f)))
        for key,mask in [('dy_lt_10mm',dy<10),('dy_ge_10mm',dy>=10),('tilt_lt_0.10',tilt<.10),('tilt_ge_0.10',tilt>=.10),
            ('large_dy_and_tilt',(dy>=10)&(tilt>=.1))]:
            groups.append(dict(sample=name,variant=label,group=key,n=mask.sum(),success=s[mask].sum(),rate=s[mask].mean(),
                            search_timeout=sum(m and r['reason']=='search_timeout' for m,r in zip(mask,rows))))
    for a,b in [(0,1),(0,2),(1,2)]:
        pre,post=[col(arr[j],'success').astype(bool)for j in [a,b]]
        gain=(~pre&post).sum()
        loss=(pre&~post).sum()
        pairs.append(dict(sample=name,reference='ABC'[a],comparison='ABC'[b],n=len(pre),both_success=(pre&post).sum(),
            gained=gain,lost=loss,both_fail=(~pre&~post).sum(),delta_points=100*(gain-loss)/len(pre),
            exact_mcnemar_p=binomtest(gain,gain+loss).pvalue))
curves=[]
trainings=[read(old/'train_merged.csv'),read(run/'train.csv')]
validations=[read(old/'validation_merged.csv'),read(run/'evaluation.csv')]
for label,tr,ev in zip('AC',trainings,validations):
    assert len(tr)==500 and len(ev)==51
    for end in range(200000,1000001,200000):
        window=[r for r in tr if end-200000<int(r['step'])<=end]
        v=[r for r in ev if end-200000<int(r['step'])<=end]
        acc=np.average(col(window,'success'),weights=col(window,'episodes'))
        curves.append(dict(variant=label,step=end,train_success=acc,mean_validation=col(v,'success').mean(),
                           validation=float(v[-1]['success']),end_sigma_p_mm=1000*float(window[-1]['sigma_p']),end_sigma_r=float(window[-1]['sigma_r'])))
for name,rows in [('summary',totals),('paired',pairs),('groups',groups),('learning',curves)]:
    write_rows(dest/(name+'.csv'),rows)

plt.rcParams.update({"font.family":["Noto Sans CJK SC","DejaVu Sans"],"axes.unicode_minus":False})
colors=['#47627e','#ca7124','#007969']
legend=['A   1× 训练，1× 推理','B   1× 训练，1.5× 推理','C   1.5× 训练，1.5× 推理']
fig,axes=plt.subplots(2,2,figsize=(12.4,8.8))
ax,bx,cx,dx=axes.flat
ax.set_title("固定难度成功率",loc="left")
for i in range(3):
    vals=[np.mean(col(rows[i],'success')) for rows in [X,Y,allrows]]
    bars=ax.bar(np.arange(3)+(i-1)*0.265,vals,width=.24,color=colors[i],label=legend[i])
    ax.bar_label(bars,labels=[f'{x:.1%}'for x in vals],padding=3,fontsize=9)
ax.set_xticks([0,1,2],['原 300 例','新增 300 例','合计 600 例'])
ax.set_ylim(0,.36)
ax.yaxis.set_major_formatter(PercentFormatter(1,0))
ax.grid(axis='x',visible=False)
bx.set_title('进入插入阶段后的成功率  ·  600 例',loc="left")
for i,t in enumerate(totals[-3:]):
    bars=bx.bar([i],[t['insert_success']],width=.55,color=colors[i])
    bx.bar_label(bars,labels=["{success}/{entered_insert}   {insert_success:.1%}".format(**t)],padding=4,fontsize=10)
bx.set_xticks([0,1,2],['A','B','C'])
bx.yaxis.set_major_formatter(PercentFormatter(1,0))
bx.set_ylim(0,.9)
bx.grid(axis='x',visible=False)
cx.set_title('固定 50 例验证  ·  每 2 万步评估一次',loc='left')
dx.set_title('训练课程  ·  12 个环境的平均位置标准差',loc='left')
for i,tr,ev in zip([0,2],trainings,validations):
    x=col(ev,'step')/1e4
    y=col(ev,'success')
    cx.plot(x,y,color=colors[i],alpha=.36,lw=1.15)
    cx.plot(x[4:],np.convolve(y,np.ones(5)/5,'valid'),color=colors[i],lw=2.4,label=['1×','', '1.5×'][i]+' 训练')
    dx.plot(col(tr,'step')/1e4,col(tr,'sigma_p')*1000,color=colors[i],lw=1.9,label=['1×','', '1.5×'][i]+' 训练')
cx.set_ylim(.08,.39)
cx.yaxis.set_major_formatter(PercentFormatter(1,0))
cx.legend(loc='upper left',fontsize=9,ncol=2)
cx.set_xlabel('有效策略步数（万步）    粗线为最近 5 次均值')
dx.set_xlabel('有效策略步数（万步）')
dx.set_ylim(4,16.5)
dx.axhline(15,ls='--',color='#798692',lw=1.25)
dx.text(1,15.4,'固定评估 15 mm',color='#536774')
dx.text(99,8.8,'C    7.58 mm',ha='right',color=colors[2])
dx.text(99,5.27,'A    6.75 mm',ha='right',color=colors[0])
for a in [cx,dx]:a.set_xlim(0,100)
save(fig,'HRRL    /    双残差幅值与插入成功率','        '.join(legend)+'       ·       Both 场景，训练种子 1，均训练 100 万步',dest/'comparison.png')

# 诊断只读 1 ms 离线回放数据，几何值不输入策略或状态机。
traces=read(dest/'trace.csv')
by=[[r for r in traces if r['variant']==label] for label in 'ABC']
def below(r,key,bound):
    return float(r[key] or np.inf)<bound
metrics=[]
for label,rows in zip('ABC',by):
    assert len(rows)==600
    search=[r for r in rows if r['reason']=='search_timeout']
    fail=[r for r in rows if r['reason']=='insert_timeout']
    entry=dict(variant=label,search_near_12p9=sum(below(r,'search_min_r_mm',12.9)for r in rows),
        search_near_5=sum(below(r,'search_min_r_mm',5)for r in rows),
        insert_start_near_1=sum(below(r,'insert_start_r_mm',1)for r in rows),
        success=sum(r['reason']=='success'for r in rows),search_timeout=len(search),
        never_near_12p9=sum(not below(r,'search_min_r_mm',12.9)for r in search),
        near_12p9_timeout=sum(below(r,'search_min_r_mm',12.9)for r in search),
        near_5_timeout=sum(below(r,'search_min_r_mm',5)for r in search),
        insert_timeout=len(fail),insert_start_outside=sum(not below(r,'insert_start_r_mm',12.9)for r in fail),
        insert_shallow=sum(below(r,'insert_max_depth_mm',5)for r in fail))
    for k in rows[0]:
        if k.endswith('_rms'):
            entry['avg_'+k]=np.mean([float(r[k])for r in rows if r[k]])
    metrics.append(entry)
write_rows(dest/'geometry.csv',metrics)
cases=[]
for a,b,c in zip(*by):
    assert a['case']==b['case']==c['case']
    item=dict(case=c['case'],dy_mm=c['dy_mm'],tilt_rad=c['tilt_rad'])
    for label,r in zip('ABC',[a,b,c]):
        for k in ['reason','search_min_r_mm','insert_start_r_mm','peak_N']:
            item[label+'_'+k]=r[k]
    cases.append(item)
write_rows(dest/'cases.csv',cases)
fig,axes=plt.subplots(2,2,figsize=(12.4,8.9))
a,b,c,d=axes.flat
a.set_title('靠近孔口与完成插入的次数  ·  每组 600 例',loc='left')
for i,entry in enumerate(metrics):
    heights=[entry[k]for k in ['search_near_12p9','search_near_5','insert_start_near_1','success']]
    bars=a.bar(np.arange(4)+(i-1)*.27,heights,width=.245,color=colors[i],label='ABC'[i])
    a.bar_label(bars,padding=2,fontsize=9)
a.set_ylim(0,465)
a.legend(ncol=3,loc='upper right')
a.set_xticks(range(4),['搜孔时曾进入\n孔口投影','搜孔时曾距\n孔心 < 5 mm','开始插入时距\n孔心 < 1 mm','最终成功'])
a.grid(axis='x',visible=False)
b.set_title('初始横向偏差与成功率  ·  按 |Δy| 分组',loc='left')
for i in range(3):
    recs=[g for g in groups if g['sample']=='pooled' and g['variant']=='ABC'[i] and g['group'] in ['dy_lt_10mm','dy_ge_10mm']]
    bars=b.bar(np.arange(2)+(i-1)*.26,[r['rate']for r in recs],width=.235,color=colors[i],label='ABC'[i])
    b.bar_label(bars,labels=[f"{r['rate']:.1%}" for r in recs],padding=3,fontsize=10)
b.set_xticks([0,1],['小于 10 mm  ·  293 例','至少 10 mm  ·  307 例'])
b.legend(ncol=3,loc='upper right')
b.set_ylim(0,.6)
b.yaxis.set_major_formatter(PercentFormatter(1,0))
b.grid(axis='x',visible=False)
m=read(dest/'case_468_1ms.csv')
q=read(dest/'case_468_fsm.csv')
t=col(m,'ms')/1000
c.set_title('案例 468  ·  轴尖已下沉，状态机仍在搜孔',loc='left')
c.plot(t,col(m,'depth_mm'),color=colors[2],lw=2.2,label='真实深度（仅离线记录）')
c.plot(col(q,'time_ms')/1000,col(q,'drop_feedback_mm'),color=colors[1],ls='--',lw=1.65,label='状态机观测到的下沉量')
c.set_xlim(.625,2.5)
c.set_ylim(-5,28)
c.axhline(0,color='#7c8ba1',lw=.75)
c.set_xlabel('回合时间（秒）')
c.set_ylabel('毫米')
c.legend(loc='upper left',fontsize=9)
d.set_title('案例 468  ·  最后 50 毫秒的滤波力',loc='left')
ms=col(m,'ms')
f=col(m,'force_N')
d.plot(ms[-51:],f[-51:],color='#ab453b',lw=2,marker='o',ms=2.3)
d.axhline(85,ls='--',color=colors[0],lw=1.25)
d.text(2418,97,'保护阈值 85 N',color=colors[0])
d.scatter(ms[-1],f[-1],s=24,color='#ab453b')
d.text(2465,321,'334.52 N',ha='right',color='#ab453b')
d.set_xlim(2417,2468)
d.set_ylim(0,365)
d.set_xlabel('回合时间（毫秒）')
d.set_ylabel('滤波力（N）')
save(fig,'HRRL    /    搜孔轨迹与过载案例','A   原幅值        B   仅推理放大至 1.5×        C   训练与推理均为 1.5×        ·        距孔心为轴尖在孔口平面内的投影距离',dest/'diagnostics.png')

