"""Paired validation protocol. Do not write to a training run."""
from pathlib import Path
import json, os, sys, time

P=Path(__file__).resolve().parent
R=P.parent
B=R/'imagenet-b2-xt-40e-20261216'
X=R/'imagenet-l-xl-20261216'
A=R/'imagenet-b2-ablation-72k-20261216'
H=R/'imagenet-b2-bellman-sampler-20261216'
def read(p):return json.loads(Path(p).read_text())
def save(p,d):
    p=Path(p)
    p.parent.mkdir(exist_ok=True,parents=True)
    t=p.with_suffix('.'+str(os.getpid())+'.part')
    t.write_text(json.dumps(d,indent=2,sort_keys=True,allow_nan=False)+'\n')
    os.replace(t,p)
def make(site):
    cases=[]
    def add(name,size,arm,step,grid,lam,ckpt,record):
        cases.append(dict(name=name,size=size,arm=arm,step=step,grid=grid,
            protocol='b2-bf16-ema-v1' if size=='b' else 'zhu8-fp32-ema-v1',
            samples=50000 if size=='b' else 50176,lam=lam,
            checkpoint=str(ckpt),record=str(record)))
    if site==112:
        arm='lr3e-6_w0p1_official_state'
        d=B/'arms'/arm
        for n,g in [(1,[1.,0.]),(2,[1.,.36,0.])]:
            add(f'b_xt_114k_n{n}','b',arm,114000,g,.1,d/'checkpoints/checkpoint-step0114000.pt',d/'eval/step-0114000.json')
    elif site==181:
        for arm,step,grid in [
            ('xl_xt',6000,[1.,0.]),('xl_vt_long',12000,[1.,.5,0.]),
            ('l_vt_long',12000,[1.,.2,0.]),
            ('xl_vt',6000,[1.,.5,0.]),('xl_vt_mf',6000,[1.,.5,0.]),
            ('xl_xt_mf',6000,[1.,0.])]:
            size=arm.split('_')[0]
            d=X/'arms'/arm
            add(f'{arm}_{step//1000}k_n{len(grid)-1}',size,arm,step,grid,0 if arm.endswith('_mf') else .1,
                d/'checkpoints'/f'checkpoint-step{step:07d}.pt',d/'eval'/f'step-{step:07d}.json')
        for n in (2,4,6):
            for lam,tag,arm in [(.1,'bf','lr3e-6_w0p1_official_state'),(0,'mf','lr3e-6_w0_state')]:
                g=[1.,*(.36*.55**i for i in range(n-1)),0.]
                add(f'b_xt_{tag}_60k_n{n}','b',arm,60000,g,lam,H/(tag+'60.pt'),A/'arms'/arm/'eval/step-0060000.json')
    else:raise ValueError(site)
    return dict(site=site,fit_samples=2048,fit_seed=82731,ridge=.001,alpha=.5,
        seeds=[0,103,211],min_mean_gain=.01,early_stop='stop on any non-improvement',
        cases=cases)
def baseline(c):
    d=read(c['record'])
    assert d['arm']==c['arm'] and d['step']==c['step']
    options=[row[k] for row in d['rows'] for k in ['selected','uniform'] if k in row]
    match=[v for v in options if v['grid']==c['grid'] and v['samples']==c['samples'] and v['seed']==0]
    assert match and 0<match[0]['fid']<100 and len(set(v['fid'] for v in match))==1,(c['name'],match)
    return match[0]['fid']
def safe112(margin):
    st=read(B/'status.json')
    if st['phase']!='running' or st['eval_pid'] or st['failures'] or time.time()-st['updated']>125:
        return False
    gates=read(B/'protocol.json')['eval_steps']
    return min((s-st['step'] for s in gates if str(s) not in st['evaluations']),default=100000)>margin
if __name__=='__main__':
    data=make(int(sys.argv[1]))
    for c in data['cases']:
        if Path(c['record']).exists():
            print(c['name'],baseline(c),Path(c['checkpoint']).exists())
        else:print('waiting for baseline',c['name'])
    dest=P/'plan.json'
    if dest.exists():assert read(dest)==data
    else:save(dest,data)
