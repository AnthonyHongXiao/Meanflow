"""4+2 single-GPU allocation, ladder every 3000 steps. No external dependencies beyond stage.py."""
import os,sys,signal,json,math,time,fcntl
from pathlib import Path
from stage_3k import R,read,write,train,invoke,query,idle,cfg
from run_highlr import checked,ck,output
arms=cfg['primary']
gates=[3000,6000,9000,12000]
extra=[15000,18000,21000,24000]
def names(size):return [n for n,a in arms.items() if a['size']==size]
def recipe(n):return n.split('_',2)[-1]
def mode(n):return n.split('_')[1]
def choose(group,values):
    # Window best across 3/6/9/12K at fixed paths; uniform two-step is a secondary endpoint.
    by={k:[n for n in group if mode(n)==k] for k in ('xt','vt')}
    xt=min(by['xt'],key=lambda n:(values[n][0],n))
    def rank(n,j):
        vs=[values[v][j] for v in by['vt']]
        return 1+sum(x<values[n][j] for x in vs)+.5*(vs.count(values[n][j])-1)
    ranks={n:sum(rank(n,j) for j in (1,2,3))/3 for n in by['vt']}
    vt=min(by['vt'],key=lambda n:(ranks[n],sum(values[n][1:]),n))
    selected=[n for n in group if recipe(n) in (recipe(xt),recipe(vt))]
    return dict(xt=xt,vt=vt,vt_mean_rank=ranks,selected=selected,best=values)
def select(size):
    group=names(size)
    values={};at={}
    for n in group:
        rows=[read(output(n,t))['rows'] for t in gates]
        best=[min((rs[j]['selected']['fid'],t) for rs,t in zip(rows,gates)) for j in range(4)]
        values[n]=[v for v,t in best];at[n]=[t for v,t in best]
    return dict(**choose(group,values),at=at,gates=gates,multi='source-frozen 2/4/6, equal mean ranks')
def verify(n,initial=False):
    a=read(R/'arms'/n/'args.json')
    base=cfg[arms[n]['size']]
    assert a['source_checkpoint_sha256']==base['sha256'] and a['source_checkpoint']==base['weights']
    assert a['parameterization']==arms[n]['mode'] and a['learning_rate']==arms[n]['lr'] and a['bellman_weight']==arms[n]['weight']
    assert a['effective_batch_size']==256 and a['seed']==137 and a['method']=='bellmanflow_relax'
    if initial:
        assert not a['resume']
        v=R/'arms'/n/'official-start.json'
        if not v.exists():write(v,a)
        assert read(v)==a
    elif a['resume']:
        assert Path(a['resume']).resolve()==(R/'arms'/n/'checkpoints'/'checkpoint-last.pt').resolve()
    return a
class Observed:
    def __init__(self,pid):self.pid=pid
    def poll(self):
        p=Path('/proc')/str(self.pid)
        if not p.exists():return 0
        try:return None if 'train_arm.py' in (p/'cmdline').read_text().split('\x00') else 0
        except FileNotFoundError:return 0
def adopt():
    s=read(R/'status.json')
    assert len(s['active'])==6 and not s['failures']
    tasks={}
    for i,q in s['active'].items():
        n=q['arm'];pid=q['pid'];proc=Path('/proc')/str(pid)
        assert proc.stat().st_uid==os.getuid() and (proc/'cwd').resolve()==R
        assert q['target']==3000 and q['task']=='train' and arms[n]['gpu']==int(i)
        cmd=(proc/'cmdline').read_text().split('\x00')
        assert 'train_arm.py' in cmd and str(R/'arms'/n) in cmd and '--resume' not in cmd
        assert cmd[cmd.index('--max-steps')+1]=='3000'
        verify(n,True)
        tasks[int(i)]=(n,3000,'train',Observed(pid))
    return tasks
def dry():
    tasks=adopt()
    assert list(sorted(tasks))==list(range(6))
    for size in ['l','xl']:
        group=names(size)
        out=choose(group,{n:[float(i)]*4 for i,n in enumerate(group)})
        assert len(out['selected'])==2
        d={n:[i,100-i,100-i,100-i] for i,n in enumerate(group)}
        assert len(choose(group,d)['selected'])==4
    print('initial sources and selection tests passed',flush=True)
def main():
    dry()
    live=adopt()
    lock=(R/'live.lock').open('a')
    old=int((R/'supervisor.pid').read_text())
    proc=Path('/proc')/str(old)
    assert old==284955 and proc.stat().st_uid==os.getuid() and (proc/'cwd').resolve()==R and 'run_highlr.py' in (proc/'cmdline').read_text().split('\x00')
    os.kill(old,signal.SIGTERM)
    fcntl.flock(lock,fcntl.LOCK_EX)
    write(R/'schedule.json',dict(gates=gates,extension=extra,lanes={n:a['gpu'] for n,a in arms.items()},
        xt='min NFE1 in first 12k',vt='mean ranks of min source-frozen NFE 2,4,6 in first 12k',preserve_pairs=True))
    failed={};selection={}
    while True:
        for i,(n,t,k,p) in list(live.items()):
            code=p.poll()
            if code is None:continue
            del live[i]
            s=read(R/'arms'/n/'status.json')
            ok=checked(n,t) if k=='fid' else s.get('status')=='complete' and s['step']==t and ck(n,t).exists()
            if not code and ok:verify(n,t==3000)
            else:failed[n]=dict(stage=k,step=t,code=code)
            print('end',n,t,k,code,ok,flush=True)
        done={n:[t for t in gates+extra if checked(n,t)] for n in arms}
        for size in ['l','xl']:
            group=names(size)
            if size not in selection and all(set(gates)<=set(done[n]) for n in group) and not any(x[0] in group for x in live.values()):
                selection[size]=select(size);write(R/f'selection-{size}.json',selection[size])
        winners=[n for s in selection.values() for n in s['selected']]
        tasks={i:[(n,t) for t in gates+extra for n,a in arms.items() if a['gpu']==i and
                         (t in gates or n in winners) and t not in done[n] and n not in failed] for i in range(6)}
        free=query()
        for i in range(6):
            if i in live or not tasks[i] or not idle(free,i):continue
            n,t=tasks[i][0];k='fid' if ck(n,t).exists() else 'train'
            try:
                if k=='fid':p=invoke(i,['eval_12k.py',n,ck(n,t),t],n+'.fid.log')
                else:
                    out=R/'arms'/n
                    if t==3000:assert not out.exists()
                    else:
                        verify(n)
                        assert checked(n,t-3000) and (out/'checkpoints'/'checkpoint-last.pt').samefile(ck(n,t-3000))
                    p=train(n,arms[n],t,i)
                live[i]=(n,t,k,p)
                print('start',time.time(),i,n,t,k,p.pid,flush=True)
            except Exception as exc:
                if 'busy' not in str(exc):failed[n]=dict(stage=k,step=t,error=str(exc))
        complete=not live and not failed and len(selection)==2 and all(done[n]==gates+(extra if n in winners else []) for n in arms)
        write(R/'status.json',dict(phase='complete' if complete else 'needs_attention' if failed else 'running',updated=time.time(),
          active={str(i):dict(arm=n,target=t,task=k,pid=p.pid) for i,(n,t,k,p) in live.items()},
          steps={n:read(R/'arms'/n/'status.json').get('step',0) for n in arms},checked=done,selection=selection,failures=failed))
        if complete:break
        time.sleep(15)
if __name__=='__main__':
    if '--dry' in sys.argv:dry()
    else:main()
