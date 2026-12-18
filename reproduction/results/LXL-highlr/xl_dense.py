"""XL/2 only. One lane per mode, 3K-6K dense evaluation, fixed-path LR decisions."""
import os,sys,time,math,signal,fcntl,shutil,traceback,statistics
from pathlib import Path
from stage_3k import R,read,write,cfg,query,idle,invoke
from run_highlr import ck,output,checked
from manage_3k import choose,Observed

arms={k:a for k,a in cfg['primary'].items() if a['size']=='xl'}
gates=[3000,4000,5000,6000,9000,12000]
extra=[15000,18000,21000,24000]
lower={1e-5:3e-6,3e-6:1e-6,1e-6:1e-6}
def directory(n):return R/'arms'/n

def rising(history):
    return any(a<b<c for a,b,c in zip(history,history[1:],history[2:]))

def metric(n,t):
    assert checked(n,t)
    scores=[r['selected']['fid'] for r in read(output(n,t))['rows']]
    return scores[0] if arms[n]['mode']=='state' else statistics.mean(scores[1:])

def proposal(n,t):
    assert t in [6000,9000,12000]+extra
    start=t-3000
    lr=arms[n]['lr']
    last_change=3000
    for k in [9000,12000]+extra:
        if k>=t:break
        rec=read(directory(n)/f'decision-{k}.json')
        if rec['lr']!=lr:last_change=k-3000
        lr=rec['lr']
    times=[k for k in gates+extra if last_change<=k<=start]
    values=[metric(n,k) for k in times]
    decline=rising(values)
    new_lr=lower[lr] if decline else lr
    return dict(arm=n,mode=arms[n]['mode'],target=t,previous_lr=lr,lr=new_lr,weight=arms[n]['weight'],
                times=times,scores=values,two_increases=decline,changed=lr!=new_lr)

def record(n,t):
    f=directory(n)/f'decision-{t}.json'
    d=proposal(n,t)
    if f.is_file():assert read(f)==d
    else:write(f,d)
    return d

def training(n,t,gpu):
    d=record(n,t)
    out=directory(n)
    args=read(out/'official-start.json')
    assert args['model']=='SiT-XL/2' and not args['resume']
    assert args['parameterization']==arms[n]['mode'] and args['bellman_weight']==d['weight']
    assert args['source_checkpoint_sha256']==cfg['xl']['sha256']
    assert Path(args['output_dir'])==out
    saved=out/'checkpoints/checkpoint-last.pt'
    assert saved.samefile(ck(n,t-3000)) and checked(n,t-3000)
    args.update(resume=str(saved),max_steps=t,learning_rate=d['lr'],eval_steps=1000 if t==6000 else 3000)
    cmd=['train_arm.py']
    for key,val in args.items():
        if isinstance(val,bool):
            if val:cmd.append('--'+key.replace('_','-'))
        else:cmd.extend(['--'+key.replace('_','-'),val])
    assert shutil.disk_usage(cfg['scratch']).free>110*1024**3
    return invoke(gpu,cmd,n+'.out')

def archive(n,t):
    out=directory(n)
    s=read(out/'status.json')
    a=read(out/'args.json')
    assert s['status']=='complete' and s['step']==t and ck(n,t).is_file()
    assert a['learning_rate']==record(n,t)['lr']==sane_lr(n,t)
    assert a['bellman_weight']==arms[n]['weight'] and a['parameterization']==arms[n]['mode']
    assert Path(a['resume'])==out/'checkpoints/checkpoint-last.pt'
    if t==6000:assert all(ck(n,q).is_file() for q in (4000,5000))
    write(out/f'args-to-{t}.json',a)

def sane_lr(n,t):
    import json
    z=json.loads((directory(n)/'train_metrics.jsonl').read_text().splitlines()[-1])
    assert z['step']==t
    return z['learning_rate']

def protect(n):
    # Only needed for the two inherited training processes. Their last.pt
    # is atomically replaced every 1K but the old code keeps just every 3K.
    f=directory(n)/'checkpoints/checkpoint-last.pt'
    if ck(n,5000).exists() or f.samefile(ck(n,4000)):return
    import torch
    x=torch.load(f,map_location='cpu',mmap=True,weights_only=False)
    t=x['steps']
    assert t==5000 and x['args']['output_dir']==str(directory(n))
    os.link(f,ck(n,t))
    assert ck(n,t).samefile(f)
    print('preserved',n,t,time.time(),flush=True)

def ranking():
    best={};where={}
    for n in arms:
        scores=[(t,read(output(n,t))['rows']) for t in gates]
        minima=[min((r[i]['selected']['fid'],t) for t,r in scores) for i in range(4)]
        best[n]=[a for a,b in minima];where[n]=[b for a,b in minima]
    return dict(**choose(list(arms),best),at=where,gates=gates,
                criterion='fixed paths, XT NFE1, VT mean ranks NFE2/4/6',lr_by_segment={
                n:{t:read(directory(n)/f'decision-{t}.json')['lr'] for t in (6000,9000,12000)} for n in arms})

def adoption():
    b=read(R/'status.json')
    old=int((R/'cadence.pid').read_text())
    def check_process(pid,script):
        p=Path('/proc')/str(pid)
        assert p.stat().st_uid==os.getuid() and (p/'cwd').resolve()==R
        v=(p/'cmdline').read_text().split('\x00')
        assert script in v
        return v
    check_process(old,'manage_3k.py')
    assert set(b['active'])=={'4','5'}
    active={}
    for gpu,ob in b['active'].items():
        n=ob['arm'];pid=ob['pid'];i=int(gpu)
        assert n in arms and ob['target']==6000 and ob['task']=='train' and arms[n]['gpu']==i
        v=check_process(pid,'train_arm.py')
        assert str(directory(n)) in v and '--resume' in v and ck(n,4000).exists()
        assert read(directory(n)/'status.json')['step']<6000
        assert proposal(n,6000)['lr']==read(directory(n)/'args.json')['learning_rate']
        active[i]=(n,6000,'train',Observed(pid))
    return old,active

def tests():
    assert not rising([3,4,3]) and rising([3,4,5]) and rising([9,3,4,5])
    assert not rising([1,1,2]) and not rising([1,2])
    assert len(arms)==8 and {a['gpu'] for a in arms.values()}=={4,5}
    for n in arms:
        assert checked(n,3000) and read(directory(n)/'official-start.json')['max_steps']==3000
        assert proposal(n,6000)['lr']==arms[n]['lr']
    print('XL/2 preflight passed',flush=True)

def main():
    tests()
    old,live=adoption()
    if '--check' in sys.argv:
        print('adoptable',old,[(g,v[0],v[-1].pid) for g,v in live.items()])
        return
    assert '--replace-manager' in sys.argv
    lock=(R/'live.lock').open('a')
    extra_lock=(R/'dense.lock').open('a')
    fcntl.flock(extra_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    for x in ('schedule.json','status.json','cadence.pid'):
        backup=R/(x+'.before-xl-dense')
        assert not backup.exists()
        shutil.copy2(R/x,backup)
    for n,_,_,_ in live.values():
        record(n,6000)
        protect(n)
    assert adoption()[0]==old
    os.kill(old,signal.SIGTERM) # Only the verified scheduler. Keep the two live workers.
    fcntl.flock(lock,fcntl.LOCK_EX)
    (R/'cadence.pid').write_text(str(os.getpid())+'\n')
    write(R/'schedule.json',dict(gates=gates,extension=extra,lanes={n:v['gpu'] for n,v in arms.items()},
          retired='old L/2 stopped by user; see separate XT-3K forks',
          rule='two strict successive FID increases since last LR change, at segment ends from 6K onward',
          lr_ladder=[1e-5,3e-6,1e-6],xt='NFE 1',vt='arithmetic mean frozen NFE 2/4/6',
          selection='min XT NFE1, VT mean ranks of minima for calibrated 2/4/6, preserve pairs'))
    print('adopted',[(i,n,p.pid) for i,(n,t,task,p) in live.items()],flush=True)
    failed={};selection={}
    while True:
        for i,(n,t,task,p) in list(live.items()):
            if isinstance(p,Observed):protect(n)
            code=p.poll()
            if code is None:continue
            del live[i]
            try:
                if code:raise RuntimeError(f'exit {code}')
                if task=='train':archive(n,t)
                else:assert checked(n,t)
                print('finished',i,n,t,task,time.time(),flush=True)
            except Exception as e:
                traceback.print_exc()
                failed[n]=dict(stage=task,target=t,error=repr(e))
        done={n:[t for t in gates+extra if checked(n,t)] for n in arms}
        if not selection and not live and all(ts==gates for ts in done.values()):
            selection['xl']=ranking()
            write(R/'selection-xl.json',selection['xl'])
        winners=selection.get('xl',{}).get('selected',[])
        for i in (4,5):
            if i in live or not idle(query(),i):continue
            todo=[]
            for n,a in arms.items():
                if a['gpu']!=i or n in failed:continue
                expected=gates+(extra if n in winners else [])
                if done[n]==expected:continue
                assert done[n]==expected[:len(done[n])]
                t=expected[len(done[n])]
                # Evaluate all saved milestones in order before starting a new arm on this GPU.
                todo.append((not ck(n,t).exists(),t,list(arms).index(n),n))
            if not todo:continue
            is_train,t,_,n=min(todo)
            task='train' if is_train else 'fid'
            try:
                if is_train:
                    t=max(6000,t)
                    p=training(n,t,i)
                else:
                    p=invoke(i,['eval_12k.py',n,ck(n,t),t],n+'.fid.log')
                live[i]=(n,t,task,p)
                print('start',i,n,t,task,p.pid,time.time(),flush=True)
            except Exception as e:
                if 'busy' in str(e):continue
                traceback.print_exc()
                failed[n]=dict(stage=task,target=t,error=repr(e))
        final=bool(selection) and not live and all(ts==gates+(extra if n in winners else []) for n,ts in done.items())
        write(R/'status.json',dict(phase='complete' if final else ('needs_attention' if failed else 'running'),
            manager='xl_dense.py',pid=os.getpid(),updated=time.time(),active={
                str(i):dict(arm=n,target=t,task=k,pid=p.pid) for i,(n,t,k,p) in live.items()},
            steps={n:read(directory(n)/'status.json').get('step',0) for n in arms},
            checked=done,selection=selection,failures=failed))
        if final:break
        time.sleep(12)

if __name__=='__main__':main()
