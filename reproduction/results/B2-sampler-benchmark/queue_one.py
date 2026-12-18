"""One physical GPU, one evaluation at a time. Every result can be resumed from disk."""
import os,time,math,sys,subprocess as sp,fcntl,traceback
from pathlib import Path
from readout_plan import P, X, B, read, save, safe112, baseline, make
import bellman_readout as br


def decision(c,plan):
    name=c['name']; folder=P/'results'/name
    if not (Path(c['record']).exists() and Path(c['checkpoint']).exists()):
        return dict(phase='waiting_baseline')
    paired=[]
    for seed in plan['seeds']:
        path=folder/f'pair-{seed}.json'
        if not path.exists():
            return dict(phase='pending',seed=seed,n=len(paired))
        v=read(path)
        fit=read(P/'fits'/(name+'.json'))
        assert v['case']==name and v['seed']==seed and v['grid']==c['grid'] and v['step']==c['step']
        assert v['samples']==c['samples'] and v['nfe']==len(c['grid'])-1
        assert v['fit_hash']==br.fingerprint(fit) and fit['key']==br.identity(v['checkpoint_sha256'],c['grid'],c['protocol'])
        assert fit['alpha']==plan['alpha'] and fit['samples']==plan['fit_samples'] and fit['ridge']==plan['ridge']
        assert seed!=0 or v['base']==baseline(c)
        assert all(0<v[k]<math.inf for k in ['base','corrected'])
        assert v['delta']==v['corrected']-v['base']
        paired.append(v)
        if v['delta']>=0:break
    ok=br.passed(fit,paired)
    if ok:
        path=P/'validated'/(br.fingerprint(fit['key'])+'.json')
        if not path.exists():
            save(path,dict(fit=fit,pairs=paired))
            assert br.lookup(v['checkpoint_sha256'],c['grid'],c['protocol'],'cpu') is not None
    return dict(phase='enabled' if ok else 'off',n=len(paired),deltas=[v['delta'] for v in paired])


plan=read(P/'plan.json')
cases={c['name']:c for c in plan['cases']}
def current():return {name:decision(c,plan) for name,c in cases.items()}
def record(phase,**kw):
    save(P/'queue.json',dict(phase=phase,pid=os.getpid(),gpu=6,updated=time.time(),**kw))
def schedule():
    yield 'readout',['b_xt_bf_72k_n1','b_xt_mf_72k_n1']
    for n in [2,4,6]:
        yield 'compare',[n,0]
        yield 'readout',[f'b_xt_{m}_72k_n{n}' for m in ['bf','mf']]
        if n==2:yield 'readout',['xl_xt_6k_n1','xl_vt_long_12k_n2']
        if n==4:yield 'readout',['l_vt_long_12k_n2','xl_vt_6k_n2']
    for s in [1,2]:
        for n in [2,4,6]:
            yield 'compare',[n,s]
            if s==1:yield 'readout',[f'b_xt_{m}_60k_n{n}' for m in ['bf','mf']]
    yield 'transfer',[]
def launch(cmd):
    while not (P/cmd[0]).is_file():
        record('waiting_script',cmd=cmd);time.sleep(10)
    while True:
        u,m,b=sp.check_output(['nvidia-smi','-i','6','--query-gpu=uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip().split(', ')
        if int(m)<180 and int(b)==0:break
        record('waiting_for_gpu',cmd=cmd);time.sleep(8)
    assert u==os.environ['CUDA_VISIBLE_DEVICES']
    print('launch',cmd,time.time(),flush=True)
    proc=sp.Popen([sys.executable,'-B','-u',*cmd],env=dict(os.environ,CUDA_VISIBLE_DEVICES=u))
    record('running',cmd=cmd,worker=proc.pid)
    rc=proc.wait()
    if rc:raise RuntimeError((cmd,rc))
def main():
    tasks=list(schedule())
    assert len(cases)==18 and sorted(cases)==sorted([v for k,vs in tasks if k=='readout' for v in vs])
    assert (P/'plans/frozen.json').is_file()
    if '--check' in sys.argv:
        assert all(v['phase']!='waiting_baseline' for v in current().values())
        print('verified',len(tasks),'groups',len(cases),'cases');return
    lock=(P/'queue.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    save(P/'order.json',tasks)
    while read(P/'initial.json')['phase']=='running':
        record('initial',first=read(P/'initial.json'));time.sleep(8)
    assert read(P/'initial.json')['phase']=='complete'
    for job,args in tasks:
        if job=='readout':
            for name in args:
                while True:
                    d=current();save(P/'decisions.json',d)
                    q=d[name]
                    if q['phase'] in ('off','enabled'):break
                    assert q['phase']=='pending'
                    launch(['validate_readout.py',name,str(q['seed'])])
        elif job=='compare':
            n,seed=args
            dest=P/'tables'/f'{n}-{seed}.json'
            if not dest.exists():launch(['tournament.py',str(n),str(seed)])
            assert read(dest)['complete']
        else:
            launch(['transfer.py'])
    assert all(v['phase'] in ('off','enabled') for v in current().values())
    assert read(P/'transfer.json')['complete']
    record('complete')
if __name__=='__main__':
    try:main()
    except Exception as exc:
        if '--check' not in sys.argv and not isinstance(exc,BlockingIOError):record('failed',error=str(exc))
        traceback.print_exc();raise
