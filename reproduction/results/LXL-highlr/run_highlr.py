"""6 independent single-GPU lanes. Each lane cycles through its own models at each gate."""
from stage import R,read,write,train,invoke,query,idle,cfg
import os,sys,fcntl,time,traceback,math
arms=cfg['primary']
steps=cfg['gates']

def output(n,t):return R/'arms'/n/'eval'/f'step-{t:07d}.json'
def ck(n,t):return R/'arms'/n/'checkpoints'/f'checkpoint-step{t:07d}.pt'
def checked(n,t):
    p=output(n,t)
    if not p.is_file():return False
    rec=read(p);ref=read(output(arms[n]['size']+'_source',0))
    assert rec['arm']==n and rec['step']==t and rec['sha256']==ref['sha256']
    assert [r['nfe'] for r in rec['rows']]==[1,2,4,6]
    for a,b in zip(rec['rows'],ref['rows']):
        for k in (['selected','uniform'] if a['nfe']==2 else ['selected']):
            v=a[k];g=v['grid']
            assert g==b[k]['grid'] and v['samples']==50176 and v['seed']==0 and math.isfinite(v['fid']) and v['fid']>0
            assert len(g)==a['nfe']+1 and g[0]==1 and g[-1]==0 and all(i>j for i,j in zip(g,g[1:]))
    return True

def lane(i):
    return [(n,t) for t in steps for n,a in arms.items() if a['gpu']==i]
def main():
    lock=(R/'live.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    active={};failed={}
    assert [len(lane(i)) for i in range(6)]==[3,3,3,3,12,12]
    while True:
        for i,(n,t,task,proc) in list(active.items()):
            code=proc.poll()
            if code is None:continue
            del active[i]
            s=read(R/'arms'/n/'status.json')
            success=(checked(n,t) if task=='fid' else s.get('status')=='complete' and s['step']==t and ck(n,t).exists())
            print('exit',i,n,t,task,code,success,flush=True)
            if code or not success:failed[n]=dict(task=task,t=t,code=code)
        done={n:[t for t in steps if checked(n,t)] for n in arms}
        complete=all(ts==steps for ts in done.values())
        free=query()
        for i in range(6):
            if i in active or not idle(free,i):continue
            todo=[(n,t) for n,t in lane(i) if n not in failed and t not in done[n]]
            if not todo:continue
            n,t=todo[0]
            task='fid' if ck(n,t).is_file() else 'train'
            try:
                if task=='train':
                    proc=train(n,arms[n],t,i)
                else:
                    proc=invoke(i,['eval_12k.py',n,ck(n,t),t],n+'.fid.log')
                active[i]=(n,t,task,proc)
                print('start',time.time(),i,n,t,task,proc.pid,flush=True)
                time.sleep(1)
            except Exception as exc:
                if 'busy' not in str(exc):
                    traceback.print_exc()
                    failed[n]=dict(task=task,t=t,error=str(exc))
        write(R/'status.json',dict(phase='complete' if complete else 'needs_attention' if failed else 'running',
            updated=time.time(),active={str(i):dict(arm=n,target=t,task=k,pid=p.pid) for i,(n,t,k,p) in active.items()},
            steps={n:read(R/'arms'/n/'status.json').get('step',0) for n in arms},checked=done,failures=failed))
        if complete and not active:break
        if failed and not active and all(n in failed or done[n]==steps for n in arms):break
        time.sleep(15)
if __name__=='__main__':main()
