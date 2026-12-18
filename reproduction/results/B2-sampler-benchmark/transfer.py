"""Evaluate candidate grids with the training scorer and frozen-checkpoint controls on GPU 6 only."""
from pathlib import Path
import os,sys,json,subprocess as sp,time
from readout_plan import read,save,P
X=P.parent/'imagenet-l-xl-highlr-20261217'
sys.path.insert(0,str(X))
from promotion import eligible,approved
cfg=read(X/'protocol.json')
def check(n,size,method,g,ref):
    pairs=[]
    sha=cfg[size]['sha256']
    item=dict(method=method,grid=g,pairs=pairs,size=size,nfe=n,source=ref,enabled=False)
    for step in (3000,6000):
        for mode in ('xt','vt'):
            arm=f'{size}_{mode}_lr1e-5_w0p3'
            root=X/'arms'/arm
            ck=root/'checkpoints'/f'checkpoint-step{step:07d}.pt'
            path=root/'eval'/f'step-{step:07d}.json'
            if not path.is_file():
                item['deferred']=str(path)
                return item
            data=read(path)
            assert data['sha256']==sha and data['arm']==arm and data['step']==step
            a=next(z['selected'] for z in data['rows'] if z['nfe']==n)
            assert a['seed']==0 and a['samples']==50176 and a['grid']==cfg['grids'][size][str(n)]
            if g==a['grid']:item['same_as_reference']=True;return item
            f=P/'transfer'/f'{arm}-{step}-{n}.json'
            spec=dict(arm=arm,step=step,grid=g,nfe=n,method=method)
            if not f.exists():save(f,spec)
            assert read(f)==spec
            out=f.with_suffix('.result.json')
            if not out.exists():
                assert ck.exists()
                print('paired transfer',spec,flush=True)
                sp.run([sys.executable,'-B','-u','eval_12k.py',arm,str(ck),str(step),'confirm-grid',str(f)],
                       cwd=X,env=dict(os.environ,PYTHONPATH=cfg['lib']),check=True)
            b=read(out)
            assert b['step']==step and b['grid']==g and b['sha256']==sha and b['samples']==50176 and b['arm']==arm and b['seed']==0
            pairs.append(dict(**b,base=a['fid'],base_grid=a['grid']))
            if b['fid']>=a['fid']:return item
    if eligible(item,size,n,sha):
        item['enabled']=True
        save(P/f'approved-{size}-{n}.json',item)
        assert approved(size,n,sha)==item
    return item
def main():
    rows={}
    for n in (2,4,6):
        src=P/'tables'/f'summary-{n}.json'
        d=read(src)
        assert d['complete'] and d['seeds']==[0,1,2]
        k=d['transfer']
        rows[n]=dict(candidate=k)
        if k:
            m=d['rows'][k]
            assert m['bf_vs_geo']['wins']==3 and m['bf_vs_geo']['mean']<=-.01
            rows[n]['l']=dict(enabled=False,skipped='L/2 restricted to XT-3K forks by user')
            for size in ('xl',):
                for attempt in range(721):
                    rows[n][size]=check(n,size,k,m['grid'],str(src))
                    if 'deferred' not in rows[n][size]:break
                    save(P/'transfer.json',dict(complete=False,rows=rows))
                    if attempt == 0:print('Waiting for XL/2 reference',flush=True)
                    time.sleep(60)
                save(P/'transfer.json',dict(complete=False,rows=rows))
    wait=any(isinstance(v,dict) and 'deferred' in v for row in rows.values() for v in row.values())
    save(P/'transfer.json',dict(complete=not wait,rows=rows))
    if wait:raise RuntimeError('Missing 3K/6K paired eval for transfer')
if __name__=='__main__':main()
