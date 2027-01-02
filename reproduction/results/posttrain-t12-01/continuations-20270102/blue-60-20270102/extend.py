"""Extend the blue trajectory past the original 40-epoch audit without stopping its driver."""
import os, sys, time, json, shutil, hashlib, fcntl
from pathlib import Path as P
Y=P(__file__).resolve().parent
S=Y.parent
F=S/'snap_xt_p50'
old=S/'blue-12k-20270102'
sys.path.insert(0,str(old))
import snap_blue_12k as previous
from snap_blue_12k import check
uuid=(P(os.environ['D'])/'gpu.ids').read_text().splitlines()[1]
read=check.read
def publish(phase,**kw):
    data=dict(phase=phase,pid=os.getpid(),updated=time.time(),arm=check.ARM,gpu=1,
              global_batch=256,epochs=60,end=60*5004,previous_end=200160,targets=list(targets),**kw)
    p=Y/'state.tmp'
    p.write_text(json.dumps(data,indent=2)+'\n')
    p.replace(Y/'state.json')
    print(data,flush=True)
def install(p,txt):
    if not p.exists():
        with p.open('x') as f:f.write(txt)
    assert p.read_text()==txt
def replace(s,a,b):
    assert s.count(a)==1,a
    return s.replace(a,b)
targets=(*range(204000,300240,12000),300240)
assert targets[-2:]==(300000,300240)
def verify():
    assert check.digest(old/'snap_blue_12k.py')=='e96f4f9cab95ed4ddfc12691bbfbdfd16fe7ae343195ac0f9bd72e41def1aaeb'
    assert check.digest(old/'snap_rollout_check.py')=='3f3833e03ef089a74768150d44a126c4cf0f732d7e84058a5b6815b15499a052'
    assert check.digest(S/'code_40e.json')=='5024dee03c9d1ee6cfdd9e68c856fdcebf5c250b2b3853d4e44b9cf3cd41b7f5'
    previous.verify(S,uuid)
    previous.verify_pair(F,108000)
    cfg=read(S/'protocol.json')
    assert cfg['steps_per_epoch']==5004 and cfg['end']==200160
    cfg.update(epochs=60,end=60*5004,targets=sorted(set(cfg['targets'])|set(targets)))
    install(Y/'protocol60.json',json.dumps(cfg,indent=2)+'\n')
    train=replace((S/'train_snap_40e.py').read_text(),"cfg=read(R/'protocol.json')","cfg=read(R/'"+Y.name+"/protocol60.json')")
    compile(train,'train_snap_60e.py','exec')
    install(S/'train_snap_60e.py',train)
    a=(old/'snap_blue_12k.py').read_text()
    a=replace(a,'import snap_rollout_check as check',"sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'blue-12k-20270102'))\nimport snap_rollout_check as check")
    a=replace(a,'(*range(108000, 200160, 12000), 200160)',repr(targets))
    a=replace(a,"cfg = check.verify_source(root)\n    for name","orig = check.verify_source(root)\n    cfg = check.read(Path(__file__).resolve().parent/'protocol60.json')\n    assert cfg == dict(orig, epochs=60, end=300240, targets=sorted(set(orig['targets'])|set(TARGETS)))\n    assert check.digest(root/'train_snap_60e.py')=='"+hashlib.sha256(train.encode()).hexdigest()+"'\n    for name")
    a=replace(a,'== (144000, 200160)','== ()')
    a=replace(a,'96000 <= step','200160 <= step')
    a=replace(a,"'train_snap_40e.py', check.ARM","'train_snap_60e.py', check.ARM")
    compile(a,'driver60.py','exec')
    install(Y/'driver60.py',a)
    import driver60 as new
    new.verify(S,uuid)
    assert list(new.remaining(200160,lambda t:False))==list(targets)
    assert list(new.remaining(300000,lambda t:t<=300000))==[300240]
    assert list(new.remaining(300240,lambda t:True))==[]
    assert all(x in previous.TARGETS+targets for x in range(108000,300240,12000))
    print('PASS 108K scores, source, transition 200160 -> 204000 and 300000 -> 300240',flush=True)
def main():
    os.chdir(S)
    lock=(Y/'continue.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    verify()
    if sys.argv[1]=='check':return
    assert sys.argv[1]=='wait'
    publish('waiting_40')
    while True:
        st=read(F/'status.json')
        if (Y/'hold.request').exists():return publish('held')
        if st['phase']=='complete' and st['step']==200160:break
        if st['phase']=='stopped':return publish('attention',reason=st.get('reason','previous driver stopped'))
        assert st['arm']==check.ARM and st['gpus']==[1] and st['target']<=200160
        time.sleep(20)
    time.sleep(4)
    verify()
    assert not (F/'pause.request').exists()
    for step in previous.TARGETS:previous.verify_pair(F,step)
    saved=read(F/'saved.json')
    assert saved['step']==200160==read(F/'train_status.json')['step']
    assert saved['size']==(F/'latest.pt').stat().st_size>10**10
    assert shutil.disk_usage(S).free>130*2**30
    if not (Y/'full-0200160.pt').exists():os.link(F/'latest.pt',Y/'full-0200160.pt')
    assert (F/'latest.pt').samefile(Y/'full-0200160.pt')
    publish('extending',saved=saved)
    import driver60
    driver60.run(S,uuid)
    assert read(F/'saved.json')['step']==300240
    for step in targets:driver60.verify_pair(F,step)
    publish('complete')
if __name__=='__main__':
    try:main()
    except Exception as e:
        if sys.argv[1]=='wait' and not isinstance(e,BlockingIOError):publish('attention',reason=repr(e))
        raise
