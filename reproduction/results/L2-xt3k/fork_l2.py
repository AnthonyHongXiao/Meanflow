"""Resume six L/2 branches from one specific 3K XT checkpoint. Run in a new directory."""
from pathlib import Path
import json, math, fcntl, os, time, sys, hashlib, tempfile, shutil, traceback

R = Path(__file__).resolve().parent
PREV = R.parent / 'imagenet-l-xl-highlr-20261217'
SOURCE = PREV/'arms/l_xt_lr1e-5_w0p3'
CK = SOURCE/'checkpoints/checkpoint-step0003000.pt'
DIGEST = 'd0a0f34585f31dcacaf74673239dd869bdf191da4ff12482d080a6cee2084269'
STEPS = (6000,9000,12000)
ARMS = {
    f'l_{tag}_{sched}_w{str(lam).replace(".", "p")}':dict(
        mode=mode, weight=lam, schedule=sched, lr=3e-6, size='l')
    for sched,lam in [('linear',0.3),('direct',0.3),('direct',0.1)]
    for tag,mode in [('xt','state'),('vt','velocity')]
}

def load(p):
    return json.loads(p.read_text()) if p.exists() else {}

def write(p,data):
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,indent=2)+'\n')
    tmp.replace(p)

def rate(schedule,step):
    assert step>=3001 and schedule in ('linear','direct')
    if schedule=='linear' and step<4000:
        return 1e-5 + (3e-6-1e-5)*(step-3000)/1000.
    return 3e-6

def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def initialize():
    assert not (R/'protocol.json').exists() and len(ARMS)==6
    assert digest(CK)==DIGEST
    cfg=load(PREV/'protocol.json')
    initial=load(SOURCE/'official-start.json')
    raw=load(SOURCE/'eval/step-0003000.json')
    assert CK.samefile(raw['checkpoint']) and raw['step']==3000
    assert abs(raw['rows'][0]['selected']['fid']-3.866923)<1e-6
    assert initial['source_checkpoint_sha256']==cfg['l']['sha256']==raw['sha256']
    assert initial['learning_rate']==1e-5 and initial['bellman_weight']==0.3
    assert initial['parameterization']=='state' and not initial['resume']
    assert initial['seed']==137 and initial['effective_batch_size']==256
    scratch=Path(tempfile.mkdtemp(prefix='meanflow-l2-xt3k-',dir='/var/tmp'))
    assert shutil.disk_usage(scratch).free>200*1024**3
    (R/'logs').mkdir(exist_ok=True)
    ref=Path('arms/l_source/eval/step-0000000.json')
    (R/ref.parent).mkdir(parents=True,exist_ok=True)
    shutil.copy2(PREV/ref,R/ref)
    write(R/'parent-eval.json',raw)
    hashes={}
    for name in ['long_train_base.py','train_arm.py','stage_3k.py','eval_12k.py','sit.py',
                 'bellmanflow_state_sweep_loss.py','bellmanflow_sweep_loss.py','promotion.py']:
        text=(PREV/name).read_text()
        hashes[name]=digest(PREV/name)
        if name=='long_train_base.py':
            assert hashes[name]=='19faed621c9364f603c98797d2c93f84f5316d03655f895eace1aeaa9c033414'
            a=text.index('                if args.warmup_steps:')
            b=text.index('                for group in optimizer.param_groups:',a)
            text=text[:a]+('                learning_rate = rate(args.fork_schedule, global_step + 1)\n')+text[b:]
            text=text.replace('import argparse\n','import argparse\nfrom fork_l2 import rate\n',1)
            text=text.replace('if global_step % args.log_steps == 0 or global_step == 1:',
                              'if global_step % args.log_steps == 0 or global_step == training_start_step + 1:')
        if name=='train_arm.py':
            assert hashes[name]=='5ad66e29556b46b35f3edc3aa47ff092eec6cb0ca2b4281d2232fb897060b9c3'
            text=text.replace('    return parser.parse_args()', '''    parser.add_argument("--fork-schedule", choices=["linear","direct"], required=True)
    parser.add_argument("--parent-sha256", required=True)
    return parser.parse_args()''')
            text=text.replace('        del payload','''        assert initial_step==parsed.max_steps-3000
        assert payload["source_checkpoint_sha256"]==parsed.source_checkpoint_sha256
        if initial_step==3000:
            assert payload["args"]["parameterization"]=="state" and payload["args"]["bellman_weight"]==0.3
            assert payload["args"]["learning_rate"]==1e-5
            assert {int(x["step"]) for x in payload["opt"]["state"].values()}=={3000}
        else:
            for k in ("parameterization","bellman_weight","fork_schedule","parent_sha256","output_dir"):
                assert payload["args"][k]==getattr(parsed,k)
        del payload''')
        compile(text,name,'exec')
        (R/name).write_text(text)
    cfg.update(primary=ARMS,scratch=str(scratch),parent=str(CK),parent_sha256=DIGEST,
               parent_step=3000,first_gate=6000,steps=STEPS,added_steps=9000,
               base_code_sha256=hashes,devices=[0,1,2,3],
               schedule='linear from 1e-5 at step 3000 to 3e-6 at 4000, or direct 3e-6 from 3001')
    write(R/'protocol.json',cfg)

def folder(n):return R/'arms'/n
def checkpoint(n,t):return folder(n)/'checkpoints'/f'checkpoint-step{t:07d}.pt'
def output(n,t):return folder(n)/'eval'/f'step-{t:07d}.json'

def command(n,t,cfg):
    a=ARMS[n]
    resume=CK if t==6000 else checkpoint(n,t-3000)
    if t==6000:
        assert resume.is_file() and not folder(n).exists()
    else:
        assert output(n,t-3000).exists() and resume.samefile(folder(n)/'checkpoints/checkpoint-last.pt')
    return ['train_arm.py','--output-dir',folder(n),'--source-checkpoint',cfg['l']['weights'],
        '--source-checkpoint-sha256',cfg['l']['sha256'],'--resume',resume,
        '--model','SiT-L/2','--data-dir',cfg['data'],'--parent-sha256',DIGEST,
        '--method','bellmanflow_relax','--parameterization',a['mode'],'--fork-schedule',a['schedule'],
        '--learning-rate',3e-6,'--bellman-weight',a['weight'],'--cfg-omega',0.2,'--cfg-kappa',0.92,
        '--cfg-min-t',0.,'--cfg-max-t',0.8,'--cfg-prob',0.1,'--ratio-r-not-equal-t',0.25,
        '--effective-batch-size',256,'--batch-size',32,'--gradient-accumulation-steps',8,
        '--checkpoint-steps',1000,'--eval-steps',3000,'--log-steps',10,'--max-steps',t,
        '--max-wall-seconds',30*86400,'--seed',137,'--num-workers',4,'--warmup-steps',0,
        '--relax-start-step',750]

def confirmed(n,t,cfg):
    p=output(n,t)
    if not p.exists():return False
    q=load(p)
    assert q['arm']==n and q['step']==t and q['sha256']==cfg['l']['sha256']
    assert q['policy']=='fixed-on-source' and q['scorer']=='zhuyu-8x128x49-fp32-adm'
    assert Path(q['checkpoint'])==checkpoint(n,t)
    assert [r['nfe'] for r in q['rows']]==[1,2,4,6]
    for row in q['rows']:
        k=row['nfe']
        assert row['selected']['grid']==cfg['grids']['l'][str(k)]
        if k==2:assert row['uniform']['grid']==[1,.5,0]
        for f in ['uniform','selected','preferred']:
            if f in row:
                z=row[f]
                assert z['seed']==0 and z['samples']==50176 and 0<z['fid']<math.inf
    return True

def trained(n,t):
    d=folder(n)
    a=load(d/'args.json')
    s=load(d/'status.json')
    assert s['step']==t and s['status']=='complete' and checkpoint(n,t).is_file()
    assert a['parameterization']==ARMS[n]['mode'] and a['bellman_weight']==ARMS[n]['weight']
    assert a['fork_schedule']==ARMS[n]['schedule'] and a['parent_sha256']==DIGEST
    assert Path(a['resume'])==(CK if t==6000 else checkpoint(n,t-3000))
    rows=[json.loads(x) for x in (d/'train_metrics.jsonl').read_text().splitlines()]
    assert rows[-1]['step']==t and rows[0]['step']==3001
    for z in rows:
        assert math.isclose(z['learning_rate'],rate(ARMS[n]['schedule'],z['step']),abs_tol=1e-14)
        assert math.isclose(z['weighted_bellman_loss'],ARMS[n]['weight']*z['bellman_loss'],abs_tol=1e-6)
    shutil.copy2(d/'args.json',d/f'args-to-{t}.json')

def main():
    lock=(R/'fork.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if '--setup' in sys.argv:
        initialize()
    from stage_3k import invoke,query,idle,cfg
    assert cfg['primary']==ARMS and cfg['parent_sha256']==DIGEST and Path(cfg['parent'])==CK
    assert rate('linear',3001)>rate('linear',3500)>rate('linear',4000)==rate('direct',3001)
    assert math.isclose(rate('linear',3500),6.5e-6)
    assert rate('linear',6001)==rate('linear',9001)==3e-6
    if '--check' in sys.argv:
        for n in ARMS:command(n,6000,cfg)
        print('verified',list(ARMS));return
    if '--setup' not in sys.argv:assert digest(CK)==DIGEST
    live={};failed={}
    while True:
        for i,(n,t,task,p) in list(live.items()):
            code=p.poll()
            if code is None:continue
            del live[i]
            try:
                if code:raise RuntimeError(f'exit {code}')
                if task=='train':trained(n,t)
                else:assert confirmed(n,t,cfg)
                print('finished',i,n,t,task,time.time(),flush=True)
            except Exception as e:
                traceback.print_exc()
                failed[n]=dict(stage=task,target=t,error=repr(e))
        done={n:[t for t in STEPS if confirmed(n,t,cfg)] for n in ARMS}
        used={x[0] for x in live.values()}
        ready=[]
        for n,ts in done.items():
            if n in failed or n in used or len(ts)==3:continue
            t=STEPS[len(ts)]
            ready.append((not checkpoint(n,t).exists(),t,list(ARMS).index(n),n))
        ready.sort()
        for i in range(4):
            if not ready:break
            if i in live or not idle(query(),i):continue
            train,t,_,n=ready.pop(0)
            task='train' if train else 'fid'
            try:
                assert shutil.disk_usage(cfg['scratch']).free>100*1024**3
                if train:cmd=command(n,t,cfg)
                else:
                    trained(n,t)
                    cmd=['eval_12k.py',n,checkpoint(n,t),t]
                p=invoke(i,cmd,n+'.'+task+'.log')
                live[i]=(n,t,task,p)
                print('start',i,n,t,task,p.pid,time.time(),flush=True)
            except Exception as e:
                if 'busy' in str(e):continue
                traceback.print_exc()
                failed[n]=dict(stage=task,target=t,error=repr(e))
        final=not live and all(n in failed or len(ts)==len(STEPS) for n,ts in done.items())
        write(R/'status.json',dict(phase='needs_attention' if failed else ('complete' if final else 'running'),
              pid=os.getpid(),updated=time.time(),checked=done,failures=failed,
              active={str(i):dict(arm=n,target=t,task=k,pid=p.pid) for i,(n,t,k,p) in live.items()},
              steps={n:load(folder(n)/'status.json').get('step',3000) for n in ARMS}))
        if final:break
        time.sleep(12)

if __name__=='__main__':
    main()
