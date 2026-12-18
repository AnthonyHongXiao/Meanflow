import os,time,json,sys,subprocess as sub,fcntl,shutil,traceback
from pathlib import Path
R=Path(__file__).resolve().parent
def read(p):
    return json.loads(p.read_text()) if p.exists() else {}
def write(p,d):
    tmp=p.with_suffix('.part')
    tmp.write_text(json.dumps(d,indent=2,ensure_ascii=False)+'\n')
    tmp.replace(p)
cfg=read(R/'protocol.json')
def query():
    text=sub.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
    return {int(i):(uuid,int(m),int(b)) for i,uuid,m,b in [s.split(', ') for s in text.splitlines()]}
def idle(g,i):
    return i in g and g[i][1]<150 and g[i][2]==0
def invoke(i,cmd,log):
    g=query()
    assert idle(g,i),('busy',i,g[i])
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=g[i][0],OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4',HF_HUB_OFFLINE='1',PYTHONPATH=cfg['lib'],PYTHONUNBUFFERED='1')
    with (R/'logs'/log).open('a') as f:
        return sub.Popen([sys.executable,'-B','-u',*map(str,cmd)],stdout=f,stderr=sub.STDOUT,cwd=R,env=env)
def train(name,arm,step,gpu,micro=32):
    size=arm['size'];src=cfg[size];output=R/'arms'/name
    cmd=['train_arm.py','--model',src['name'],'--output-dir',output,'--data-dir',cfg['data'],
        '--source-checkpoint',src['weights'],'--source-checkpoint-sha256',src['sha256'],
        '--method','bellmanflow_relax','--parameterization',arm['mode'],'--learning-rate',arm['lr'],
        '--bellman-weight',arm['weight'],'--cfg-omega',0.2,'--cfg-kappa',0.92,'--cfg-min-t',0.,
        '--cfg-max-t',0.8 if size=='l' else 0.75,'--cfg-prob',0.1,'--ratio-r-not-equal-t',0.25,
        '--effective-batch-size',256,'--batch-size',micro,'--gradient-accumulation-steps',256//micro,
        '--checkpoint-steps',1000,'--eval-steps',3000,'--log-steps',10,'--max-steps',step,'--max-wall-seconds',30*86400,
        '--seed',137,'--num-workers',4,'--warmup-steps',0,'--relax-start-step',750]
    saved=output/'checkpoints'/'checkpoint-last.pt'
    if saved.is_file():cmd+=['--resume',saved]
    elif output.exists():raise RuntimeError('Existing output directory '+name)
    assert shutil.disk_usage(cfg['scratch']).free>110*1024**3
    return invoke(gpu,cmd,name+'.out')
def main():
    active={}
    failed={}
    waiting=list(cfg['primary'])
    while True:
        for name,p in list(active.items()):
            if p.poll()!=None:
                del active[name]
                s=read(R/'arms'/name/'status.json')
                if p.returncode or s.get('step')!=cfg['first_gate'] or s.get('status')!='complete':
                    failed[name]=dict(exitcode=p.returncode,status=s.get('status'))
        for name in waiting[:]:
            a=cfg['primary'][name]
            if read(R/'arms'/name/'status.json').get('step')==cfg['first_gate']:
                waiting.remove(name)
            elif idle(query(),a['gpu']):
                active[name]=train(name,a,cfg['first_gate'],a['gpu'])
                print('TRAIN',name,a['gpu'],active[name].pid,flush=True)
                waiting.remove(name)
                time.sleep(1)
        write(R/'first-stage.json',dict(updated=time.time(),active={n:p.pid for n,p in active.items()},failed=failed,
             waiting=waiting,steps={k:read(R/'arms'/k/'status.json').get('step',0) for k in cfg['primary']},
             phase='needs_attention' if failed else ('running' if active or waiting else 'complete')))
        if not active and not waiting:break
        time.sleep(20)
if __name__=='__main__':
    with (R/'stage.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_NB|fcntl.LOCK_EX)
        main()
