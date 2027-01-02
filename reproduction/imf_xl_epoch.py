"""Build the XL-only, full-epoch iMF schedule from the pinned batch-256 scripts.

The training update, data order, random keys and evaluator are unchanged.
Install alongside the existing scripts. The final decision keeps the same queue contract.
"""
from pathlib import Path
import hashlib
import sys

BASE = 1000800
STRIDE = 5004
PINS = {
    'run_XL.py': '290683850e5311f4bc0cf0b10923820b79c3799fd41fa996e8ad544fb85b0ff7',
    'run_XL_bs256_e20.py': 'f87b4e00602f86f2660409d601cc4a9c459d22df643a320adcfd412bfe2418a8',
    'pipeline.py': '0c2615bc182f2b19a8e1aedea5fb5a24af825ae7ceb5fca670bc61f7543d8809',
    'score.py': '377d90752fc58c8cb5e109430e1a48c51d3c593b6139f448ad6a9a5f0169eccc',
    'review.py': '05946e259b54384dfc5e932869bb6956d2ba67eee89960d2db6442c50ffa2a4e',
}


def once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(old)
    return source.replace(old, new)


# Run both arms of each evaluation while training has yielded GPUs 0 and 2.
# The parent holds I-XL.lock throughout. Only terminal phases can release the queued control.
SCHEDULE = """
def review_path(epoch):
 return out/f'review-bs256-epoch{epoch:02d}.json'
def review_result(epoch):
 v=json.loads(review_path(epoch).read_bytes())
 assert (v['model'],v['batch'],v['seed'],v['epoch'])==('XL',256,99,epoch)
 assert v['policy']==json.loads((N/'policy.json').read_bytes())
 sums=[]
 for n in (1,2):
  path=out/'native-fid'/f'epoch-{epoch:02d}'/f'nfe-{n}'
  row=json.loads((path/'score.json').read_bytes())
  assert row['fid']==v['fid'][n-1] and 0<row['fid']<12
  assert row['step']==base+5004*epoch and row['nfe']==n and row['seed']==99
  assert row['samples']==50000 and (path/'paired-first-batch.npz').stat().st_size>0
  sums.append(row['ema_sha256'])
 assert len(set(sums))==1
 return v
try:
 step=int(sys.argv[2])
 assert size=='XL' and last()==step and 6*5004 < step-base <= 20*5004
 for epoch in range(7,21):
  end=base+5004*epoch
  if step>end:
   assert epoch!=10 or review_result(10)['action']=='extend_to_20'
   review_result(epoch)
   continue
  if step<end:
   train(step,end)
   step=end
  ready()
  check(out/'ema'/str(step)/f'checkpoint_{step}')
  if not review_path(epoch).exists():
   child=sp.Popen(['python3','-B','-u',str(N/'review_XL_epoch.py'),size,str(epoch)],stdin=sp.DEVNULL,pass_fds=(lock.fileno(),))
   event('evaluating',child=child.pid,epoch=epoch,step=step)
   if child.wait():raise RuntimeError('review failed')
  v=review_result(epoch)
  if epoch==10:
   if v['action'] in ('stop_at_10','mixed_review'):
    event('ten_epochs_scored',step=step)
    break
   assert v['action']=='extend_to_20'
   from review import better, delta
   assert all(better(delta(v['fid'],v[k]),v['policy']) for k in ['release_fid','epoch8'])
   dst=out/'retained-bs256'/f'checkpoint_{step}'
   if not dst.exists():
    dst.parent.mkdir(exist_ok=True)
    shutil.copytree(out/f'checkpoint_{step}',dst,copy_function=os.link)
   check(dst)
  elif epoch==20:
   assert v['action']=='finished'
   event('twenty_epochs_scored',step=step)
  else:assert v['action']=='continue'
except Exception as e:
 event('attention',reason=repr(e))
 raise
"""


def build(folder):
    scripts = {}
    for name, sha in PINS.items():
        b = (folder/name).read_bytes()
        if hashlib.sha256(b).hexdigest() != sha:
            raise ValueError(name)
        scripts[name] = b.decode('utf8')
    result = {}
    for src, stop, epochs in [('run_XL.py', 10, '(1,10)'), ('run_XL_bs256_e20.py', 20, '(20,)')]:
        result[f'run_XL_epoch_{stop}.py'] = once(
            scripts[src], f'milestone=u+1 in [epoch_size*k for k in {epochs}]',
            'milestone=(u+1)%epoch_size==0')
    result['score_XL_epoch.py'] = once(scripts['score.py'], 'choices=[0,1,8,10,20]', 'choices=range(21)')
    s = once(scripts['review.py'], 'k in (1,10,20)', "model=='XL' and k in range(7,21)")
    s = once(s, "N/'score.py'", "N/'score_XL_epoch.py'")
    # The same controller handles a qualified extension, retaining the lock until the final pair.
    start = s.index(" if action=='extend_to_20':")
    result['review_XL_epoch.py'] = s[:start] + s[s.index(' return 0',start):]
    s = scripts['pipeline.py'].split('try:\n step=int(sys.argv[2])')[0]
    s = once(s, "assert size in ('B','XL')", "assert size=='XL'")
    s = once(s, "N/f'run_{size}.py'", "N/('run_XL_epoch_10.py' if end<=1050840 else 'run_XL_epoch_20.py')")
    result['pipeline_XL_epoch.py'] = s + SCHEDULE
    for name, source in result.items():
        compile(source, name, 'exec')
        f = folder/name
        if not f.exists():
            with f.open('x', encoding='utf8', newline='\n') as fp:
                fp.write(source)
        if source != f.read_text(encoding='utf8'):
            raise ValueError(f'Existing file differs {name}')
    print('Validated epoch targets', [BASE+STRIDE*i for i in range(7,11)])


if __name__ == '__main__':
    build(Path(sys.argv[1]).resolve())
