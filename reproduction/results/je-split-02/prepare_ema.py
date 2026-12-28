import sys, os, json, hashlib, importlib.util, time
from pathlib import Path
import torch
import argparse
parser=argparse.ArgumentParser(description='Check trusted project checkpoints and export verified tensor-only EMA files to a private scratch directory.')
parser.add_argument('--root',type=Path,required=True)
J=parser.parse_args().root.resolve()
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8388608),b''):h.update(b)
 return h.hexdigest()
def read(p):return json.loads(p.read_bytes())
def check(size,step,model,source,src,arm,short):
 from run_pair import _make_sit
 from je_probe import native_edge
 meta=read(model/'protocol.json')[size]
 weights=Path(meta['weights']) if step==0 else source
 raw=torch.load(weights,map_location='cpu',mmap=True,weights_only=False)
 if step:
  assert raw['steps']==step and raw['source_checkpoint_sha256']==meta['sha256']
  a=raw['args']
  assert a['recipe']==arm and a['bellman_space']=='state' and a['method']=='imf_bellman'
  assert a['seed']==137 and a['effective_batch_size']==256 and a['ratio_r_not_equal_t']==.5
  assert a['learning_rate']==3e-6 and a['bellman_weight']==(0 if 'w0' in arm else .1)
  if short:assert sha(weights)==read(source.with_suffix('.json'))['ema_file_sha256']
  state=raw['ema']
 else:
  assert sha(weights)==meta['sha256']
  state=raw['ema'] if 'ema' in raw else raw
 assert all(torch.is_tensor(v) for v in state.values())
 dest=J/(size+('-control' if 'w0' in arm else '')+'-'+str(step)+'-ema.pt')
 if not dest.exists():
  tmp=dest.with_suffix('.tmp');torch.save(dict(ema=state),tmp);tmp.replace(dest)
 data=torch.load(dest,map_location='cpu',weights_only=True,mmap=True)['ema']
 assert set(state)==set(data) and all(torch.equal(data[k],v) for k,v in state.items())
 name='native_sit_'+size
 spec=importlib.util.spec_from_file_location(name,model/'sit.py')
 native=importlib.util.module_from_spec(spec);spec.loader.exec_module(native)
 old=native.SiT_models['SiT-'+size.upper()+'/2'](input_size=32,learn_sigma=(size=="xl"),num_classes=1000,use_cfg=True,fused_attn=False,qk_norm=False).eval().requires_grad_(False)
 old.load_state_dict(state,strict=True)
 with torch.no_grad():
  g=torch.Generator().manual_seed(19)
  x=torch.randn(2,4,32,32,generator=g)
  y=torch.randint(1000,(2,),generator=g)
  pred=x-old(x,torch.zeros(2),torch.ones(2),y=y)
  del old,raw
  new=_make_sit(size.upper()).requires_grad_(False).eval()
  new.load_state_dict(data,strict=True)
  actual=native_edge(lambda a,b,c:new(a,b,c,y=y))(x,1.,0.)
  torch.testing.assert_close(pred,actual,rtol=2e-5,atol=2e-5)
  dev=(pred-actual).abs().max().item()
 info=dict(model=size.upper(),step=step,arm=arm if step else 'released',source_sha256=meta['sha256'],ema_sha256=sha(dest),tensors=len(data),strict=True,one_step_max_error=dev)
 print(info,flush=True)
 dest.with_suffix('.json').write_text(json.dumps(info))
if __name__=='__main__':
 import traceback
 cfg=read(J/'locations.json')
 sys.path.insert(0,cfg['src'])
 for b in cfg['queue']:
  try:check(b[0],b[1],Path(b[2]),Path(b[3]),cfg['src'],b[4],b[5])
  except Exception:print('ERROR',b[0],b[1],b[4],flush=True);raise
