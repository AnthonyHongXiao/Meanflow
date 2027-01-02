"""Native iMF EMA evaluation. The default action only audits an existing checkpoint on CPU."""
import argparse,os
from pathlib import Path
import sys, time, hashlib, json, math, subprocess
from types import SimpleNamespace as NS
import numpy as np
import jax, jax.numpy as jnp
from flax.training import checkpoints
from flax.traverse_util import flatten_dict
from components import decoder, inception_net, reference
from imf import iMeanFlow, generate
N=Path(__file__).resolve().parent
TRAIN_BS=int(os.environ.get('TRAIN_BS',256))
SEED=int(os.environ.get('SCORE_SEED',99))
assert TRAIN_BS in (256,1024) and SEED in (99,100)
EP=1281167//TRAIN_BS
def runroot(size):
    return N/('I-'+size)
def resultroot(size,k):
    if SEED==99:return runroot(size)/'native-fid'
    return N/('I-'+size)/'paired-seed100'/str(TRAIN_BS)


def load(size,epoch):
    origin={'B':800640,'XL':1000800}[size]
    run=runroot(size)
    assert int((run/'origin').read_text())==origin
    step=origin+EP*epoch
    source=Path(f'iMF-{size}-2-full') if epoch==0 else run/'ema'/str(step)/f'checkpoint_{step}'
    assert (source/'_METADATA').is_file()
    assert (source/'_CHECKPOINT_METADATA').is_file() or (source/'manifest.ocdbt').is_file()
    with jax.default_device(jax.devices('cpu')[0]):
        state=checkpoints.restore_checkpoint(str(source.absolute()),target=None)
        if not epoch:assert int(state['step'])==origin
        else:assert set(state)=={'ema_params'}
        ema=state['ema_params']
        del state
        def specs(e):
            net=iMeanFlow(model_str=f'imfDiT_{size}_2',eval=e)
            def init():
                t=jnp.ones((1,),jnp.int32)
                return net.init({'params':jax.random.key(1)},jnp.ones((1,32,32,4)),t,t)['params']
            return net,flatten_dict(jax.eval_shape(init))
        _,full=specs(False)
        model,used=specs(True)
        flat=flatten_dict(ema)
        assert set(flat)==set(full)
        assert {k[1] for k in full.keys()-used.keys()}=={f'v_heads_{i}' for i in range(8)}
        h=hashlib.sha256()
        for k in sorted(flat):
            x=np.asarray(flat[k])
            assert x.shape==full[k].shape and x.dtype==full[k].dtype and np.isfinite(x).all(),k
            h.update('/'.join(k).encode());h.update(np.ascontiguousarray(x).view(np.uint8))
        print('verified EMA',size,epoch,step,len(flat),h.hexdigest(),flush=True)
    return model,ema,step,h.hexdigest()

def fid(feats):
    mu,sigma=reference()
    assert feats.shape==(50000,2048) and np.isfinite(feats).all()
    v=feats.astype(np.float64)
    diff=np.mean(v,axis=0)-mu.astype(np.float64)
    cov=np.cov(v,rowvar=False)
    sigma=sigma.astype(np.float64)
    tr=np.sqrt(np.linalg.eigvals(sigma.dot(cov)).astype("complex128")).real.sum()
    score=float(diff.dot(diff)+np.trace(sigma)+np.trace(cov)-2*tr)
    assert math.isfinite(score) and score>0
    return score

def resize_func():
    sys.path.append(os.environ['EVAL_TORCH_SITE'])
    import torch
    torch.set_num_threads(2)
    from jax_fid import resize
    def resize_batch(img):
        x=torch.from_numpy(img.astype(np.float32).transpose(0,3,1,2))
        return resize.forward(x).numpy().transpose(0,2,3,1)
    return resize_batch

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('size',choices=['B','XL'])
    parser.add_argument('epoch',type=int,choices=range(1,21))
    parser.add_argument('nfe',type=int,choices=[1,2])
    parser.add_argument('--score',action='store_true')
    args=parser.parse_args()
    if args.score:
        assert jax.default_backend()=='gpu' and jax.device_count()==1
        expected={1:2,2:3}[args.nfe]
        uuid=subprocess.check_output(['nvidia-smi','-i',str(expected),'--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
        assert os.environ['CUDA_VISIBLE_DEVICES']==uuid
    else:assert jax.default_backend()=='cpu'
    size,k,n=args.size,args.epoch,args.nfe
    protocol={('B',1):(8.,.4,.65),('B',2):(8.,.4,.65),('XL',1):(8.,.42,.62),('XL',2):(4.,.36,.64)}
    omega,lo,hi=protocol[size,n]
    root=resultroot(size,k)/f'epoch-{k:02d}'/f'nfe-{n}'
    dst=root/'score.json'
    if args.score and dst.exists():raise FileExistsError(dst)
    model,ema,step,sha=load(size,k)
    # B/2 NFE 2 uses our fixed h=0.5 protocol with official one-step guidance.
    assert step=={'B':800640,'XL':1000800}[size]+k*EP
    official={'B':'9ca8f215329a20cfb66a231b37a524d472e996f6048c1d5d60cef9f827fb3045','XL':'d4dde967d5d5dc31ac90cc9e2b9d474b16054c4c163bd12db834c82eef21f8d2'}
    assert (sha==official[size])==(k==0)
    if size=='B' and k==1:
        assert (sha=='1788323ab3f4d4d22b181aced29f60b6da093e72d6791133c53516527e59a483')==(TRAIN_BS==1024)
    if size=='B':assert (omega,lo,hi)==(8.,.4,.65)
    config=NS(dataset=NS(num_classes=1000,image_size=32,image_channels=4))
    @jax.jit
    def sample(params,idx):
        key=jax.random.fold_in(jax.random.PRNGKey(SEED),idx)
        return generate({'params':params},model,key,80,config,n,omega,lo,hi,sample_idx=idx)
    shape=jax.eval_shape(sample,ema,jnp.int32(0))
    assert shape.shape==(80,32,32,4)
    resize=resize_func()
    assert resize(np.zeros((1,256,256,3),np.uint8)).shape==(1,299,299,3)
    if not args.score:
        print('CPU preflight only, no sampling',shape,n,omega,lo,hi)
        return
    root.mkdir(parents=True,exist_ok=True)
    info=dict(model='iMF-'+size+'/2',ema_sha256=sha,step=step,epoch=k,seed=SEED,batch=80,nfe=n,omega=omega,interval=[lo,hi],grid=np.linspace(1,0,n+1).tolist(),samples=50000,reference='imagenet_256_fid_stats.npz',evaluator='official JAX Inception, 2048 pooled features')
    if size=='B' and n==2:info['protocol']='Local fixed h=0.5 and official B/2 1-NFE guidance, shared across checkpoints'
    manifest=root/'manifest.json'
    if manifest.exists():assert json.loads(manifest.read_bytes())==info
    else:manifest.write_text(json.dumps(info,indent=2))
    t0=time.time()
    decode,v=decoder()
    features,p=inception_net()
    v,p,ema=[jax.device_put(z,jax.devices('gpu')[0]) for z in (v,p,ema)]
    feats=np.empty((50000,2048),np.float32)
    for i in range(625):
        save=root/f'feat-{i:04d}.npy'
        if save.exists():f=np.load(save,allow_pickle=False)
        else:
            z=sample(ema,jnp.int32(i))
            assert bool(jnp.isfinite(z).all())
            pixels=[]
            for m in range(0,80,8):
                x,ok=decode(v,z[m:m+8])
                assert bool(ok)
                pixels.append(np.asarray(x))
            imgs=np.concatenate(pixels)
            assert imgs.shape==(80,256,256,3) and imgs.std()>1
            if i==0:np.savez(root/'paired-first-batch.npz',images=imgs,classes=np.arange(80),seed=SEED,batch=80,index=i)
            f=np.asarray(features(p,resize(imgs)))
            assert f.shape==(80,2048) and np.isfinite(f).all()
            tmp=save.with_suffix('.part')
            with tmp.open('wb') as handle:np.save(handle,f,allow_pickle=False)
            tmp.replace(save)
        assert f.shape==(80,2048) and np.isfinite(f).all()
        feats[80*i:80*(i+1)]=f
        if i%10==0:print('scored',80*(i+1),time.time()-t0,flush=True)
    info.update(fid=fid(feats),seconds=time.time()-t0)
    tmp=dst.with_suffix('.part')
    tmp.write_text(json.dumps(info,indent=2,allow_nan=False))
    tmp.replace(dst)
    print(info)
if __name__=='__main__':main()
