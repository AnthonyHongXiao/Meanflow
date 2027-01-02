"""Two-GPU native iMF continuation. Apply paper/native_imf/native-imf-xt.patch to the pinned upstream first."""
import os,sys,time,json,math,shutil
from pathlib import Path
from functools import partial
from typing import Any
import jax,jax.numpy as jnp,numpy as np,optax
from flax.training import checkpoints,train_state
from imf import iMeanFlow
from batches import Batches
class State(train_state.TrainState):
    ema_params: Any
size=sys.argv[1]
assert size=='XL' and len(jax.devices())==2 and jax.local_device_count()==2 and jax.default_backend()=='gpu'
D=Path.cwd()
out=Path(__file__).resolve().parent/('I-'+size)
out.mkdir(exist_ok=True)
micro=int(os.environ.get('MICRO',32 if size=='B' else 8))
assert micro==8
devices=jax.local_devices()
print('data parallel', devices, os.environ['CUDA_VISIBLE_DEVICES'],flush=True)
cfg_beta={'B':1.0, 'XL':2.0}[size]  # iMF Table 4, guidance distribution, independent of Bellman weight.
model=iMeanFlow(model_str=f'imfDiT_{size}_2',data_proportion=.5,cfg_beta=cfg_beta,bellman_beta=.1,eval=False)
assert model.P_mean==-.4 and model.P_std==1.0 and model.class_dropout_prob==.1
print('native config',size,'cfg_beta',cfg_beta,'micro',micro,'accumulation/device',512//micro,'batch',1024,flush=True)
tx=optax.adamw(learning_rate=lambda _:3e-6,b2=.95,weight_decay=0)
def init():
    t=jnp.ones(1,dtype=jnp.int32)
    par=model.init({'params':jax.random.key(1)},jnp.ones((1,32,32,4)),t,t)['params']
    return State.create(apply_fn=partial(model.apply,method=model.forward),params=par,ema_params=par,tx=tx)
shape=jax.eval_shape(init)
cp=checkpoints.latest_checkpoint(str(out))
assert cp==str(out/('checkpoint_'+os.environ['RESTORE_STEP']))
print('Restoring',cp,micro,flush=True)
st=checkpoints.restore_checkpoint(cp,shape)
step=int(st.step)
assert 0<step==int(st.opt_state[0].count)==int(st.opt_state[2].count)
orig=int((out/'origin').read_text()) if (out/'origin').exists() else step
assert orig>100000 and (size!='B' or orig==800640)
if cp.endswith('full'):assert orig==step
(out/'origin').write_text(str(orig))
for a,b in zip(jax.tree.leaves(st),jax.tree.leaves(shape),strict=True):
    assert a.shape==b.shape and a.dtype==b.dtype,(a.shape,b.shape,a.dtype,b.dtype)
    if a.ndim:assert np.isfinite(np.asarray(a)).all()
assert set(st.params['net'])>=set(['u_heads_7','v_heads_7','u_final_layer','v_final_layer'])
assert orig==1000800 and step==int(os.environ['RESTORE_STEP']) and 1001891<=step<1025820
nparams=sum(v.size for v in jax.tree.leaves(st.params))
st=jax.device_put_replicated(st,devices)
assert all(a.shape==(2,)+b.shape and len(a.addressable_shards)==2 for a,b in zip(jax.tree.leaves(st),jax.tree.leaves(shape),strict=True))
print('verified',step,len(jax.tree.leaves(st.params)),nparams,flush=True)
@jax.pmap
def zero(p):
    return jax.tree.map(jnp.zeros_like,p)
@partial(jax.pmap,donate_argnums=(1,))
def accumulate(par,acc,raw,y,key):
    key,vae=jax.random.split(jax.random.wrap_key_data(key))
    mu,lv=jnp.split(raw,2,1)
    z=mu+jnp.exp(0.5*jnp.clip(lv,-30,20))*jax.random.normal(vae,mu.shape)
    x=(z.transpose(0,2,3,1)-jnp.array([.86488,-.27787343,.21616915,.3738409]))/jnp.array([4.85503674,5.31922414,3.93725398,3.9870003])
    def obj(p):
        return model.apply({'params':p},images=x,labels=y,rngs={'gen':key},method=model.forward)
    (_,res),g=jax.value_and_grad(obj,has_aux=True)(par)
    res['std']=x.std()
    return jax.tree.map(lambda a,b:a+b*(micro/512),acc,g),res
@partial(jax.pmap,axis_name='dp',donate_argnums=(0,1))
def update(s,g):
    # One collective per optimizer step, after 64 local microbatches of eight.
    g=jax.lax.pmean(g,'dp')
    gn=optax.global_norm(g)
    s1=s.apply_gradients(grads=g)
    ema=jax.tree.map(lambda e,p:.9999*e+.0001*p,s.ema_params,s1.params)
    before=jax.tree.leaves(s.params['net']['u_final_layer'])[-1]
    after=jax.tree.leaves(s1.params['net']['u_final_layer'])[-1]
    return s1.replace(ema_params=ema),gn,jnp.max(jnp.abs(before-after)),after.reshape(-1)[:16],s1.step
def snapshot(state,expected):
    # Preserve the single-device Flax checkpoint format, including Adam and EMA.
    def first(a):
        sh=a.addressable_shards[0].data
        assert sh.shape==(1,)+a.shape[1:]
        return np.asarray(np.asarray(sh)[0])
    host=jax.tree.map(first,state)
    for a,b in zip(jax.tree.leaves(host),jax.tree.leaves(shape),strict=True):
        assert a.shape==b.shape and a.dtype==b.dtype
        assert np.isfinite(a).all()
    assert int(host.step)==int(host.opt_state[0].count)==int(host.opt_state[2].count)==expected
    return host
@jax.jit
def keydata(key):
    return jax.random.key_data(jax.vmap(lambda j:jax.random.fold_in(key,j))(jnp.arange(128,dtype=jnp.uint32))).reshape(64,2,2)
epoch_size=1281167//1024
limit=int(os.environ['TARGET_EPOCH'])
assert limit in (10,20)
total=limit*epoch_size
epoch=-1
last_saved=time.monotonic()
for u in range(step-orig,total):
    start=time.time()
    if u//epoch_size!=epoch:
        if epoch>=0 and data.db is not None:data.db.close()
        epoch=u//epoch_size
        data=Batches('mse',1024,seed=42+epoch)
    raw,y=data(u%epoch_size)
    assert y.min()>=0 and y.max()<1000 and raw.shape==(1024,8,32,32)
    if u==step-orig:print('first real batch',u,raw.shape,flush=True)
    key=jax.random.fold_in(jax.random.key(42),orig+u)
    keys=np.asarray(keydata(key))
    acc=zero(st.params)
    hist=[]
    for j in range(64):
        # Map the original 128 microbatches to alternating devices with their original keys.
        sl=slice(j*16,(j+1)*16)
        acc,vals=accumulate(st.params,acc,raw[sl].reshape(2,8,8,32,32),y[sl].reshape(2,8),keys[j])
        if not j and u==step-orig:print('first microbatch',jax.device_get(vals),flush=True)
        hist.append(vals)
    r={k:float(np.mean(v)) for k,v in jax.device_get(jax.tree.map(lambda *a:list(a),*hist)).items()}
    assert all(math.isfinite(x) for x in r.values()) and r['loss_xt']>0 and .5<r['std']<1.6
    assert abs(r['loss']-r['loss_native']-.1*r['loss_xt'])<2e-5
    st,gn,diff,probe,counter=update(st,acc)
    gn,diff,probe,counter=jax.device_get((gn,diff,probe,counter))
    assert (counter==orig+u+1).all() and np.array_equal(probe[0],probe[1])
    for pair in (gn,diff):
        assert np.isfinite(pair).all() and np.allclose(pair[0],pair[1],rtol=1e-5,atol=1e-10),pair
    gn,diff=float(gn[0]),float(diff[0])
    assert math.isfinite(gn) and gn>0 and math.isfinite(diff) and diff>0
    r.update(step=orig+u+1,added=u+1,target=total,seconds=time.time()-start,time=time.time(),grad=gn,delta=diff,beta=.1,p=.5,lr=3e-6,batch=1024,micro=micro)
    r.update(cfg_beta=cfg_beta,gpus=[2,3],world_size=2,accumulation=64,per_device_batch=512,global_microbatches=128,replica_probe_equal=True,ema_decay=.9999)
    print(json.dumps(r),flush=True)
    with (out/'metrics.jsonl').open('a') as fp: print(json.dumps(r),file=fp)
    stop=(out/'pause.request').exists()
    milestone=(u+1)%epoch_size==0
    if stop or milestone or time.monotonic()-last_saved>=21600:
        assert shutil.disk_usage(D).free>140*2**30
        host=snapshot(st,orig+u+1)
        checkpoints.save_checkpoint(str(out),host,orig+u+1,keep=2)
        if milestone:
            ev=out/'ema'/str(orig+u+1)
            ev.mkdir(parents=True,exist_ok=True)
            checkpoints.save_checkpoint(str(ev),{'ema_params':host.ema_params},orig+u+1)
        del host
        last_saved=time.monotonic()
        print('saved',orig+u+1,flush=True)
    if stop or milestone:break
