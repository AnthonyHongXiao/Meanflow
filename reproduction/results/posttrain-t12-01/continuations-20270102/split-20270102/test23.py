from pathlib import Path
import jax, jax.numpy as jnp, numpy as np, optax
from flax.training import train_state
from functools import partial
from typing import Any
src=Path(__file__).resolve().parent.joinpath('XL1024/train23.py').read_text()
compile(src,'imf_run_02.py','exec')
exec(src[src.index('class State'):src.index('size=sys.argv')])
exec(src[src.index('@jax.pmap'):src.index('@partial(jax.pmap,donate_argnums=(1,))')])
exec(src[src.index('@partial(jax.pmap,axis_name'):src.index('epoch_size=')])
assert len(jax.devices())==2
def build():
 p={'net':{'u_final_layer':{'a':jnp.arange(16,dtype=jnp.float32)}}}
 return State.create(apply_fn=lambda x:x,params=p,ema_params=p,tx=optax.adamw(learning_rate=lambda _:3e-6,b2=.95,weight_decay=0))
shape=jax.eval_shape(build)
s=jax.device_put_replicated(build(),jax.local_devices())
acc=zero(s.params)
key=jax.random.fold_in(jax.random.key(42),1001864)
ks=np.array(keydata(key))
@partial(jax.pmap,donate_argnums=(0,))
def add(a,k):
 x=jax.random.uniform(jax.random.wrap_key_data(k),(16,))
 return jax.tree.map(lambda b:b+x/64,a)
for j in range(64):acc=add(acc,ks[j])
ref=sum(jax.random.uniform(jax.random.fold_in(key,i),(16,))/128 for i in range(128))
s,gn,diff,v,c=update(s,acc)
assert np.array_equal(v[0],v[1]) and (np.asarray(c)==1).all()
np.testing.assert_allclose(gn,np.linalg.norm(ref),rtol=1e-6)
host=snapshot(s,1)
a=build().apply_gradients(grads=jax.tree.map(lambda _:ref,build().params))
np.testing.assert_allclose(jax.tree.leaves(host.params)[0],jax.tree.leaves(a.params)[0],rtol=1e-6,atol=1e-10)
print('OK',gn,diff,host.step)

assert np.array_equal(ks.reshape(128,2),np.asarray([jax.random.key_data(jax.random.fold_in(key,i)) for i in range(128)]))
x=np.arange(1024)
np.testing.assert_array_equal(np.stack([x[j*16:(j+1)*16].reshape(2,8) for j in range(64)]).reshape(-1),x)
print('passed key, full batch ordering and optimizer tests')
