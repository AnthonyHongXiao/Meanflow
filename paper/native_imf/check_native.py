"""Run with the patched iMF checkout as cwd. No checkpoints, images or optimizer."""
from functools import partial
import importlib.util
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np
import jax
import jax.numpy as jnp

sys.path.insert(0, str(Path.cwd()))
import imf
from models import imfDiT

REV = 'bf60cd7cb653f6628e59d48034b333c5eba445e2'


def check_detach():
    key = jax.random.PRNGKey(8)
    t = jnp.array([1., .8, .01, .2]).reshape(4, 1, 1, 1)
    r = jnp.array([.4, .1, 0., .2]).reshape(t.shape)
    z = jnp.arange(4, dtype=jnp.float32).reshape(t.shape)
    def cost(a, b):
        def field(x, start, end):
            return b * x + (start - end), jnp.ones_like(x) * 100
        return imf.bellman_xt(field, z, t, r, a * jnp.ones_like(z), key)
    a, b = 0.7, 1.5
    s = r + (t-r) * jax.random.uniform(key, t.shape)
    midway = z - (t-s) * (b*z + (t-s))
    target = midway - (s-r) * (b*midway + (s-r))
    residual = (z - (t-r)*a - target)[:2]
    val, (da, db) = jax.value_and_grad(cost, argnums=(0, 1))(a, b)
    np.testing.assert_allclose(val, jnp.sum(residual**2)/4, rtol=3e-6)
    np.testing.assert_allclose(da, -2*jnp.sum(residual*(t-r)[:2])/4, rtol=3e-6)
    assert da != 0 and db == 0
    print("XT teacher stop-gradient, masks, time arguments and reduction verified")


def check_dual_head():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / 'upstream_imf.py'
        path.write_bytes(subprocess.check_output(['git','show',REV+':imf.py']))
        spec = importlib.util.spec_from_file_location('upstream_imf', path)
        original = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = original
        spec.loader.exec_module(original)

    imfDiT.smoke = partial(imfDiT.imfDiT, input_size=4, hidden_size=32, num_heads=2,
                           depth=2, aux_head_depth=1, patch_size=2, mlp_ratio=2.)
    x = jax.random.normal(jax.random.PRNGKey(56), (4, 4, 4, 4))
    y = jnp.array([1,2,0,3])
    kw = dict(model_str='smoke', num_classes=4, data_proportion=.5)
    ref = original.iMeanFlow(**kw)
    off = imf.iMeanFlow(**kw, bellman_beta=0.)
    on = imf.iMeanFlow(**kw, bellman_beta=.1)
    params = ref.init(jax.random.PRNGKey(0), x, jnp.ones(4), y)['params']
    # The native projection layers start at exactly zero. Make the synthetic
    # checkpoint nontrivial so that its two-hop predictions disagree.
    for j, head in enumerate(('u_final_layer', 'v_final_layer')):
        seed = jax.random.PRNGKey(381 + j)
        params['net'][head] = jax.tree_util.tree_map(
            lambda a: a + .08 * jax.random.normal(seed, a.shape), params['net'][head])
    def evaluate(model):
        def forward(p):
            return model.apply({'params':p}, x, y, method=model.forward,
                               rngs={'gen':jax.random.PRNGKey(44)})
        return jax.value_and_grad(forward, has_aux=True)(params)
    base = evaluate(ref)
    same = evaluate(off)
    assert jax.tree_util.tree_structure(base) == jax.tree_util.tree_structure(same)
    for a,b in zip(jax.tree_util.tree_leaves(base), jax.tree_util.tree_leaves(same)):
        np.testing.assert_array_equal(a,b)
    (loss, metrics), grad = evaluate(on)
    assert np.isfinite(loss) and metrics['loss_xt']>0
    np.testing.assert_array_equal(metrics['loss_native'], base[0][0])
    np.testing.assert_allclose(loss, base[0][0]+.1*metrics['loss_xt'], atol=1e-6)
    for field in ('loss_u','loss_v'):
        np.testing.assert_array_equal(metrics[field], base[0][1][field])
    for g in jax.tree_util.tree_leaves(grad):
        assert np.all(np.isfinite(g))
    for name, branch in grad['net'].items():
        if name.startswith('v_'):
            for a,b in zip(jax.tree_util.tree_leaves(branch),jax.tree_util.tree_leaves(base[1]['net'][name])):
                np.testing.assert_array_equal(a,b)
    ugrad = lambda g: jax.tree_util.tree_leaves(g['net']['u_final_layer'])
    assert any(not np.array_equal(a,b) for a,b in zip(ugrad(grad), ugrad(base[1])))
    print("Native tiny two-head iMF, exact zero-beta parity, active XT and gradients verified")


if __name__ == '__main__':
    check_detach()
    check_dual_head()
