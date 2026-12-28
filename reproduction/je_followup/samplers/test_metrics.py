"""CPU checks for the projected multivariate Gaussian tangent metrics."""
import torch
from torch.distributions import MultivariateNormal, kl_divergence

from geometry import measure, tangent


F64 = torch.float64


def _data():
    gen = torch.Generator().manual_seed(9327)

    def rand(*shape):
        return torch.randn(*shape, dtype=F64, generator=gen)

    y = rand(57, 4) @ torch.tensor(
        [[1.1, .3, -.6, .2], [.4, 1.9, .2, -.5],
         [.1, -.3, .7, .2], [-.5, .2, .3, 1.7]], dtype=F64) + rand(4)
    # The covariance and its derivatives generally do not commute.
    u = .2 * rand(57, 3, 4) + .4 * torch.einsum(
        "bk,mkl->bml", y, rand(3, 4, 4)) + rand(3, 4)
    return y, u


def _close(actual, expected):
    torch.testing.assert_close(actual, expected, atol=2e-11, rtol=2e-10)


def test_shapes_and_constant_translation_of_samples():
    y, u = _data()
    vals = tangent(y, u)
    shifted = tangent(y + torch.tensor([1., -3., .5, 6.], dtype=F64), u)
    for key in ("W2", "FR", "QC"):
        assert vals[key].shape == (u.size(1),)
        assert vals[key].dtype == F64
        assert torch.isfinite(vals[key]).all() and (vals[key] >= 0).all()
        _close(vals[key], shifted[key])
    _close(vals["QC"], u.square().mean(dim=(0, 2)))


def test_orthogonal_change_of_basis_and_scaling():
    y, u = _data()
    rotation = torch.linalg.qr(y[:4]).Q
    base = tangent(y, u)
    rotated = tangent(y @ rotation, u @ rotation)
    scale = 3.25
    scaled = tangent(y * scale, u * scale)
    field_scaled = tangent(y, -scale * u)
    for key in ("W2", "FR", "QC"):
        _close(rotated[key], base[key])
        _close(scaled[key], base[key] if key == "FR" else base[key] * scale**2)
        _close(field_scaled[key], base[key] * scale**2)


def test_constant_displacement_and_centered_dilation():
    y, _ = _data()
    q = torch.cov(y.T, correction=1)
    k = y.size(1)
    v = torch.tensor([.2, -.7, .9, 2.], dtype=F64)
    b = -.6
    u = torch.stack((v.expand_as(y), b * (y - y.mean(0)), torch.zeros_like(y)), dim=1)
    vals = tangent(y, u)
    _close(vals["W2"], torch.tensor(
        [v.dot(v) / k, b**2 * q.trace() / k, 0.], dtype=F64))
    _close(vals["FR"], torch.tensor(
        [v.dot(torch.linalg.solve(q, v)) / k, 2 * b**2, 0.], dtype=F64))
    _close(vals["QC"], u.square().mean(dim=(0, 2)))


def test_rotation_of_isotropic_and_anisotropic_clouds():
    # Infinitesimal rotation preserves an isotropic Gaussian. For a noncircular
    # cloud it changes only the off-diagonal covariance to first order.
    omega = torch.tensor([[0., -1.], [1., 0.]], dtype=F64)
    axes = torch.eye(2, dtype=F64)
    for a, b in ((1., 1.), (1., 9.)):
        y = torch.cat((axes, -axes)) * torch.tensor([1.5*a, 1.5*b], dtype=F64).sqrt()
        u = (y @ omega.T).unsqueeze(1)
        vals = tangent(y, u)
        _close(vals["W2"], torch.tensor([(a-b)**2 / (2*(a+b))], dtype=F64))
        _close(vals["FR"], torch.tensor([(a-b)**2 / (2*a*b)], dtype=F64))
        _close(vals["QC"], torch.tensor([3*(a+b)/8], dtype=F64))


def _fitted_gaussian(x):
    return MultivariateNormal(x.mean(0), covariance_matrix=torch.cov(x.T, correction=1))


def _finite_distances(y, u, step):
    # Exact Gaussian W2 via orthogonal Procrustes on Cholesky factors.
    # Symmetric KL gives the Fisher metric to second order. Neither computation
    # uses a covariance derivative or the eigensystem in the estimator.
    left = _fitted_gaussian(y - .5 * step * u)
    right = _fitted_gaussian(y + .5 * step * u)
    a, b = left.scale_tril, right.scale_tril
    p, _, vh = torch.linalg.svd(b.T @ a)
    w2 = (left.mean - right.mean).square().sum() + (a - b @ (p @ vh)).square().sum()
    sym_kl = kl_divergence(left, right) + kl_divergence(right, left)
    return torch.stack((w2, sym_kl)) / (y.size(1) * step**2)


def test_against_finite_gaussian_transport_and_symmetric_kl():
    y, u = _data()
    vals = tangent(y, u)
    for i in range(u.size(1)):
        # Richardson extrapolation cancels the leading central-difference bias.
        coarse = _finite_distances(y, u[:, i], .002)
        fine = _finite_distances(y, u[:, i], .001)
        limit = (4 * fine - coarse) / 3
        expected = torch.stack((vals["W2"][i], vals["FR"][i]))
        torch.testing.assert_close(limit, expected, rtol=2e-7, atol=2e-8)


def test_signed_projection_matches_direct_perturbation():
    # Differentiate the full remaining nonlinear path by central differences.
    # This catches sign, time-index, cross-batch and transposition mistakes.
    class Toy(torch.nn.Module):
        def forward(self, x, r, t, y):
            return (t[:, None] * x.roll(1, 1)).sin() + .2 * r[:, None] * x + .1 * y[:, None]

    net = Toy().eval()
    x, _ = _data()
    x = x[:6]
    labels = torch.arange(len(x)) % 3
    q = torch.linalg.qr(x[:4]).Q[:, :2]
    m = 5
    Y, U = measure(net, x, labels, q, m)

    def hop(state, t, r):
        return state - (t-r) * ((t * state.roll(1, 1)).sin() + .2*r*state + .1*labels[:, None])

    for i in reversed(range(m)):
        t, mid, r = (i+1)/m, (i+.5)/m, i/m
        finer = hop(hop(x, t, mid), mid, r)
        x = hop(x, t, r)
        shift = x - finer
        eps = 1.e-5
        plus, minus = x + eps*shift, x - eps*shift
        for j in reversed(range(i)):
            plus = hop(plus, (j+1)/m, j/m)
            minus = hop(minus, (j+1)/m, j/m)
        projected_fd = ((plus - minus) / (2*eps)) @ q
        torch.testing.assert_close(U[:, i], projected_fd, atol=2e-9, rtol=1e-7)
    _close(Y, x @ q)
