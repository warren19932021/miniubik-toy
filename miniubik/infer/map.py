# Minimal MAP (Poisson NLL + quadratic smoothness) with a hand-rolled SGD.
# Works on JAX ≥ 0.4.25 and 0.7.x (uses jax.tree_util.tree_map).

from typing import Tuple
import jax
import jax.numpy as jnp

# Use the new API; older JAX also exposes this in tree_util
tree_map = jax.tree_util.tree_map

from ..models.optics import fftconv2d


def poisson_nll(d_e, mu):
    # Stabilize mu to avoid log(0)
    mu = jnp.clip(mu, 1e-9, None)
    return jnp.sum(mu - d_e * jnp.log(mu))


def smoothness_quadratic(f):
    # simple L2 on gradient (finite differences)
    dx = jnp.roll(f, -1, axis=1) - f
    dy = jnp.roll(f, -1, axis=0) - f
    return jnp.sum(dx * dx + dy * dy)


def forward_mu(f, psf_k, prf_k, QE, t, b):
    s = jnp.exp(f)
    y = fftconv2d(s, psf_k)
    if prf_k is not None:
        y = fftconv2d(y, prf_k)
    return QE * t * y + b


def loss_fn(f, d_e, psf_k, prf_k, QE, t, b, lam):
    mu = forward_mu(f, psf_k, prf_k, QE, t, b)
    return poisson_nll(d_e, mu) + lam * smoothness_quadratic(f)


def sgd_update(params, grads, lr):
    # params and grads are pytrees (here just an array), keep generic
    return tree_map(lambda p, g: p - lr * g, params, grads)


def run_map(
    d_elec: jnp.ndarray,
    psf_k: jnp.ndarray,
    prf_k: jnp.ndarray,
    QE: float,
    t: float,
    b: float,
    lam: float = 1e-2,
    steps: int = 400,
    lr: float = 0.1,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """
    Optimize f (log-intensity) by MAP with Poisson likelihood and L2 smoothness.
    Returns:
      f_opt  : MAP estimate of log-intensity
      losses : loss history (1D array)
    """
    # init f with log of (d_elec + small) decon heuristics: start from log(d+1)
    f = jnp.log(jnp.maximum(d_elec, 0.0) + 1.0)

    def step(carry, _):
        f = carry
        loss, grad = jax.value_and_grad(loss_fn)(
            f, d_elec, psf_k, prf_k, QE, t, b, lam
        )
        f_new = sgd_update(f, grad, lr)
        return f_new, loss

    f_out, losses = jax.lax.scan(step, f, None, length=steps)
    # losses returned as scalar per step; stack
    losses = jnp.stack(losses)
    return f_out, losses

