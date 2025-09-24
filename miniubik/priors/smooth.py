import jax.numpy as jnp

def grad_penalty(f):
    """
    L2 smoothness on first-order forward differences.
    Encourages piecewise-smooth reconstructions while remaining simple & fast.
    """
    dx = f[:, 1:] - f[:, :-1]
    dy = f[1:, :] - f[:-1, :]
    return jnp.sum(dx**2) + jnp.sum(dy**2)

