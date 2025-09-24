import jax, jax.numpy as jnp
from ..models.optics import gaussian_kernel, fftconv2d

def toy_sky(key, n=128, diffuse_amp=1.0, num_points=200, point_amp=5.0):
    """
    Make a simple 'truth' sky in log-space:
      - a smooth diffuse background (smoothed noise)
      - plus random point sources.
    Returns log-intensity f (so s = exp(f)).
    """
    k1, k2 = jax.random.split(key)
    noise = jax.random.normal(k1, (n, n))
    # Smooth the noise to get a diffuse component
    blur = gaussian_kernel(n, sigma=n/12)
    smooth = fftconv2d(noise, blur)
    f_diffuse = jnp.tanh(smooth) * 0.5 * diffuse_amp

    pts = jnp.zeros((n, n))
    ys = jax.random.randint(k2, (num_points,), 0, n)
    xs = jax.random.randint(k2, (num_points,), 0, n)
    pts = pts.at[ys, xs].add(point_amp)

    # Combine in intensity domain, then go back to log
    f = jnp.log(jnp.exp(f_diffuse) + pts + 1e-6)
    return f

