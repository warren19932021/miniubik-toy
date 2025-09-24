import jax.numpy as jnp

def gaussian_kernel(n: int, sigma: float):
    """
    Create an n×n isotropic Gaussian PSF kernel centered on the grid.
    Kernel is L1-normalized (sum == 1).
    """
    ax = jnp.arange(n) - (n - 1) / 2.0
    X, Y = jnp.meshgrid(ax, ax, indexing="xy")
    R2 = X**2 + Y**2
    k = jnp.exp(-0.5 * R2 / (sigma**2))
    return k / k.sum()

def box_kernel(n: int, width: int):
    """
    Pixel response function (PRF) as a centered square box of given width.
    width == 1 degenerates to a delta (no additional averaging).
    Kernel is L1-normalized (sum == 1).
    """
    if width <= 1:
        k = jnp.zeros((n, n))
        return k.at[n//2, n//2].set(1.0)
    half = width // 2
    k = jnp.zeros((n, n))
    k = k.at[n//2-half:n//2+half+1, n//2-half:n//2+half+1].set(1.0)
    return k / k.sum()

def fftconv2d(x, k):
    """
    Periodic 2D convolution via FFT (real-to-complex). Shapes must match.
    NOTE: this models PSF/PRF as circular convolution on the discrete grid.
    """
    X = jnp.fft.rfftn(x)
    K = jnp.fft.rfftn(k)
    return jnp.fft.irfftn(X * K, s=x.shape)

