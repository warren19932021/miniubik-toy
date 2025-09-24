import jax
import jax.numpy as jnp
from .optics import fftconv2d

def forward_mu(f, psf_k, prf_k=None, QE=0.9, t=1.0, b=0.0):
    """
    Differentiable CMOS forward model (expected electrons per pixel).
    s = exp(f)  → PSF conv → (optional PRF conv) → QE * t + background b.
    """
    s = jnp.exp(f)
    y = fftconv2d(s, psf_k)
    if prf_k is not None:
        y = fftconv2d(y, prf_k)
    return QE * t * y + b  # electrons expectation (mu)

def sample_counts(key, mu):
    """Poisson sample electron counts given the mean field mu."""
    return jax.random.poisson(key, mu)

# -------------------- NEW: readout + ADC (electrons ↔ ADU) --------------------

def electrons_to_adu(
    n_e,
    key=None,
    sigma_read_e=2.0,        # Gaussian read-noise RMS in electrons
    gain_e_per_adu=0.5,      # conversion gain: electrons per ADU
    bias_adu=512.0,          # pedestal (ADU)
    bit=16                   # ADC bit depth
):
    """
    Add Gaussian read noise in electrons, convert to ADU with pedestal and gain,
    round to integer, and clip to ADC range.

    Args:
      n_e            : electron image (float) — can be Poisson draws already
      key            : PRNGKey for read-noise; if None -> deterministic (no noise)
      sigma_read_e   : RMS of additive Gaussian read-noise in electrons
      gain_e_per_adu : conversion gain (electrons per ADU)
      bias_adu       : pedestal offset in ADU
      bit            : ADC bit depth (clip to [0, 2^bit-1])

    Returns:
      y_int          : integer ADU image (int32)
      y_raw          : float ADU image before rounding/clipping
    """
    if key is None:
        eps = jnp.zeros_like(n_e)
    else:
        eps = jax.random.normal(key, n_e.shape) * sigma_read_e

    n_e_read = n_e + eps  # electrons after read-noise
    y_raw = bias_adu + n_e_read / gain_e_per_adu  # ADU (float)
    adc_max = (1 << bit) - 1
    y_int = jnp.clip(jnp.round(y_raw), 0, adc_max).astype(jnp.int32)
    return y_int, y_raw

def adu_to_electrons(y_int, gain_e_per_adu=0.5, bias_adu=512.0):
    """
    Invert the linear part of ADC (ignoring clipping + quantization):
      n_e_est ≈ gain * (ADU - bias)
    Clamp to non-negative electrons.
    """
    return jnp.maximum(0.0, (y_int.astype(jnp.float32) - bias_adu) * gain_e_per_adu)

def simulate_cmos(
    key,
    f,
    psf_k,
    prf_k=None,
    QE=0.9,
    t=1.0,
    b=0.0,
    use_adu=False,
    sigma_read_e=2.0,
    gain_e_per_adu=0.5,
    bias_adu=512.0,
    bit=16,
):
    """
    Convenience helper:
      - compute mu (expected electrons)
      - draw Poisson electrons
      - optionally run readout+ADC to produce ADU

    Returns:
      if use_adu = False: (d_e, mu)
      if use_adu = True : ((y_int, y_raw), mu)
    """
    key1, key2 = jax.random.split(key)
    mu = forward_mu(f, psf_k, prf_k, QE, t, b)
    d_e = sample_counts(key1, mu).astype(jnp.float32)

    if not use_adu:
        return d_e, mu

    y_int, y_raw = electrons_to_adu(
        d_e, key2, sigma_read_e, gain_e_per_adu, bias_adu, bit
    )
    return (y_int, y_raw), mu

