import jax, jax.numpy as jnp
import numpy as np
import matplotlib.pyplot as plt

from ..models.optics import gaussian_kernel, box_kernel
from ..models.cmos import simulate_cmos, adu_to_electrons
from ..infer.map import run_map
from ..sims.sky import toy_sky

def main():
    key = jax.random.key(0)
    n = 128

    # 1) Ground truth (log-intensity)
    f_gt = toy_sky(key, n=n, diffuse_amp=1.0, num_points=200, point_amp=5.0)

    # 2) “Optics” model
    psf_sigma = 1.8
    prf_width = 1   # 1 → no pixel averaging
    QE, t, b = 0.9, 1.0, 0.5

    psf_k = gaussian_kernel(n, psf_sigma)
    prf_k = None if prf_width <= 1 else box_kernel(n, prf_width)

    # 3) Readout / ADC parameters (toy but realistic magnitudes)
    sigma_read_e   = 2.0    # electrons RMS
    gain_e_per_adu = 0.5    # e⁻/ADU
    bias_adu       = 512.0  # pedestal
    bit            = 16

    # 4) Simulate with read-noise + ADC
    obs, mu = simulate_cmos(
        key, f_gt, psf_k, prf_k, QE, t, b,
        use_adu=True,
        sigma_read_e=sigma_read_e,
        gain_e_per_adu=gain_e_per_adu,
        bias_adu=bias_adu,
        bit=bit,
    )
    y_int, y_raw = obs  # ADU (int), ADU (float)

    # 5) Back-convert ADU → electrons for Poisson-MAP (approximation)
    d_elec = adu_to_electrons(y_int, gain_e_per_adu, bias_adu)

    # 6) MAP reconstruction (same loss: Poisson NLL + smoothness)
    lam   = 1e-2
    steps = 400
    lr    = 0.1
    f_rec, losses = run_map(d_elec, psf_k, prf_k, QE, t, b, lam, steps, lr)

    # 7) Save visualizations
    s_gt   = np.asarray(jnp.exp(f_gt))
    s_rec  = np.asarray(jnp.exp(f_rec))
    mu_np  = np.asarray(mu)
    d_np   = np.asarray(d_elec)     # electrons (back-converted)
    y_int_ = np.asarray(y_int)      # ADU (int)
    y_raw_ = np.asarray(y_raw)      # ADU (float, unclipped, unrounded)

    fig, axes = plt.subplots(2, 3, figsize=(12, 7), constrained_layout=True)
    axes[0,0].imshow(s_gt,  origin="lower"); axes[0,0].set_title("GT intensity s")
    axes[0,1].imshow(mu_np, origin="lower"); axes[0,1].set_title("Expected μ (e⁻)")
    axes[0,2].imshow(d_np,  origin="lower"); axes[0,2].set_title("Obs (e⁻, from ADU)")

    axes[1,0].imshow(y_int_, origin="lower"); axes[1,0].set_title("ADC output (ADU, int)")
    im = axes[1,1].imshow(y_raw_, origin="lower"); axes[1,1].set_title("Pre-quant. ADU (float)")
    plt.colorbar(im, ax=axes[1,1], fraction=0.046)
    axes[1,2].imshow(s_rec, origin="lower"); axes[1,2].set_title("MAP Recon s")

    for ax in axes.ravel():
        ax.set_xticks([]); ax.set_yticks([])
    plt.savefig("toy_cmos_map_adu.png", dpi=150); plt.close(fig)

    # Quick single-image saves too
    plt.imsave("obs_electrons.png", d_np,   origin="lower", cmap="viridis")
    plt.imsave("adc_int.png",       y_int_, origin="lower", cmap="viridis")
    plt.imsave("recon.png",         s_rec,  origin="lower", cmap="viridis")

    print("Saved: toy_cmos_map_adu.png / obs_electrons.png / adc_int.png / recon.png")
    print(f"Final loss: {float(losses[-1]):.3f}")

if __name__ == "__main__":
    main()

