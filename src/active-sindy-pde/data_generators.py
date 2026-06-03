import numpy as np
import jax
import jax.numpy as jnp
import exponax as ex
import matplotlib.pyplot as plt


# ── Shared utilities ──────────────────────────────────────────────────────────

def spectral_deriv(u2d, k, order, Nx):
    """Spectral spatial derivative of given order via rfft."""
    return np.fft.irfft(np.fft.rfft(u2d, axis=1) * (1j * k) ** order, n=Nx, axis=1).real


def spectral_time_deriv(u2d, dt):
    """
    Spectral time derivative — exact for band-limited periodic signals.

    Replaces np.gradient (O(dt²) finite differences) with a spectral
    estimate that is consistent with the spectral spatial derivatives.
    The mismatch between a crude finite-difference u_t and exact spectral
    spatial derivatives causes the regression to recover wrong coefficient
    signs and magnitudes for the linear KS terms u_xx and u_xxxx.

    u2d : ndarray (Nt, Nx)
    dt  : float   time step

    Returns u_t : ndarray (Nt, Nx)
    """
    Nt = u2d.shape[0]
    # Temporal frequencies in rad/unit-time
    omega = 2 * np.pi * np.fft.rfftfreq(Nt, d=dt)  # (Nt//2+1,)
    uhat  = np.fft.rfft(u2d, axis=0)                # (Nt//2+1, Nx)
    u_t   = np.fft.irfft(1j * omega[:, None] * uhat, n=Nt, axis=0)
    return u_t


# ── KS generators ─────────────────────────────────────────────────────────────
def generate_ks_basic(cfg):
    stepper = ex.stepper.KuramotoSivashinskyConservative(
        num_spatial_dims=1,
        domain_extent=cfg["L"],
        num_points=cfg["N"],
        dt=cfg["dt"],
    )
    key = jax.random.PRNGKey(cfg["seed"])
    u0  = ex.ic.RandomTruncatedFourierSeries(1, cutoff=5)(cfg["N"], key=key)

    traj = ex.rollout(stepper, cfg["T_trans"] + cfg["T_steps"], include_init=True)(u0)
    traj = np.array(traj)[cfg["T_trans"]:, 0, :] 

    Nt, Nx = traj.shape
    x = np.linspace(0, cfg["L"], Nx, endpoint=False)
    t = np.arange(Nt) * cfg["dt"]

    k      = 2 * np.pi / cfg["L"] * np.fft.rfftfreq(Nx, d=1.0 / Nx)
    derivs = {o: spectral_deriv(traj, k, o, Nx) for o in range(1, cfg["deriv_order"] + 1)}
    u_t    = np.gradient(traj, cfg["dt"], axis=0)

    print(f"  Domain: x ∈ [0, {cfg['L']}],  t ∈ [0, {t[-1]:.1f}]")

    save_dict = dict(u=traj, u_t=u_t, x=x, t=t)
    for o, d in derivs.items():
        save_dict[f"d{o}"] = d
    np.savez(cfg["output"], **save_dict)

    plt.figure(figsize=(8, 4), dpi=120)
    plt.imshow(traj, extent=[0, cfg["L"], 0, t[-1]],
               origin="lower", aspect="auto", cmap="RdBu_r", vmin=-3, vmax=3)
    plt.title(f"KS basic  L={cfg['L']}")
    plt.xlabel("x")
    plt.ylabel("t")
    plt.colorbar(label="u(x,t)")
    plt.tight_layout()
    plt.show()

    return traj, x, t

def generate_ks_literature(cfg):
    """
    KS simulation matching conventions in Cvitanović et al. (2010),
    Pathak et al. (2018 RC paper), and Vlachas et al. (2020).

    Key choices:
      - Domain L = 22π  (the smallest chaotic domain)
      - Random multi-mode IC with O(1) amplitudes and uniform phase in [0,2π]
      - Transient T=200 discarded so IC memory is gone
      - Conservative (zero-mean) KS via KuramotoSivashinskyConservative
      - u_t computed spectrally (consistent with spectral spatial derivatives)
    """
    stepper = ex.stepper.KuramotoSivashinskyConservative(
        num_spatial_dims=1,
        domain_extent=cfg["L"],
        num_points=cfg["N"],
        dt=cfg["dt"],
    )

    rng   = np.random.default_rng(cfg["ic_seed"])
    x_arr = np.linspace(0, cfg["L"], cfg["N"], endpoint=False)

    u0_np = np.zeros(cfg["N"])
    for m in range(1, 9):
        amp   = rng.uniform(0.5, 1.5)
        phase = rng.uniform(0, 2 * np.pi)
        u0_np += amp * np.cos(2 * np.pi * m * x_arr / cfg["L"] + phase)

    u0_np -= u0_np.mean()          # zero-mean required by conservative variant
    u0 = jnp.array(u0_np[None, :])  # (1, N)

    T_trans_steps = int(cfg["T_transient"] / cfg["dt"])
    print(f"  Burning in for {T_trans_steps} steps ({cfg['T_transient']} time units)…")
    u_burned = ex.rollout(stepper, T_trans_steps, include_init=False)(u0)
    u_start  = u_burned[-1]

    print(f"  Production rollout: {cfg['T_steps']} steps…")
    traj = ex.rollout(stepper, cfg["T_steps"], include_init=True)(u_start)
    traj = np.array(traj)[:, 0, :]    # (Nt, Nx)

    Nt, Nx = traj.shape
    x = np.linspace(0, cfg["L"], Nx, endpoint=False)
    t = np.arange(Nt) * cfg["dt"]

    rng2       = np.random.default_rng(cfg["ic_seed"] + 99)
    traj_noisy = traj + cfg["noise_std"] * rng2.standard_normal(traj.shape)

    k = 2 * np.pi / cfg["L"] * np.fft.rfftfreq(Nx, d=1.0 / Nx)

    def save_dataset(u2d, path):
        derivs = {o: spectral_deriv(u2d, k, o, Nx)
                  for o in range(1, cfg["deriv_order"] + 1)}

        # Spectral time derivative — consistent precision with spatial derivs.
        # np.gradient used O(dt²) finite differences which biased u_t
        # and caused wrong coefficient signs in regression.
        u_t = spectral_time_deriv(u2d, cfg["dt"])

        d = dict(u=u2d, u_t=u_t, x=x, t=t)
        for o, v in derivs.items():
            d[f"d{o}"] = v
        np.savez(path, **d)

        # Sanity check: verify u_t ≈ -u·u_x - u_xx - u_xxxx on clean data
        if "noisy" not in path:
            lhs  = u_t
            rhs  = (-u2d * derivs[1]
                    - derivs[2]
                    - derivs[4])
            rel_err = np.abs(lhs - rhs).mean() / (np.abs(lhs).mean() + 1e-12)

    save_dataset(traj,       cfg["output_clean"])
    save_dataset(traj_noisy, cfg["output_noisy"])

    fig, axes = plt.subplots(1, 3, figsize=(18, 5), dpi=120)

    vmax = max(3.0, np.percentile(np.abs(traj), 99))
    im = axes[0].imshow(
        traj,
        extent=[0, cfg["L"], 0, t[-1]],
        origin="lower", aspect="auto",
        cmap="RdBu_r", vmin=-vmax, vmax=vmax,
    )
    plt.colorbar(im, ax=axes[0], label="u(x,t)")
    axes[0].set_xlabel("x"); axes[0].set_ylabel("t (post-transient)")
    axes[0].set_title(f"u(x,t)   L = {cfg['L']:.1f} = 22π")

    uhat_mean = np.mean(np.abs(np.fft.rfft(traj, axis=1)) ** 2, axis=0)
    freqs     = np.fft.rfftfreq(Nx, d=cfg["L"] / Nx)
    axes[1].semilogy(freqs[1:Nx // 4], uhat_mean[1:Nx // 4],
                     color="steelblue", lw=1.5)
    axes[1].set_xlabel("wavenumber k / (2π/L)")
    axes[1].set_ylabel("time-avg |û(k)|²")
    axes[1].set_title("Power spectrum\n(energy peak at linearly unstable modes)")
    axes[1].grid(True, alpha=0.3)

    local_rms = np.sqrt(np.mean(traj ** 2, axis=0))
    axes[2].plot(x, local_rms, color="coral", lw=1.5)
    axes[2].axhline(local_rms.mean(), ls="--", color="gray", lw=1,
                    label="spatial mean")
    axes[2].set_xlabel("x"); axes[2].set_ylabel("time-avg rms(u)")
    axes[2].set_title("Spatial homogeneity\n"
                      "(should be ~uniform for ergodic chaos)")
    axes[2].legend(); axes[2].grid(True, alpha=0.3)

    plt.suptitle(
        f"KS literature IC  |  L = 22π ≈ {cfg['L']:.1f}  |  "
        f"N = {Nx}  |  dt = {cfg['dt']}  |  T_prod = {t[-1]:.0f}",
        fontsize=10,
    )
    plt.tight_layout()
    plt.show()


# ── Burgers ───────────────────────────────────────────────────────────────────

def generate_burgers(cfg):
    stepper = ex.stepper.Burgers(
        num_spatial_dims=1,
        domain_extent=cfg["L"],
        num_points=cfg["N"],
        dt=cfg["dt"],
        diffusivity=cfg["nu"],
    )
    ic_type = cfg.get("ic_type", "random")
    if ic_type == "sine":
        x_ic = jax.numpy.linspace(0, cfg["L"], cfg["N"], endpoint=False)
        u0   = jax.numpy.sin(2 * jax.numpy.pi * x_ic / cfg["L"])[None, :]
    else:
        key = jax.random.PRNGKey(cfg["seed"])
        u0  = ex.ic.RandomTruncatedFourierSeries(1, cutoff=3)(cfg["N"], key=key)

    traj = ex.rollout(stepper, cfg["T_trans"] + cfg["T_steps"], include_init=True)(u0)
    traj = np.array(traj)[cfg["T_trans"]:, 0, :]

    noise_std = cfg.get("noise_std", 0.0)
    if noise_std > 0:
        rng  = np.random.default_rng(cfg["seed"] + 1)
        traj = traj + rng.normal(0.0, noise_std, traj.shape)

    Nt, Nx = traj.shape
    x = np.linspace(0, cfg["L"], Nx, endpoint=False)
    t = np.arange(Nt) * cfg["dt"]

    k      = 2 * np.pi / cfg["L"] * np.fft.rfftfreq(Nx, d=1.0 / Nx)
    derivs = {o: spectral_deriv(traj, k, o, Nx) for o in range(1, cfg["deriv_order"] + 1)}
    u_t    = np.gradient(traj, cfg["dt"], axis=0)

    residual = u_t - (-traj * derivs[1] + cfg["nu"] * derivs[2])
    rel_err  = np.abs(residual).mean() / (np.abs(u_t).mean() + 1e-12)
    print(f"  Sanity check  rel_err = {rel_err:.4f}  (expect < 0.05)")
    if rel_err > 0.10:
        print("  WARNING: high residual — reduce dt or increase nu.")

    print(f"  Domain: x ∈ [0, {cfg['L']}],  t ∈ [0, {t[-1]:.2f}]")
    print(f"  Grid  : {Nt} × {Nx} = {Nt * Nx:,} points")
    print(f"  u range: [{traj.min():.3f}, {traj.max():.3f}]")

    save_dict = dict(u=traj, u_t=u_t, x=x, t=t)
    for o, d in derivs.items():
        save_dict[f"d{o}"] = d
    np.savez(cfg["output"], **save_dict)

    plt.figure(figsize=(8, 4), dpi=120)
    plt.imshow(traj, extent=[0, cfg["L"], 0, t[-1]],
               origin="lower", aspect="auto", cmap="RdBu_r", vmin=-2, vmax=2)
    plt.title(f"Burgers  ν={cfg['nu']}  L={cfg['L']}")
    plt.xlabel("x")
    plt.ylabel("t")
    plt.colorbar(label="u(x,t)")
    plt.tight_layout()
    plt.show()

