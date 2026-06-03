import time
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import qmc
from pysindy.feature_library import PolynomialLibrary
from pysindy.optimizers import STLSQ
from IPython.utils import io as ipio

# ── Constants ─────────────────────────────────────────────────────────────────

TRUE_NU_BURGERS = 0.05
TRUE_COEFS = {
    "Burgers": {"u u_x": -1.0, "u_xx": TRUE_NU_BURGERS},
    "KS":      {"u u_x": -1.0, "u_xx": -1.0, "u_xxxx": -1.0},
}

CMAP_DOPT = mpl.colors.LinearSegmentedColormap.from_list("cmap_dopt", ["#f0f3fc", "#031a8c"])
CMAP_ENS  = mpl.colors.LinearSegmentedColormap.from_list("cmap_ens",  ["#fef5ec", "#ea7806"])
CMAP_RAND = mpl.colors.LinearSegmentedColormap.from_list("cmap_rand", ["#f0f0f0", "#E5FA26"])

METHOD_STYLES = {
    "Active Learning (D-opt)": dict(color="#1134e1", ls="-",  lw=3, marker="o", ms=5),
    "Active Learning (Ens)":   dict(color="#f68b08", ls="-",  lw=3, marker="o", ms=5),
    "Random Baseline":         dict(color="#888888", ls="--", lw=3, marker="o", ms=5),
}
METHOD_MC = {
    "dopt": ("Active Learning (D-opt)", "#888888", "-"),
    "ens":  ("Active Learning (Ens)",   "#d62728", "-"),
    "rand": ("Random Baseline",         "#1f77b4", "--"),
}
MC_KEY_MAP = {
    "Active Learning (D-opt)": "dopt",
    "Active Learning (Ens)":   "ens",
    "Random Baseline":         "rand",
}
YLABELS = {
    "L0":   "L0 norm",
    "Pred": "Relative residual",
}


# ── Functions ─────────────────────────────────────────────────────────────────

def load_pde_data(cfg):
    data   = np.load(cfg["data_file"])
    u      = data["u"]       # (Nt, Nx)
    u_t    = data["u_t"]     # (Nt, Nx)
    x      = data["x"]
    t      = data["t"]
    derivs = {o: data[f"d{o}"] for o in range(1, cfg["deriv_order"] + 1)}
    print(f"[{cfg['name']}] Loaded: {u.shape[0]}×{u.shape[1]} "
          f"({u.size:,} points)")
    return u, u_t, derivs, x, t


def build_library(u_flat, derivs_flat, poly_degree, deriv_order, exclude=None):
    """
    Build the SINDy candidate library Theta via PySINDy's PolynomialLibrary.

    Base features: {u, u_x, ..., u_{x^deriv_order}}
    Polynomial expansion (poly_degree >= 2): all pairwise products.

    Term names follow PySINDy convention: space-separated products, ^ for powers
    (e.g. "u u_x", "u_x^2"). The library_exclude config must use this convention.
    """
    base_names  = ["u"] + [f"u_{'x'*o}" for o in range(1, deriv_order + 1)]
    base_matrix = np.column_stack(
        [u_flat] + [derivs_flat[o] for o in range(1, deriv_order + 1)]
    )

    lib = PolynomialLibrary(degree=poly_degree, include_bias=False)
    lib.fit(base_matrix)
    Theta = lib.transform(base_matrix)
    names = list(lib.get_feature_names_out(input_features=base_names))

    if exclude:
        keep  = [i for i, n in enumerate(names) if n not in exclude]
        Theta = Theta[:, keep]
        names = [names[i] for i in keep]

    return Theta, names


class ActiveLearner:
    """
    Holds the full precomputed library Theta and manages train/test splits.
    All derivative estimates are precomputed on the full grid — querying
    a single index is a direct array lookup.

    u_t is NOT normalised.  The ridge penalty is tuned per-system via
    cfg["ridge_alpha"] to match the physical scale of u_t for each PDE.
    """
    def __init__(self, u, u_t, derivs, x, t, cfg):
        Nt, Nx           = u.shape
        self.Nt, self.Nx = Nt, Nx
        self.M           = Nt * Nx

        self.u_t_flat = u_t.ravel()
        self.x_coords = np.tile(x, Nt)
        self.t_coords = np.repeat(t, Nx)
        derivs_flat = {o: derivs[o].ravel() for o in derivs}
        self.Theta, self.term_names = build_library(
            u.ravel(), derivs_flat,
            cfg["poly_degree"], cfg["deriv_order"],
            exclude=cfg.get("library_exclude", None)
        )
        self.n_terms = self.Theta.shape[1]
        print(f"  Library ({self.n_terms} terms): {self.term_names}")

        rng_split     = np.random.default_rng(cfg["seed"] + 7)
        n_test        = int(self.M * cfg["test_fraction"])
        self.test_idx = rng_split.choice(self.M, size=n_test, replace=False)

        self.train_mask             = np.ones(self.M, dtype=bool)
        self.train_mask[self.test_idx] = False
        self.train_idx              = np.where(self.train_mask)[0]

        self.col_scale = self.Theta[self.train_idx].std(axis=0) + 1e-12

    def scale(self, T):       return T / self.col_scale
    def unscale_coef(self, c): return c / self.col_scale
    def query(self, idx):     return self.Theta[idx], self.u_t_flat[idx]
    def coords(self, idx):    return self.x_coords[idx], self.t_coords[idx]

    def test_residual(self, coef_sc):
        Tt, yt = self.query(self.test_idx)
        return np.abs(self.scale(Tt) @ coef_sc - yt).mean()


def enforce_diversity(candidates, already_selected, learner, cfg):
    """
    Greedy spatiotemporal diversity filter.

    Rejects any candidate within min_sep_frac (fraction of domain diagonal)
    of any already-selected or already-accepted point in normalised (x,t).

    Using spatiotemporal separation (rather than library-space) ensures that
    informationally distinct points in the same dynamical region are not
    blocked, while preventing redundant over-sampling of a single region
    (e.g. the Burgers shock).
    """
    sep     = cfg["min_sep_frac"]
    xc, tc  = learner.x_coords, learner.t_coords
    x_range = max(xc.max() - xc.min(), 1e-9)
    t_range = max(tc.max() - tc.min(), 1e-9)

    def _norm(idx_arr):
        xs, ts = learner.coords(np.array(idx_arr))
        return np.column_stack([(xs - xc.min()) / x_range,
                                (ts - tc.min()) / t_range])

    pool      = _norm(already_selected) if already_selected else np.empty((0, 2))
    cand_norm = _norm(candidates)

    accepted = []
    for i, idx in enumerate(candidates):
        c = cand_norm[i:i+1]
        if pool.shape[0] > 0 and np.linalg.norm(pool - c, axis=1).min() < sep:
            continue
        accepted.append(idx)
        pool = np.vstack([pool, c])
    return accepted


def lhs_seed(learner, n_seed, rng, cfg):
    """Initial seed via LHS filtered by the same spatiotemporal diversity used in AL."""
    sampler = qmc.LatinHypercube(d=2, seed=int(rng.integers(0, 2**31)))
    samples = sampler.random(n=n_seed * 10)
    xi = np.clip((samples[:, 0] * learner.Nx).astype(int), 0, learner.Nx - 1)
    ti = np.clip((samples[:, 1] * learner.Nt).astype(int), 0, learner.Nt - 1)
    flat = ti * learner.Nx + xi

    flat = flat[learner.train_mask[flat]]
    _, up = np.unique(flat, return_index=True)
    flat  = flat[np.sort(up)]

    selected = enforce_diversity(flat.tolist(), [], learner, cfg)[:n_seed]

    if len(selected) < n_seed:
        remaining = list(set(learner.train_idx.tolist()) - set(selected))
        extra = rng.choice(remaining,
                           size=min(n_seed - len(selected), len(remaining)),
                           replace=False)
        selected = selected + extra.tolist()
    return selected


def fit_ensemble(Theta_sc, y, n_terms, cfg, rng):
    """
    Bootstrap ensemble using STLSQ with a very small threshold.

    threshold=0.005 is close to ridge (L2 only) but technically sparse —
    only coefficients smaller than the threshold are zeroed out.  At this
    level the behaviour is almost identical to ridge for well-identified
    terms while still counting as sparse regression.

    Ridge alpha scales with condition number when kappa >> 1e6.
    """
    n_pts  = Theta_sc.shape[0]
    alpha  = cfg["ensemble_alpha"] * max(np.linalg.cond(Theta_sc) / 1e6, 1.0)
    thresh = cfg.get("ensemble_thresh", 0.005)

    coefs = []
    for _ in range(cfg["n_ensemble"]):
        idx = rng.choice(n_pts, size=max(n_terms + 2, int(0.8 * n_pts)),
                         replace=True)
        opt = STLSQ(alpha=alpha, threshold=thresh, max_iter=10,
                    fit_intercept=False)
        opt.fit(Theta_sc[idx], y[idx].reshape(-1, 1))
        coefs.append(opt.coef_.ravel())

    return np.array(coefs)


def compute_leverage_scores(Theta_sel_sc, Theta_cands_sc, cfg):
    """
    D-optimal marginal information gain for each candidate point.

    For a candidate row θ_i, the score is:

        score_i = log(1 + h_i)

    where h_i = θ_i^T (Θ_sel^T Θ_sel + λI)^{-1} θ_i.

    By the matrix determinant lemma this equals the exact log-determinant
    gain from adding point i to the current selected set:

        log det(Θ^T Θ + θ_i θ_i^T + λI) − log det(Θ^T Θ + λI) = log(1 + h_i)

    Using log(1+h) instead of h:
      - Compresses the extreme outlier scores that occur early in the loop
        when n_pts is small and Θ^T Θ is nearly singular.
      - Preserves ranking (log is monotone) so the top candidate is unchanged.
      - Stabilises the blend with the ensemble score across all loop iterations.

    Implementation uses a Cholesky solve for efficiency; falls back to
    pseudo-inverse if the regularised matrix is still numerically singular.
    """
    A     = Theta_sel_sc.T @ Theta_sel_sc              # (p, p)
    lam   = max(cfg["leverage_lambda_frac"] * np.diag(A).mean(), 1e-10)
    A_reg = A + lam * np.eye(A.shape[0])

    try:
        L = np.linalg.cholesky(A_reg)                  # (p, p)
        Z = np.linalg.solve(L, Theta_cands_sc.T)       # (p, n_cands)
        h = np.sum(Z**2, axis=0)                        # (n_cands,)
    except np.linalg.LinAlgError:
        A_inv = np.linalg.pinv(A_reg)
        h = np.einsum("ij,jk,ik->i", Theta_cands_sc, A_inv, Theta_cands_sc)

    return np.log1p(h)                                  # log1p for stability at h≈0


def condition_number(Theta_sc):
    """Ratio of largest to smallest singular value of Theta_sc."""
    s = np.linalg.svd(Theta_sc, compute_uv=False)
    return s[0] / (s[-1] + 1e-15)


def _norm01(v):
    lo, hi = v.min(), v.max()
    return (v - lo) / (hi - lo + 1e-12)


def acquisition_score(coef_ens, Theta_sel_sc, Theta_cands_sc, y_cands, cfg):
    """
    Two acquisition strategies selected via cfg["acquisition_mode"]:

    "doptimal"
        D-optimal marginal information gain: log(1 + h_i)
        where h_i = θ_i^T (Θ^T Θ + λI)^{-1} θ_i.
        Geometrically optimal — maximises information about all coefficients
        simultaneously.  No ensemble signal used.

    "ensemble"
        Pure ensemble uncertainty: mean residual × CoV across bootstrap members.
        mean_res_i  = E_ens[ |u_t_i - coef @ θ_i| ]   expected model error
        cov_res_i   = std / mean of the above           relative spread
        Score = norm(mean_res) × norm(cov_res)
        Selects where the model is wrong AND the ensemble members disagree
        about how wrong — no geometric criterion used.
    """
    mode = cfg.get("acquisition_mode", "doptimal")

    if mode == "doptimal":
        return compute_leverage_scores(Theta_sel_sc, Theta_cands_sc, cfg)

    else:  # ensemble
        preds     = coef_ens @ Theta_cands_sc.T          # (n_ens, n_cands)
        residuals = np.abs(preds - y_cands[None, :])     # (n_ens, n_cands)
        mean_res  = residuals.mean(axis=0)
        cov_res   = residuals.std(axis=0) / (mean_res + 1e-12)
        return _norm01(_norm01(mean_res) * _norm01(cov_res))


def threshold_sweep(Theta_tr_sc, y_tr, Theta_te_sc, y_te, cfg):
    """
    STLSQ sweep with BIC model selection and near-zero-variance column pruning.
    BIC = n_train*log(test_MSE) + n_active*log(n_train) where n_train is the
    number of points used to fit the model. Using the training set size in the
    log(n) penalty is consistent with the standard BIC derivation.
    """
    n_train   = Theta_tr_sc.shape[0]
    col_var   = Theta_tr_sc.var(axis=0)
    keep_cols = col_var > cfg.get("min_col_var", 1e-4)
    n_pruned  = int((~keep_cols).sum())
    if n_pruned > 0:
        print(f"  [threshold_sweep] Pruned {n_pruned} near-zero-variance columns")

    Theta_tr_pr = Theta_tr_sc[:, keep_cols]
    Theta_te_pr = Theta_te_sc[:, keep_cols]

    records = []
    for thr in cfg["stlsq_thresh_sweep"]:
        opt = STLSQ(threshold=thr, alpha=cfg["stlsq_alpha"], max_iter=200,
                    fit_intercept=False)
        opt.fit(Theta_tr_pr, y_tr.reshape(-1, 1))
        coef_pr   = opt.coef_.ravel()
        coef_full = np.zeros(Theta_tr_sc.shape[1])
        coef_full[keep_cols] = coef_pr
        n_active  = int(np.sum(np.abs(coef_full) > 1e-8))
        resid_te  = Theta_te_pr @ coef_pr - y_te
        test_mse  = np.mean(resid_te ** 2)
        test_res  = np.abs(resid_te).mean()
        bic_score = n_train * np.log(test_mse + 1e-12) + n_active * np.log(n_train)
        records.append(dict(threshold=thr, n_active=n_active,
                            train_res=np.abs(Theta_tr_pr @ coef_pr - y_tr).mean(),
                            test_res=test_res, bic_score=bic_score,
                            coef=coef_full.copy()))
    return min(records, key=lambda r: r["bic_score"]), records


def active_learning_loop(cfg):
    """
    Pool-based active learning loop for PDE discovery.

    LHS seed → [fit ensemble → acquisition (mode from cfg)
                → spatiotemporal diversity → add point]
              → STLSQ threshold sweep with BIC
    """
    mode_label = cfg.get("acquisition_mode", "doptimal").upper()
    print(f"\n{'═'*60}")
    print(f"  {cfg['name']}  |  {mode_label} acquisition")
    print(f"  True eq: {cfg['true_eq']}")
    print(f"{'═'*60}")

    rng                   = np.random.default_rng(cfg["seed"])
    u, u_t, derivs, x, t = load_pde_data(cfg)
    learner               = ActiveLearner(u, u_t, derivs, x, t, cfg)
    n_terms               = learner.n_terms
    train_set             = set(learner.train_idx.tolist())

    n_seed       = min(n_terms + 2, 20)
    selected     = lhs_seed(learner, n_seed, rng, cfg)
    selected_set = set(selected)

    history = dict(n_points=[], train_residual=[], test_residual=[],
                   coef_stability=[], coef_history=[], coef_history_std=[],
                   coef_history_scaled=[], condition_number=[])

    print(f"\n{'Iter':>4}  {'N':>6}  {'Train':>11}  {'Test':>10}  "
          f"{'CoV(active)':>12}  {'κ(Θ)':>12}")
    print("─" * 62)

    while len(selected) < cfg["total_budget"]:
        Theta_s, y_s = learner.query(np.array(selected))
        Theta_s_sc   = learner.scale(Theta_s)

        coef_ens  = fit_ensemble(Theta_s_sc, y_s, n_terms, cfg, rng)
        coef_mean = coef_ens.mean(axis=0)
        coef_std  = coef_ens.std(axis=0)

        gs          = (np.abs(coef_mean[np.abs(coef_mean) > 1e-6]).mean()
                       if np.any(np.abs(coef_mean) > 1e-6) else 1.0)
        active_mask = np.abs(coef_mean) > gs * 0.05
        if active_mask.any():
            coef_cov = (coef_std[active_mask]
                        / np.maximum(np.abs(coef_mean[active_mask]),
                                     gs * 0.01)).mean()
        else:
            coef_cov = (coef_std
                        / np.maximum(np.abs(coef_mean), gs * 0.01)).mean()

        train_res = np.abs(coef_mean @ Theta_s_sc.T - y_s).mean()
        test_res  = learner.test_residual(coef_mean)
        kappa     = condition_number(Theta_s_sc)

        print(f"{len(history['n_points'])+1:>4}  {len(selected):>6}  "
              f"{train_res:>11.4e}  {test_res:>10.4e}  "
              f"{coef_cov:>12.4f}  {kappa:>12.2e}")

        history["n_points"].append(len(selected))
        history["train_residual"].append(train_res)
        history["test_residual"].append(test_res)
        history["coef_stability"].append(coef_cov)
        history["coef_history"].append(learner.unscale_coef(coef_mean).copy())
        history["coef_history_std"].append(learner.unscale_coef(coef_std).copy())
        history["coef_history_scaled"].append(coef_mean.copy())
        history["condition_number"].append(kappa)

        available = np.array(list(train_set - selected_set))
        cand_size = min(cfg["n_candidates"], len(available))
        if cand_size == 0:
            break
        cand_idx = rng.choice(available, size=cand_size, replace=False)

        Theta_c, y_c  = learner.query(cand_idx)
        scores        = acquisition_score(coef_ens, Theta_s_sc,
                                          learner.scale(Theta_c), y_c, cfg)
        sorted_cands  = cand_idx[np.argsort(-scores)]
        diverse_cands = enforce_diversity(sorted_cands.tolist(), selected,
                                          learner, cfg)
        if not diverse_cands:
            diverse_cands = [sorted_cands[0]]

        selected.append(diverse_cands[0])
        selected_set.add(diverse_cands[0])

    Theta_f, y_f       = learner.query(np.array(selected))
    Theta_test, y_test = learner.query(learner.test_idx)
    best_sweep, _      = threshold_sweep(learner.scale(Theta_f), y_f,
                                         learner.scale(Theta_test), y_test, cfg)
    final_coef = learner.unscale_coef(best_sweep["coef"])
    print(f"\nBest threshold: {best_sweep['threshold']}  "
          f"({best_sweep['n_active']} active terms, "
          f"test res={best_sweep['test_res']:.4e})")

    return history, final_coef, best_sweep, learner, u, t, x, selected


def random_baseline(learner, cfg, al_budgets, rng, initial_selected=None):
    """
    Random sampling baseline evaluated at the same budget checkpoints as AL.
    If initial_selected is provided, starts from those exact points (same seed
    as the AL run) so all three methods share an identical warm-start.
    Returns test residuals, final selected indices, and coefficient history
    (unscaled ensemble mean) at each checkpoint.
    """
    n_terms   = learner.n_terms
    train_set = set(learner.train_idx.tolist())

    if initial_selected is not None:
        selected = list(initial_selected)
    else:
        n_seed   = min(n_terms + 2, 20)
        selected = rng.choice(learner.train_idx, size=n_seed, replace=False).tolist()
    sel_set = set(selected)

    Tt, yt       = learner.query(learner.test_idx)
    Tt_sc        = learner.scale(Tt)
    budget_set   = set(al_budgets)
    results      = {}
    coef_results = {}

    def _record(n):
        Th, y       = learner.query(np.array(selected))
        coef_mean   = fit_ensemble(learner.scale(Th), y, n_terms, cfg, rng).mean(axis=0)
        results[n]      = np.abs(Tt_sc @ coef_mean - yt).mean()
        coef_results[n] = learner.unscale_coef(coef_mean).copy()

    if len(selected) in budget_set:
        _record(len(selected))

    while len(selected) < max(al_budgets):
        avail = np.array(list(train_set - sel_set))
        if len(avail) == 0:
            break
        pt = int(rng.choice(avail))
        selected.append(pt)
        sel_set.add(pt)
        if len(selected) in budget_set:
            _record(len(selected))

    rand_res       = [results.get(b, np.nan)                        for b in al_budgets]
    rand_coef_hist = [coef_results.get(b, np.full(n_terms, np.nan)) for b in al_budgets]
    return rand_res, selected, rand_coef_hist


def leverage_spread(learner, selected, cfg):
    """
    Coefficient of variation of D-optimal leverage scores over the full
    training pool, given the current selected set.

    Interpretation
    ──────────────
    High CV  → leverage is non-uniform → AL can meaningfully steer
               selection toward high-information regions
    Low CV   → leverage is nearly uniform → system is in the ergodic
               regime where AL ≈ random sampling

    This is a post-hoc diagnostic; it does not affect the AL loop itself.
    """
    Theta_sel, _ = learner.query(np.array(selected))
    Theta_all, _ = learner.query(learner.train_idx)
    h = compute_leverage_scores(
        learner.scale(Theta_sel),
        learner.scale(Theta_all), cfg
    )
    return h.std() / (h.mean() + 1e-12), h


def plot_comparison(results):
    """Residual + condition number figure for a single acquisition strategy."""
    systems = list(results.keys())

    al_color   = "#1134e1"
    rand_color = "#fddf1b"
    kap_color  = "gray"

    fig2, ax_res = plt.subplots(figsize=(10, 5), constrained_layout=True)
    ax_kap = ax_res.twinx()

    for sname in systems:
        r      = results[sname]
        bdg    = r["history"]["n_points"]
        filled = sname != "Burgers"

        for ax, y, color, ls in [
            (ax_res, r["history"]["test_residual"],    al_color,   "-"),
            (ax_res, r["rand_res"],                    rand_color, "-"),
            (ax_kap, r["history"]["condition_number"], kap_color,  "--"),
        ]:
            ax.semilogy(bdg, y, color=color, lw=2, ms=6,
                        marker="o", ls=ls, zorder=3,
                        mfc=color if filled else "white",
                        mec=color, mew=1.5,
                        label=f"{sname} - {'AL' if (ax is ax_res and color==al_color) else ('Random' if ax is ax_res else 'κ')}")

    ax_res.set_xlim(10, 150)
    ax_res.set_xlabel(r"$N$ (points sampled)", color="black")
    ax_res.set_ylabel("Mean test residual", color="black")
    ax_kap.set_ylabel(r"$\kappa(\Theta)$", color="black")

    ax_res.tick_params(axis="both", which="major",
        bottom=True, top=False, left=True, right=False,
        labelbottom=True, labelleft=True,
        direction="out", length=6, width=2, colors="black")
    ax_kap.tick_params(axis="y", which="major",
        right=True, left=False,
        labelright=True, labelleft=False,
        direction="out", length=6, width=2, colors="black")

    for spine in ax_res.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(2)
        spine.set_color("black")
    ax_kap.spines["right"].set_visible(True)
    ax_kap.spines["right"].set_linewidth(2)
    ax_kap.spines["right"].set_color("black")

    lines1, labels1 = ax_res.get_legend_handles_labels()
    lines2, labels2 = ax_kap.get_legend_handles_labels()
    paired = sorted(zip(lines1 + lines2, labels1 + labels2),
                    key=lambda x: (0 if "Burgers" in x[1] else 1))
    sorted_handles, sorted_labels = zip(*paired)
    ax_res.legend(sorted_handles, sorted_labels, fontsize=16,
              loc="upper left", bbox_to_anchor=(1.3, 1), borderaxespad=0)
    ax_res.grid(True, axis="y", ls=":", lw=0.5, alpha=0.5)
    ax_kap.grid(True, axis="y", ls=":", lw=0.5, alpha=0.5)

    fig2.savefig("fig2_residual_condition.png", dpi=150, bbox_inches="tight")
    print("Figure 2 saved -> fig2_residual_condition.png")
    plt.close("all")


def plot_strategy_comparison(pde_name, res_dopt, res_ens):
    al_color   = "#1134e1"
    ens_color  = "#f68b08"
    rand_color = "#fddf1b"

    _fig_blue   = mpl.colors.LinearSegmentedColormap.from_list(
        "fig_blue",   ["#7a9ff5", "#1134e1", "#0721a1"])
    _fig_orange = mpl.colors.LinearSegmentedColormap.from_list(
        "fig_orange", ["#f1e9df", "#ebab5e", "#ea7806"])

    lrn      = res_dopt["learner"]
    true_idx = [i for i, c in enumerate(res_dopt["final_coef"]) if abs(c) > 0.05]
    if not true_idx:
        true_idx = list(range(min(4, lrn.n_terms)))
    palette_d = _fig_blue(np.linspace(0, 1, len(true_idx)))
    palette_e = _fig_orange(np.linspace(0, 1, len(true_idx)))

    bdg_d = res_dopt["history"]["n_points"]
    bdg_e = res_ens["history"]["n_points"]

    fig_a, ax_res = plt.subplots(figsize=(10, 5), constrained_layout=True)
    ax_res.semilogy(bdg_d, res_dopt["history"]["test_residual"],
                    color=al_color,   lw=5, marker="o", ms=5, ls="-",
                    label="D-optimal AL")
    ax_res.semilogy(bdg_e, res_ens["history"]["test_residual"],
                    color=ens_color,  lw=5, marker="o", ms=5, ls="-",
                    label="Ensemble AL")
    ax_res.semilogy(bdg_d, res_dopt["rand_res"],
                    color=rand_color, lw=5, marker="o", ms=4, ls="--",
                    label="Random baseline")
    ax_res.set_xlabel(r"$N$ (points sampled)")
    ax_res.set_ylabel("Mean test residual")
    ax_res.legend()
    ax_res.grid(True, axis="y", ls=":", lw=0.5, alpha=0.5)
    ax_res.tick_params(axis="both", which="major", bottom=True, top=False,
        left=True, right=False, direction="out", length=6, width=2, colors="black")
    for spine in ax_res.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(2)
        spine.set_color("black")

    fname_a = f"fig_A_strategy_{pde_name.lower()}.png"
    fig_a.savefig(fname_a, dpi=150, bbox_inches="tight")
    print(f"Saved -> {fname_a}")

    coef_hist_d = np.array(res_dopt["history"]["coef_history"])
    coef_hist_e = np.array(res_ens["history"]["coef_history"])
    coef_std_d  = np.array(res_dopt["history"]["coef_history_std"])
    coef_std_e  = np.array(res_ens["history"]["coef_history_std"])

    fig_c, ax_c = plt.subplots(figsize=(8, 5))
    for k, tidx in enumerate(true_idx):
        tname = lrn.term_names[tidx]

        mu_d, sig_d = coef_hist_d[:, tidx], coef_std_d[:, tidx]
        mu_e, sig_e = coef_hist_e[:, tidx], coef_std_e[:, tidx]

        ax_c.fill_between(bdg_d, mu_d - sig_d, mu_d + sig_d,
                          color=palette_d[k], alpha=0.18, linewidth=0)
        ax_c.plot(bdg_d, mu_d, color=palette_d[k], lw=5, ls="-",
                  label=f"{tname} [D-opt]")

        ax_c.fill_between(bdg_e, mu_e - sig_e, mu_e + sig_e,
                          color=palette_e[k], alpha=0.18, linewidth=0)
        ax_c.plot(bdg_e, mu_e, color=palette_e[k], lw=5, ls="-",
                  label=f"{tname} [Ens]")

        ax_c.axhline(res_dopt["final_coef"][tidx],
                     color=palette_d[k], lw=0.8, ls="--", alpha=0.6)

    ax_c.set_xlim(10, 150)
    ax_c.set_xlabel(r"$N$ (points sampled)")
    ax_c.set_ylabel("Coefficient value")
    ax_c.grid(True, axis="y", ls=":", lw=0.5, alpha=0.5)
    ax_c.tick_params(axis="both", which="major", bottom=True, top=False,
        left=True, right=False, direction="out", length=6, width=2, colors="black")
    for spine in ax_c.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(2)
        spine.set_color("black")

    fig_c.subplots_adjust(right=0.72)
    handles, labels = ax_c.get_legend_handles_labels()
    paired = sorted(zip(handles, labels), key=lambda x: (0 if "[D-opt]" in x[1] else 1))
    sh, sl = zip(*paired)
    ax_c.legend(sh, sl, loc="center left", bbox_to_anchor=(1.04, 0.5))

    fname_c = f"fig_C_convergence_{pde_name.lower()}.png"
    fig_c.savefig(fname_c, dpi=150, bbox_inches="tight")
    print(f"Saved -> {fname_c}")
    plt.show()


def run_cfg(cfg):
    """Run one AL configuration and collect all results."""
    history, final_coef, best_sweep, learner, u, t, x, selected = \
        active_learning_loop(cfg)

    # Pass the identical LHS warm-start to random baseline so all three
    # methods begin from the same initial points.
    n_seed = min(learner.n_terms + 2, 20)
    print(f"  Initial seed size: {n_seed} points (shared across all methods)")

    rng_rand = np.random.default_rng(cfg["seed"] + 99)
    rand_res, rand_selected, rand_coef_hist = random_baseline(
        learner, cfg, history["n_points"], rng_rand,
        initial_selected=selected[:n_seed]
    )
    h_cv, h_vals = leverage_spread(learner, selected, cfg)
    print(f"  Leverage CV = {h_cv:.4f}  (high → non-uniform → AL can win)")

    mode = cfg.get("acquisition_mode", "doptimal").upper()
    print(f"\n{'═'*55}")
    print(f"  {cfg['name']} [{mode}] — DISCOVERED EQUATION")
    active_terms = sorted(
        [(c, n) for c, n in zip(final_coef, learner.term_names) if abs(c) > 1e-4],
        key=lambda x: abs(x[0]), reverse=True
    )
    for coef, name in active_terms:
        print(f"    {coef:+.5f}  ×  {name}")
    print(f"  TRUE: {cfg['true_eq']}")
    print(f"{'═'*55}")

    return dict(history=history, final_coef=final_coef, best_sweep=best_sweep,
                learner=learner, u=u, t=t, x=x, selected=selected,
                cfg=cfg, rand_res=rand_res, rand_selected=rand_selected,
                rand_coef_hist=rand_coef_hist, n_seed=n_seed,
                h_cv=h_cv, h_vals=h_vals)


def main(cfg_dopt_map, cfg_ens_map):
    """
    Run AL for each PDE in cfg_dopt_map / cfg_ens_map.

    cfg_dopt_map : dict  pde_name → D-optimal config dict
    cfg_ens_map  : dict  pde_name → ensemble config dict
    Returns (dopt_results, ens_results).
    """
    dopt_results = {}
    ens_results  = {}

    for pde_name, cfg_d in cfg_dopt_map.items():
        cfg_e = cfg_ens_map[pde_name]

        print("\n" + "▓"*60)
        print(f"  {pde_name.upper()}  — D-OPTIMAL")
        print("▓"*60)
        dopt_results[pde_name] = run_cfg(cfg_d)

        print("\n" + "▓"*60)
        print(f"  {pde_name.upper()}  — ENSEMBLE UNCERTAINTY")
        print("▓"*60)
        ens_results[pde_name] = run_cfg(cfg_e)

    return dopt_results, ens_results


def _make_true_vec(term_names, true_dict):
    v = np.zeros(len(term_names))
    for i, n in enumerate(term_names):
        v[i] = true_dict.get(n, 0.0)
    return v


def _l0(est, true, tol=1e-2):
    return int(np.sum((np.abs(est) > tol) != (np.abs(true) > tol)))


def _l2(est, true):
    return float(np.linalg.norm(est - true))


def _get_deriv_var(name, u, d):
    _MAP = {"u": u, "u_x": d[1], "u_xx": d[2], "u_xxx": d[3], "u_xxxx": d[4]}
    return _MAP.get(name, np.zeros_like(u))


def _eval_sindy_term(name, u, d):
    """Evaluate a PySINDy term name given u and spectral derivative dict d."""
    if name == "1":
        return np.ones_like(u)
    result = np.ones_like(u)
    for f in name.split():
        if "^" in f:
            base, exp = f.rsplit("^", 1)
            result *= _get_deriv_var(base, u, d) ** int(exp)
        else:
            result *= _get_deriv_var(f, u, d)
    return result


_LINEAR_DERIV_TERMS = {"u_x": 1, "u_xx": 2, "u_xxx": 3, "u_xxxx": 4}

def _rollout_error(coef_vec, term_names, u_data, x, t, n_steps=None, t_start=None):
    """Strang-splitting rollout: linear terms treated exactly in Fourier space
    (unconditionally stable regardless of dt), nonlinear terms with CFL
    sub-stepping only (~10 sub-steps for KS vs hundreds for pure explicit RK4).
    Returns ||u_pred - u_true||_F / ||u_true||_F over n_steps saving intervals."""
    Nx      = len(x)
    dt_save = float(t[1] - t[0])
    L_dom   = float(x[-1] - x[0]) + float(x[1] - x[0])
    dx      = L_dom / Nx
    kwave   = 2 * np.pi / L_dom * np.fft.rfftfreq(Nx, d=1.0 / Nx)
    ns      = (len(t) - 1) if n_steps is None else min(n_steps, len(t) - 1)

    # Split coefficients into linear (handled in Fourier) and nonlinear
    L_k = np.zeros(len(kwave), dtype=complex)
    nl_coefs, nl_names = [], []
    for ci, nm in zip(coef_vec, term_names):
        if abs(ci) < 1e-12:
            continue
        if nm in _LINEAR_DERIV_TERMS:
            L_k += ci * (1j * kwave) ** _LINEAR_DERIV_TERMS[nm]
        else:
            nl_coefs.append(ci); nl_names.append(nm)

    # CFL sub-stepping for nonlinear part only
    u_max = float(np.abs(u_data).max()) + 1e-6
    n_sub = max(1, int(np.ceil(u_max * dt_save / (0.8 * dx))))
    dt_nl = dt_save / n_sub

    # Precompute linear propagators for half and full nonlinear sub-step
    E_half = np.exp(L_k * dt_nl / 2)
    E_full = E_half * E_half  # = exp(L_k * dt_nl)

    def nl_rhs(u):
        if not nl_coefs:
            return np.zeros(Nx)
        uh = np.fft.rfft(u)
        d  = {o: np.fft.irfft((1j * kwave) ** o * uh, n=Nx).real for o in range(1, 5)}
        r  = np.zeros(Nx)
        for ci, nm in zip(nl_coefs, nl_names):
            r += ci * _eval_sindy_term(nm, u, d)
        return r

    def strang_step(u):
        """One sub-step: half linear → full nonlinear RK4 → half linear."""
        uh = np.fft.rfft(u)
        # half-step linear (exact in Fourier)
        u1 = np.fft.irfft(E_half * uh, n=Nx).real
        # full nonlinear RK4
        k1 = nl_rhs(u1)
        k2 = nl_rhs(u1 + 0.5 * dt_nl * k1)
        k3 = nl_rhs(u1 + 0.5 * dt_nl * k2)
        k4 = nl_rhs(u1 + dt_nl * k3)
        u2 = u1 + (dt_nl / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
        # half-step linear (exact in Fourier)
        return np.fft.irfft(E_half * np.fft.rfft(u2), n=Nx).real

    # t_start=None → midpoint of u_data (fallback when no test file)
    # t_start=0    → start from beginning (use with separate test data)
    if t_start is None:
        t_start = len(u_data) // 2
    ns      = min(ns, len(u_data) - t_start - 1)

    u = u_data[t_start].copy()
    traj = [u.copy()]
    for _ in range(ns):
        for _ in range(n_sub):
            u = strang_step(u)
        if not np.isfinite(u).all():
            traj.append(np.full_like(u, np.nan))
            break
        traj.append(u.copy())

    if len(traj) < ns + 1:
        return np.inf   # diverged
    up = np.array(traj)                        # (ns+1, Nx)
    ut = u_data[t_start : t_start + ns + 1]   # true trajectory from same start
    return float(np.linalg.norm(up - ut) / (np.linalg.norm(ut) + 1e-12))


def _first_correct(budgets, l0_curve):
    for n, v in zip(budgets, l0_curve):
        if v == 0:
            return n
    return None


def _pysindy_to_latex(name):
    def _factor(s):
        if "^" in s:
            base, exp = s.split("^", 1)
            return _factor(base) + f"^{{{exp}}}"
        if "_" in s:
            base, sub = s.split("_", 1)
            return f"{base}_{{{sub}}}"
        return s
    return r" \cdot ".join(_factor(f) for f in name.split(" "))


def _style(ax, x0, x1=30):
    ax.set_xlabel(r"$N$ (points sampled)")
    ax.set_xlim(x0, x1)
    ax.grid(True, axis="y", ls=":", lw=0.5, alpha=0.5)
    ax.tick_params(axis="both", which="major", bottom=True, top=False,
        left=True, right=False, direction="out", length=6, width=2, colors="black")
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(2)
        sp.set_color("black")


def _mark_first_correct(ax, budgets, data_l0, color, med_curve):
    """Mark median N at which >=50% of trials first reach L0 = 0."""
    first_ns = np.array([
        next((int(n) for n, v in zip(budgets, row) if v == 0), np.inf)
        for row in data_l0
    ])
    if np.mean(np.isfinite(first_ns)) >= 0.5:
        n_med = int(np.median(first_ns[np.isfinite(first_ns)]))
        idx   = int(np.searchsorted(budgets, n_med))
        ax.axvline(n_med, color=color, lw=1.5, ls=":", alpha=0.8)
        ax.scatter([n_med], [med_curve[idx]], color=color,
                   s=140, marker="*", zorder=6,
                   edgecolors="black", linewidths=0.5)


def _white_cmap(color, name='wc'):
    return LinearSegmentedColormap.from_list(name, ['white', color])


def run_trial_metrics(cfg_dopt, cfg_ens, true_coef_dict, seed_offset):
    """One independent trial → l0, l2, pred, coef_err, selected per method."""
    cfg_d = {**cfg_dopt, "seed": cfg_dopt["seed"] + seed_offset}
    cfg_e = {**cfg_ens,  "seed": cfg_ens["seed"]  + seed_offset}

    with ipio.capture_output():
        hist_d, _, _, learner, _u, _t, _x, sel_d = active_learning_loop(cfg_d)
        hist_e, _, _, _,       _, _, _, sel_e = active_learning_loop(cfg_e)

    n_seed   = min(learner.n_terms + 2, 20)
    rng_rand = np.random.default_rng(cfg_d["seed"] + 99)
    rand_res, rand_selected, rand_coef_hist = random_baseline(
        learner, cfg_d, hist_d["n_points"], rng_rand,
        initial_selected=sel_d[:n_seed]
    )

    true_term_indices = [(i, n, true_coef_dict[n])
                         for i, n in enumerate(learner.term_names)
                         if n in true_coef_dict]
    true_vec = _make_true_vec(learner.term_names, true_coef_dict)
    budgets  = hist_d["n_points"]
    n_iter   = len(budgets)

    out = {"budgets": budgets, "true_terms": true_term_indices}
    for key, coef_arr, pred_err, sel_pts in [
        ("dopt", np.array(hist_d["coef_history"]), hist_d["test_residual"], list(sel_d)),
        ("ens",  np.array(hist_e["coef_history"]), hist_e["test_residual"], list(sel_e)),
        ("rand", np.array(rand_coef_hist),          rand_res,               list(rand_selected)),
    ]:
        coef_err_arr = np.array([
            [abs(float(coef_arr[i, tidx]) - c_true) for i in range(n_iter)]
            for tidx, _, c_true in true_term_indices
        ])
        out[key] = dict(
            l0           = [_l0(coef_arr[i], true_vec) for i in range(n_iter)],
            l2           = [_l2(coef_arr[i], true_vec) for i in range(n_iter)],
            pred         = list(pred_err),
            rollout      = [_rollout_error(coef_arr[i], learner.term_names,
                                           _u, _x, _t) for i in range(n_iter)],
            coef_err     = coef_err_arr,
            coef_history = coef_arr.tolist(),
            selected     = sel_pts,
        )
    return out


def _trial_from_results(rd, re, true_coef_dict):
    """Convert already-computed main() results into the trial dict format."""
    lrn   = rd["learner"]
    true_term_indices = [(i, n, true_coef_dict[n])
                         for i, n in enumerate(lrn.term_names)
                         if n in true_coef_dict]
    true_vec = _make_true_vec(lrn.term_names, true_coef_dict)
    budgets  = rd["history"]["n_points"]
    n_iter   = len(budgets)

    out = {"budgets": budgets, "true_terms": true_term_indices}
    for key, coef_arr, pred_err, sel_pts in [
        ("dopt", np.array(rd["history"]["coef_history"]), rd["history"]["test_residual"], list(rd["selected"])),
        ("ens",  np.array(re["history"]["coef_history"]), re["history"]["test_residual"], list(re["selected"])),
        ("rand", np.array(rd["rand_coef_hist"]),          rd["rand_res"],                list(rd["rand_selected"])),
    ]:
        coef_err_arr = np.array([
            [abs(float(coef_arr[i, tidx]) - c_true) for i in range(n_iter)]
            for tidx, _, c_true in true_term_indices
        ])
        out[key] = dict(
            l0       = [_l0(coef_arr[i], true_vec) for i in range(n_iter)],
            l2       = [_l2(coef_arr[i], true_vec) for i in range(n_iter)],
            pred         = list(pred_err),
            rollout      = [_rollout_error(coef_arr[i], lrn.term_names,
                                           rd['u'], rd['x'], rd['t']) for i in range(n_iter)],
            coef_err     = coef_err_arr,
            coef_history = coef_arr.tolist(),
            selected     = sel_pts,
        )
    return out


def _run_mc_trials(dopt_results, ens_results, cfg_dopt_map, cfg_ens_map, n_trials=100):
    """Run n_trials MC trials and return a fresh mc_results dict."""
    _mc = {}
    for pde_name in dopt_results:
        cfg_d_base = cfg_dopt_map[pde_name]
        cfg_e_base = cfg_ens_map[pde_name]
        true_dict  = TRUE_COEFS[pde_name]

        print(f"[{pde_name}] Running {n_trials} trials …", flush=True)
        t0     = time.time()
        trials = [_trial_from_results(dopt_results[pde_name], ens_results[pde_name], true_dict)]
        for i in range(1, n_trials):
            print(f"  trial {i+1:>3}/{n_trials}  ({time.time()-t0:.0f}s elapsed)",
                  end="\r", flush=True)
            trials.append(run_trial_metrics(cfg_d_base, cfg_e_base, true_dict, i))
        print(f"\n  done in {time.time()-t0:.1f}s")

        budgets = trials[0]["budgets"]
        mc = {"budgets": budgets, "true_terms": trials[0]["true_terms"]}
        for key in ("dopt", "ens", "rand"):
            mc[key] = {m: np.array([t[key][m] for t in trials]) for m in ("l0", "l2", "pred", "rollout")}
            mc[key]["coef_err"]     = np.array([t[key]["coef_err"] for t in trials])
            mc[key]["coef_history"] = np.array([t[key]["coef_history"] for t in trials])
            mc[key]["selected"]     = [t[key]["selected"] for t in trials]
        _mc[pde_name] = mc
    return _mc
