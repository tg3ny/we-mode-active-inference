"""
Simulation 2 (active inference): COUPLING AS A SELECTED SOCIAL PRECISION, AND
THE ECHO-CHAMBER COST OF OVER-COUPLING.

The manuscript's minimal model swept a coupling gain by hand and reported an
interior optimum. Here the coupling is the agent's SOCIAL PRECISION, the
precision it assigns to a partner's broadcast estimate, and it is a control the
agent SELECTS by minimizing variational free energy. Two complementary agents
track a shared 2-D target: agent A senses dimension 0 well and dimension 1
poorly; agent B is the mirror image. Each broadcasts its sensory-posterior mean;
each treats the partner broadcast as a second observation modality of the shared
target.

Three results:

  (A) An interior optimum, not assumed but SCORED. Sweeping the social precision
      pi, the agent's accumulated VARIATIONAL FREE ENERGY (its surprise about its
      COMPLETE sensory stream: its own sensor plus the partner broadcast, the
      negative log marginal likelihood of everything it observes) has an interior
      minimum. Isolation (pi = 0) leaves the agent poor on its weak dimension and
      unable to predict the partner. Over-coupling corrupts the agent on its
      strong dimension (it is pulled toward a partner who is unreliable there)
      and makes its own next observation surprising. The minimum is the
      reliability-weighted middle.

  (B) Selection realizes manuscript implication 1. An agent that scores a menu of
      social precisions by free energy and commits to the minimum converges on
      the interior optimum, intermediate coupling rather than isolation or
      merger.

  (C) The echo-chamber cost (the manuscript's redundancy prediction and a
      computational seed of its alignment "dark side"). The free-energy-selected
      precision systematically EXCEEDS the veridically optimal precision: the
      agent OVER-COUPLES, because subjective surprise cannot see that two
      estimates share information. When partners' observation noise becomes
      correlated (redundant), the excess veridical surprise incurred at the
      free-energy-selected precision (overconfidence, miscalibration) grows
      monotonically. The same drive that builds shared inference produces
      overconfident over-coupling exactly when partners echo one another.

Linear-Gaussian active inference: the generative model is Gaussian, the posterior
is exact, and free energy is the negative log marginal likelihood of the agent's
observations under its predictive model (surprise; lower = better). Veridical
surprise and error are computed by the experimenter against the hidden target and
are NEVER available to the agent.
"""

from __future__ import annotations
import numpy as np


def gaussian_surprise(o, mu_pred, var_pred, obs_var):
    """Negative log marginal likelihood of a scalar observation under a linear-
    Gaussian predictive model  o ~ N(mu_pred, var_pred + obs_var). This is the
    per-observation variational free energy for an exact Gaussian posterior:
    minimized when the predictive mean is accurate and the predictive variance is
    calibrated to the actual error, so overconfidence is penalized."""
    s2 = var_pred + obs_var
    return 0.5 * np.log(2.0 * np.pi * s2) + (o - mu_pred) ** 2 / (2.0 * s2)


DEFAULT = dict(
    process_var=1.0,
    obs_var_good=1.0,      # well-sensed dimension (std 1)
    obs_var_bad=25.0,      # poorly-sensed dimension (std 5)
    T=220,
    burn_in=40,
    shared_persist=0.9,    # AR(1) persistence of the shared (redundant) component
)

# the control: social precision the agent assigns to the partner broadcast
PI_GRID = np.array([0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.45, 0.6, 0.9, 1.4, 2.0])


def _target(T, rng, pv):
    """Smooth 2-D target (independent momentum walks)."""
    z = np.zeros((T, 2)); v = np.zeros(2)
    for t in range(1, T):
        v = 0.9 * v + rng.normal(0, np.sqrt(pv) * 0.6, 2)
        z[t] = z[t - 1] + v
    return z


def run_episode(pi, rng, params=None, redundancy=0.0):
    """Two complementary agents track a 2-D target; each imports the partner's
    broadcast with social precision pi (uniform across dimensions: a single
    coupling parameter, as in the manuscript). Returns, for agent A:
      vfe            : accumulated surprise over A's full sensory stream
                       (own sensor + partner broadcast); what the agent minimizes
      verid_surprise : experimenter log score against the hidden target
                       (calibration-sensitive; penalizes overconfidence)
      verid_error    : experimenter mean squared error against the hidden target

    redundancy in [0,1): fraction of each agent's observation noise that is a
    shared, persistent common component (redundant social information).
    """
    p = params or DEFAULT
    pv = p["process_var"]; vg = p["obs_var_good"]; vb = p["obs_var_bad"]
    T = p["T"]; burn = p["burn_in"]; sp = p["shared_persist"]
    z = _target(T, rng, pv)
    varA = np.array([vg, vb])      # A: good dim0, poor dim1
    varB = np.array([vb, vg])      # B: poor dim0, good dim1
    pivec = np.atleast_1d(np.asarray(pi, dtype=float))
    if pivec.size == 1:
        pivec = np.full(2, float(pivec[0]))   # one global kappa across dimensions

    muA = np.zeros(2); vA = np.full(2, 100.0)
    muB = np.zeros(2); vB = np.full(2, 100.0)
    b = np.zeros(2)                # persistent shared disturbance

    F = 0.0; vsurp = 0.0; verr = 0.0; n = 0
    post_var_sum = 0.0; sqerr_dim_sum = 0.0; cover95 = 0; ndim = 0
    inv_pi = np.where(pivec > 0, 1.0 / np.where(pivec > 0, pivec, 1.0), 1e6)   # assumed social obs variance per dim

    for t in range(T):
        vA_pred = vA + pv; vB_pred = vB + pv
        muA_pred, muB_pred = muA.copy(), muB.copy()

        # observations: shared persistent component (redundant) + private noise
        b = sp * b + rng.normal(0, 1, 2)
        amp = np.sqrt(redundancy); idp = np.sqrt(1.0 - redundancy)
        oA = z[t] + np.sqrt(varA) * (amp * b + idp * rng.normal(0, 1, 2))
        oB = z[t] + np.sqrt(varB) * (amp * b + idp * rng.normal(0, 1, 2))

        # private-channel surprise: predict own observation from predictive prior
        if t >= burn:
            for d in range(2):
                F += gaussian_surprise(oA[d], muA_pred[d], vA_pred[d], varA[d])

        # sensory posteriors (own sensor only)
        precA = 1.0 / vA_pred + 1.0 / varA
        muA_s = (muA_pred / vA_pred + oA / varA) / precA; vA_s = 1.0 / precA
        precB = 1.0 / vB_pred + 1.0 / varB
        muB_s = (muB_pred / vB_pred + oB / varB) / precB; vB_s = 1.0 / precB

        # social-channel surprise: predict the partner broadcast m_B = muB_s
        m_B = muB_s
        if t >= burn:
            for d in range(2):
                F += gaussian_surprise(m_B[d], muA_pred[d], vA_pred[d], inv_pi[d])

        # consistent mean+variance update with social precision pivec (per dim)
        muA = (muA_s / vA_s + pivec * m_B) / (1.0 / vA_s + pivec); vA = 1.0 / (1.0 / vA_s + pivec)
        muB = (muB_s / vB_s + pivec * muA_s) / (1.0 / vB_s + pivec); vB = 1.0 / (1.0 / vB_s + pivec)

        if t >= burn:
            for d in range(2):
                vsurp += 0.5 * np.log(2 * np.pi * vA[d]) + (z[t, d] - muA[d]) ** 2 / (2 * vA[d])
                se_d = (z[t, d] - muA[d]) ** 2
                post_var_sum += vA[d]; sqerr_dim_sum += se_d
                if se_d <= (1.959964 ** 2) * vA[d]:
                    cover95 += 1
                ndim += 1
            verr += float(np.sum((muA - z[t]) ** 2))
            n += 1

    n = max(n, 1); ndim = max(ndim, 1)
    mean_post_var = post_var_sum / ndim
    mean_sqerr_dim = sqerr_dim_sum / ndim
    return dict(vfe=F / n, verid_surprise=vsurp / n, verid_error=verr / n,
                mean_post_var=mean_post_var, mean_sqerr_dim=mean_sqerr_dim,
                calibration_ratio=mean_post_var / max(mean_sqerr_dim, 1e-12),
                coverage95=cover95 / ndim)


def run_sweep(params=None, pi_grid=None, n_seeds=100, base_seed=0, redundancy=0.0):
    params = params or DEFAULT
    pi_grid = PI_GRID if pi_grid is None else np.asarray(pi_grid)
    keys = ("vfe", "verid_surprise", "verid_error")
    res = {k: {"mean": [], "sd": []} for k in keys}
    for pi in pi_grid:
        acc = {k: [] for k in keys}
        for s in range(n_seeds):
            r = run_episode(pi, np.random.default_rng(base_seed + s), params, redundancy)
            for k in keys:
                acc[k].append(r[k])
        for k in keys:
            res[k]["mean"].append(float(np.mean(acc[k])))
            res[k]["sd"].append(float(np.std(acc[k])))
    return pi_grid, res


def run_selection(params=None, pi_menu=None, n_seeds=100, base_seed=500,
                  gamma=3.0, redundancy=0.0):
    """An agent that SELECTS its social precision: each episode it scores a menu
    of precisions by accumulated free energy on a world drawn from the same
    statistics, commits to the minimum (argmin), and also forms a softmax
    posterior over the menu (precision gamma). Reports the selection distribution,
    showing convergence on the interior optimum rather than 0 or merger."""
    params = params or DEFAULT
    pi_menu = PI_GRID if pi_menu is None else np.asarray(pi_menu)
    chosen = []; soft = np.zeros(len(pi_menu))
    for s in range(n_seeds):
        F = np.array([run_episode(pi, np.random.default_rng(base_seed + s),
                                  params, redundancy)["vfe"] for pi in pi_menu])
        q = np.exp(-gamma * (F - F.min())); q /= q.sum()
        soft += q
        chosen.append(float(pi_menu[int(np.argmin(F))]))
    soft /= n_seeds
    return dict(pi_menu=list(map(float, pi_menu)), chosen=chosen,
                mean_selected=float(np.mean(chosen)),
                argmin_hist={float(p): chosen.count(float(p)) for p in pi_menu},
                soft_posterior=list(map(float, soft)),
                expected_pi=float(np.sum(soft * pi_menu)))


def run_redundancy_analysis(params=None, pi_grid=None, n_seeds=100,
                            redundancies=(0.0, 0.3, 0.6, 0.85)):
    """For each redundancy level, locate the free-energy-selected precision and
    the veridically optimal precision, and measure the over-coupling gap and the
    excess veridical surprise incurred at the free-energy choice (the
    echo-chamber cost)."""
    params = params or DEFAULT
    pi_grid = PI_GRID if pi_grid is None else np.asarray(pi_grid)
    out = []
    for red in redundancies:
        g, res = run_sweep(params, pi_grid, n_seeds=n_seeds, redundancy=red)
        vfe = np.array(res["vfe"]["mean"]); vs = np.array(res["verid_surprise"]["mean"])
        i_fe = int(np.argmin(vfe)); i_vd = int(np.argmin(vs))
        out.append(dict(redundancy=float(red),
                        pi_freeenergy=float(g[i_fe]),
                        pi_veridical=float(g[i_vd]),
                        overcouple_gap=float(g[i_fe] - g[i_vd]),
                        excess_verid_surprise=float(vs[i_fe] - vs[i_vd])))
    return out


if __name__ == "__main__":
    print("Simulation 2: coupling as a selected social precision\n")
    grid, res = run_sweep(n_seeds=150)
    vfe = res["vfe"]["mean"]; vs = res["verid_surprise"]["mean"]; ve = res["verid_error"]["mean"]
    i_fe = int(np.argmin(vfe)); i_vd = int(np.argmin(vs))
    print(f"{'pi':>6}  {'subj VFE':>10}  {'verid surprise':>14}  {'verid error':>11}")
    for i, p in enumerate(grid):
        tag = ""
        if i == i_fe: tag += "  <- min subj VFE"
        if i == i_vd: tag += "  <- min verid surprise"
        print(f"{p:6.2f}  {vfe[i]:10.3f}  {vs[i]:14.3f}  {ve[i]:11.3f}{tag}")
    print(f"\n(A) interior optimum of free energy at pi = {grid[i_fe]:.2f}")
    print(f"    veridically optimal precision at pi = {grid[i_vd]:.2f}"
          f"  -> the agent OVER-COUPLES by {grid[i_fe] - grid[i_vd]:.2f} in precision")

    print("\n(B) active selection of social precision:")
    sel = run_selection(n_seeds=150)
    print(f"    mean selected pi (argmin)    : {sel['mean_selected']:.3f}")
    print(f"    expected pi (soft posterior) : {sel['expected_pi']:.3f}")
    print(f"    selection histogram          : {sel['argmin_hist']}")

    print("\n(C) echo-chamber cost: over-coupling and its growth with redundancy")
    print(f"    {'redundancy':>10}  {'pi(FE)':>7}  {'pi(verid)':>9}  {'gap':>5}  {'excess verid surprise':>21}")
    for row in run_redundancy_analysis(n_seeds=120):
        print(f"    {row['redundancy']:10.2f}  {row['pi_freeenergy']:7.2f}  "
              f"{row['pi_veridical']:9.2f}  {row['overcouple_gap']:5.2f}  "
              f"{row['excess_verid_surprise']:21.3f}")


def run_calibration(params=None, kappa_values=None, n_seeds=120, base_seed=0):
    """At each social precision kappa, report whether the agent is overconfident,
    i.e. whether its posterior variance is too small relative to its realized
    squared error, and whether nominal 95% intervals cover the target. This
    distinguishes over-coupling (worse accuracy) from genuine overconfidence
    (miscalibrated uncertainty). calibration_ratio = mean posterior variance /
    mean realized squared error; < 1 means overconfident, ~1 means calibrated.
    """
    params = params or DEFAULT
    if kappa_values is None:
        kappa_values = [0.0, 0.1, 0.6, 1.0]
    rows = []
    for k in kappa_values:
        cr, cov, pv, se, ve = [], [], [], [], []
        for s in range(n_seeds):
            r = run_episode(k, np.random.default_rng(7919 * s + base_seed), params)
            cr.append(r["calibration_ratio"]); cov.append(r["coverage95"])
            pv.append(r["mean_post_var"]); se.append(r["mean_sqerr_dim"])
            ve.append(r["verid_error"])
        rows.append(dict(kappa=float(k),
                         calibration_ratio=float(np.mean(cr)),
                         coverage95=float(np.mean(cov)),
                         mean_post_var=float(np.mean(pv)),
                         mean_sqerr_dim=float(np.mean(se)),
                         verid_error=float(np.mean(ve))))
    return rows


def run_dimension_specific(params=None, grid=None, n_seeds=80, base_seed=0):
    """Control for the single-kappa restriction. Compare the over-coupling of
    (a) the best global scalar kappa and (b) the best dimension-specific pair
    (kappa_0, kappa_1), both selected by free energy, each measured as excess
    target-based surprise above that model class's own target-accuracy optimum.
    If over-coupling persists with dimension-specific precision, the scalar
    restriction is not its source.
    """
    params = params or DEFAULT
    grid = np.asarray(grid if grid is not None else [0.0, 0.1, 0.2, 0.3, 0.45, 0.6, 0.9, 1.4])

    def avg(kap):
        fe, vs = [], []
        for s in range(n_seeds):
            r = run_episode(kap, np.random.default_rng(104729 * s + base_seed), params)
            fe.append(r["vfe"]); vs.append(r["verid_surprise"])
        return float(np.mean(fe)), float(np.mean(vs))

    # global scalar
    g = {float(k): avg(k) for k in grid}
    fe_opt_g = min(g, key=lambda k: g[k][0]); vs_opt_g = min(g, key=lambda k: g[k][1])
    excess_global = g[fe_opt_g][1] - g[vs_opt_g][1]

    # dimension-specific pair (2-D grid)
    cells = {}
    for ik, k0 in enumerate(grid):
        print(f"    dimension-specific grid: row {ik + 1}/{len(grid)}", flush=True)
        for k1 in grid:
            cells[(float(k0), float(k1))] = avg(np.array([k0, k1]))
    fe_opt_d = min(cells, key=lambda c: cells[c][0]); vs_opt_d = min(cells, key=lambda c: cells[c][1])
    excess_dimspec = cells[fe_opt_d][1] - cells[vs_opt_d][1]

    return dict(global_fe_optimum=fe_opt_g, global_target_optimum=vs_opt_g,
                excess_global=excess_global,
                dimspec_fe_optimum=list(fe_opt_d), dimspec_target_optimum=list(vs_opt_d),
                excess_dimspec=excess_dimspec, n_seeds=n_seeds)
