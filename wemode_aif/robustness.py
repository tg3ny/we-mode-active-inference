"""
Robustness analyses for the three simulations.

For each simulation we re-run the HEADLINE result across variation in the
parameters that were fixed in the main report, and record whether the
qualitative finding survives. Two complementary views are used:

  * 2-D maps (heatmaps) over the two parameters most likely to interact, so the
    region in which the effect holds is visible directly;
  * 1-D sweeps over the remaining parameters, holding the others at canonical
    values, to show the effect is not an artifact of any single choice.

Outputs are JSON-serializable dicts consumed by figures/make_robustness_figures.py.
Every routine is seeded and reuses the validated functions in the sim modules.
"""
from __future__ import annotations
import numpy as np

from wemode_aif import sim1_social_orienting as s1
from wemode_aif import sim2_coupled_inference as s2
from wemode_aif import sim3_shared_conventions as s3


def _log(msg):
    print(msg, flush=True)


# ======================================================================
# SIMULATION 1: does selective orienting survive structural variation?
# Headline: full agent relies on the partner under occlusion (high q_social)
# and on itself when clear (low q_social); the pragmatic ablation stays at
# 0.5; and the full agent's error beats both fixed policies.
# ======================================================================
def sim1_robustness(n_seeds=40, base_seed=0):
    base = dict(s1.DEFAULT)
    sweeps = {
        "sigma_social": [0.6, 0.9, 1.1, 1.5, 2.0, 3.0],
        "sigma_drift":  [0.6, 0.9, 1.1, 1.5, 2.0, 3.0],
        "gamma":        [2.0, 4.0, 6.0, 8.0, 12.0, 16.0],
        "L":            [9, 11, 15, 19, 23, 27],
    }
    labels = {
        "sigma_social": "partner-report noise  \u03c3_social",
        "sigma_drift":  "target drift  \u03c3_drift",
        "gamma":        "policy precision  \u03b3",
        "L":            "number of locations  L",
    }
    out = {"labels": labels, "sweeps": {}}
    for pname, grid in sweeps.items():
        _log(f"  [sim1] sweeping {pname} ({len(grid)} values)")
        rec = {"grid": list(map(float, grid)),
               "full_qsoc_occ": [], "full_qsoc_clear": [], "prag_qsoc_occ": [],
               "full_err": [], "social_only_err": [], "self_only_err": []}
        for v in grid:
            p = dict(base); p[pname] = v
            summ, _, _ = s1.experiment_timeseries(p=p, n_seeds=n_seeds, base_seed=base_seed)
            rec["full_qsoc_occ"].append(summ["full"]["qsoc_occ"][0])
            rec["full_qsoc_clear"].append(summ["full"]["qsoc_clear"][0])
            rec["prag_qsoc_occ"].append(summ["pragmatic"]["qsoc_occ"][0])
            rec["full_err"].append(summ["full"]["err"][0])
            rec["social_only_err"].append(summ["social_only"]["err"][0])
            rec["self_only_err"].append(summ["self_only"]["err"][0])
        out["sweeps"][pname] = rec
    return out


# ======================================================================
# SIMULATION 2: does over-coupling survive, and how does it depend on
# sensor reliability x redundancy (the two interacting drivers)?
# Outcome per cell: excess veridical surprise paid at the free-energy-optimal
# precision relative to the veridically optimal precision (the echo-chamber
# cost), plus the over-coupling gap in precision units.
# ======================================================================
PI_FINE = np.array([0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.45, 0.6, 0.9, 1.4, 2.0])


def _sim2_cell(params, redundancy, n_seeds, base_seed):
    g, res = s2.run_sweep(params=params, pi_grid=PI_FINE,
                          n_seeds=n_seeds, base_seed=base_seed, redundancy=redundancy)
    vfe = np.array(res["vfe"]["mean"]); vs = np.array(res["verid_surprise"]["mean"])
    i_fe = int(np.argmin(vfe)); i_vd = int(np.argmin(vs))
    interior = (0 < i_fe < len(g) - 1)
    return dict(pi_fe=float(g[i_fe]), pi_vd=float(g[i_vd]),
                gap=float(g[i_fe] - g[i_vd]),
                excess=float(vs[i_fe] - vs[i_vd]),
                interior=bool(interior))


def sim2_robustness_map(n_seeds=40, base_seed=0):
    base = dict(s2.DEFAULT)
    bad_grid = [4.0, 9.0, 16.0, 25.0, 36.0, 49.0]
    red_grid = [0.0, 0.2, 0.4, 0.6, 0.8]
    excess = np.full((len(red_grid), len(bad_grid)), np.nan)
    gap = np.full((len(red_grid), len(bad_grid)), np.nan)
    interior = np.zeros((len(red_grid), len(bad_grid)), dtype=bool)
    for r, red in enumerate(red_grid):
        _log(f"  [sim2] map row redundancy={red} ({r+1}/{len(red_grid)})")
        for c, vb in enumerate(bad_grid):
            p = dict(base); p["obs_var_bad"] = vb
            cell = _sim2_cell(p, red, n_seeds, base_seed)
            excess[r, c] = cell["excess"]; gap[r, c] = cell["gap"]
            interior[r, c] = cell["interior"]
    return dict(bad_grid=bad_grid, red_grid=red_grid,
                excess=excess.tolist(), gap=gap.tolist(),
                interior=interior.tolist())


def sim2_robustness_sweeps(n_seeds=40, base_seed=0):
    base = dict(s2.DEFAULT)
    red_fixed = 0.6
    sweeps = {
        "obs_var_good": [0.5, 1.0, 2.0, 4.0, 6.0],
        "process_var":  [0.5, 1.0, 2.0, 4.0, 6.0],
        "shared_persist": [0.0, 0.3, 0.6, 0.9, 0.95],
        "burn_in":      [20, 40, 60, 80],
    }
    labels = {
        "obs_var_good": "good-sensor variance",
        "process_var":  "process variance",
        "shared_persist": "shared-disturbance persistence",
        "burn_in":      "burn-in (steps)",
    }
    sw = {"labels": labels, "red_fixed": red_fixed, "data": {}}
    for pname, grid in sweeps.items():
        _log(f"  [sim2] sweeping {pname} ({len(grid)} values)")
        rec = {"grid": list(map(float, grid)), "excess": [], "gap": []}
        for v in grid:
            p = dict(base); p[pname] = (int(v) if pname == "burn_in" else float(v))
            cell = _sim2_cell(p, red_fixed, n_seeds, base_seed)
            rec["excess"].append(cell["excess"]); rec["gap"].append(cell["gap"])
        sw["data"][pname] = rec
    return sw


def sim2_robustness(n_seeds=40, base_seed=0):
    return dict(twod=sim2_robustness_map(n_seeds, base_seed),
                sweeps=sim2_robustness_sweeps(n_seeds, base_seed))


# ======================================================================
# SIMULATION 3: does the dyadic->shared crossover survive, and how does the
# crossover group size depend on attention budget K x heterogeneity (spread)?
# Plus: is the overshoot->stereotyping rise monotonic across group sizes?
# ======================================================================
SIM3_N_GRID = [2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 16, 18, 20]


def sim3_robustness_map(n_seeds=30, base_seed=0):
    base = dict(s3.DEFAULT_PARAMS)
    K_grid = [2, 3, 4, 5]
    spread_grid = [0.5, 0.7, 0.9, 1.1, 1.3, 1.5, 1.7]
    crossover = np.full((len(K_grid), len(spread_grid)), np.nan)
    for r, K in enumerate(K_grid):
        _log(f"  [sim3] map row K={K} ({r+1}/{len(K_grid)})")
        for c, spread in enumerate(spread_grid):
            p = dict(base); p["attention_budget"] = K; p["spread"] = spread
            Ng, res = s3.run_vs_group_size(params=p, N_grid=SIM3_N_GRID,
                                           n_seeds=n_seeds, base_seed=base_seed)
            xo = s3.crossover_N(Ng, res)
            crossover[r, c] = np.nan if xo is None else float(xo)
    return dict(K_grid=K_grid, spread_grid=spread_grid, crossover=crossover.tolist())


def sim3_robustness_sweeps(n_seeds=30, base_seed=0):
    base = dict(s3.DEFAULT_PARAMS)
    sweeps = {
        "obs_var":         [0.2, 0.4, 0.6, 0.9, 1.3],
        "conv_persistence": [0.90, 0.94, 0.96, 0.98, 0.99],
        "pv_dev":          [0.2, 0.3, 0.4, 0.6, 0.8],
    }
    labels = {
        "obs_var": "observation variance",
        "conv_persistence": "convention persistence  \u03c6_g",
        "pv_dev": "deviation belief growth  (staleness)",
    }
    sw = {"labels": labels, "data": {}}
    for pname, grid in sweeps.items():
        _log(f"  [sim3] sweeping {pname} ({len(grid)} values)")
        rec = {"grid": list(map(float, grid)), "crossover_N": []}
        for v in grid:
            p = dict(base); p[pname] = float(v)
            Ng, res = s3.run_vs_group_size(params=p, N_grid=SIM3_N_GRID,
                                           n_seeds=n_seeds, base_seed=base_seed)
            xo = s3.crossover_N(Ng, res)
            rec["crossover_N"].append(None if xo is None else float(xo))
        sw["data"][pname] = rec

    agg_grid = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0]
    over = {"aggressiveness": agg_grid, "N_values": [3, 6, 10, 15], "stereo_error": {}}
    for N in over["N_values"]:
        _log(f"  [sim3] overshoot curve N={N}")
        rows = s3.run_overshoot(N=N, n_seeds=50, aggressiveness_grid=agg_grid)
        over["stereo_error"][str(N)] = [float(se) for (_a, _pr, se, _fp) in rows]
    return dict(sweeps=sw, overshoot=over)


def sim3_robustness(n_seeds=30, base_seed=0):
    mp = sim3_robustness_map(n_seeds, base_seed)
    rest = sim3_robustness_sweeps(n_seeds, base_seed)
    return dict(twod=mp, sweeps=rest["sweeps"], overshoot=rest["overshoot"])


def run_all_robustness():
    _log("Robustness: Simulation 1 ...")
    r1 = sim1_robustness()
    _log("Robustness: Simulation 2 ...")
    r2 = sim2_robustness()
    _log("Robustness: Simulation 3 ...")
    r3 = sim3_robustness()
    return {"sim1": r1, "sim2": r2, "sim3": r3}


def sim3_aggressiveness_decomposition(N=10, n_seeds=60, base_seed=0):
    """Separate the two roles of reduction aggressiveness:
      (A) lower the prune threshold while holding the reduced-prior precision at
          its calibrated value (precision_mult = 1);
      (B) tighten the reduced-prior precision while holding the threshold at the
          exact Bayesian value (0).
    Also report, at the calibrated point (threshold 0, mult 1), the honest
    stereotype error, pruning rate, and false-pruning rate among genuinely
    distinctive partners. Outcomes are averaged over seeded runs.
    """
    base = dict(s3.DEFAULT_PARAMS)

    def avg(**kw):
        se, pr, fp = [], [], []
        for sd in range(n_seeds):
            r = s3.run_bmr_episode(N, np.random.default_rng(13 * N + base_seed + sd),
                                   base, **kw)
            se.append(r["stereotype_error"]); pr.append(r["prune_rate"])
            fp.append(r["false_prune_distinct_rate"])
        return (float(np.mean(se)), float(np.std(se)),
                float(np.mean(pr)), float(np.mean(fp)))

    thresholds = [0.0, -0.5, -1.0, -2.0, -4.0]
    A = {"threshold": thresholds, "stereo_error": [], "stereo_sd": [],
         "prune_rate": [], "false_prune_distinct": []}
    for th in thresholds:
        se, sd, pr, fp = avg(prune_threshold=th, precision_mult=1.0)
        A["stereo_error"].append(se); A["stereo_sd"].append(sd)
        A["prune_rate"].append(pr); A["false_prune_distinct"].append(fp)

    mults = [1.0, 1.5, 2.0, 3.0, 5.0]
    B = {"precision_mult": mults, "stereo_error": [], "stereo_sd": [],
         "prune_rate": [], "false_prune_distinct": []}
    for m in mults:
        se, sd, pr, fp = avg(prune_threshold=0.0, precision_mult=m)
        B["stereo_error"].append(se); B["stereo_sd"].append(sd)
        B["prune_rate"].append(pr); B["false_prune_distinct"].append(fp)

    cse, csd, cpr, cfp = avg(prune_threshold=0.0, precision_mult=1.0)
    calibrated = dict(stereo_error=cse, stereo_sd=csd, prune_rate=cpr,
                      false_prune_distinct=cfp, N=N, n_seeds=n_seeds)
    return dict(threshold_only=A, precision_only=B, calibrated=calibrated)


def sim3_meaningful_failure(N=10, n_seeds=60, base_seed=0):
    """Stereotype-like assimilation that emerges under the EXACT Bayesian
    criterion (threshold 0, alpha 1), driven by biased experience or assumptions
    rather than a deliberately liberal pruning rule. Two psychologically
    meaningful misspecifications are tested:
      (a) reduced individuating data: shorter observation histories per partner;
      (b) misbelieved heterogeneity: the agent's deviation prior is more diffuse
          than the truth (it expects people to differ more than they do), which
          via Occam makes the parsimonious group model win for partners whose
          real distinctiveness is only moderate.
    In both, the decision rule is the exact Bayesian criterion; only experience
    or assumptions are biased.
    """
    base = dict(s3.DEFAULT_PARAMS)
    true_spread = base["spread"]

    def avg(**kw):
        se, pr, fp = [], [], []
        for sd in range(n_seeds):
            r = s3.run_bmr_episode(N, np.random.default_rng(13 * N + base_seed + sd),
                                   base, prune_threshold=0.0, precision_mult=1.0, **kw)
            se.append(r["stereotype_error"]); pr.append(r["prune_rate"])
            fp.append(r["false_prune_distinct_rate"])
        return (float(np.mean(se)), float(np.std(se)), float(np.mean(pr)), float(np.mean(fp)))

    Ts = [160, 80, 40, 20, 10]
    data = {"T": Ts, "stereo_error": [], "stereo_sd": [], "prune_rate": [], "false_prune_distinct": []}
    for T in Ts:
        se, sd, pr, fp = avg(T=T, burn_in=min(50, T // 2))
        data["stereo_error"].append(se); data["stereo_sd"].append(sd)
        data["prune_rate"].append(pr); data["false_prune_distinct"].append(fp)

    ratios = [1.0, 1.5, 2.0, 3.0]
    het = {"ratio": ratios, "assumed_spread": [], "stereo_error": [], "stereo_sd": [],
           "prune_rate": [], "false_prune_distinct": []}
    for r in ratios:
        se, sd, pr, fp = avg(assumed_spread=true_spread * r)
        het["assumed_spread"].append(float(true_spread * r))
        het["stereo_error"].append(se); het["stereo_sd"].append(sd)
        het["prune_rate"].append(pr); het["false_prune_distinct"].append(fp)

    return dict(reduced_data=data, misbelieved_heterogeneity=het,
                N=N, n_seeds=n_seeds, true_spread=float(true_spread))
