"""
Simulation 3 (active inference): SHARED CONVENTIONS SELECTED BY MODEL EVIDENCE,
AND STEREOTYPING AS MODEL-REDUCTION OVERSHOOT.

The manuscript's minimal model compared a dyadic strategy (a separate model per
partner) against a shared convention (one agent-neutral model) and reported a
group-size crossover, but it scored the two with a STIPULATED description-length
penalty (a fixed cost per maintained model). Here the crossover instead emerges
from genuine VARIATIONAL FREE ENERGY, and the convention is SELECTED by Bayesian
model reduction (model evidence), not assumed.

Generative world. N agents act on a shared, slowly drifting convention g(t) (an
AR(1) global signal) plus stable individual deviations delta_j(t) (stationary
AR(1), dispersion = heterogeneity "spread"). Each agent's action is
g(t) + delta_j(t) + execution noise; observers see noisy samples of others'
actions.

Two generative models an observer can hold:
  - DYADIC (full): one latent for the convention plus one latent per partner
    deviation. Predicts partner j by convention + deviation_j. Attention is
    finite: only K partner deviations can be refreshed per round, so beyond
    K the rest grow stale and uncertain. Accuracy is high when it can keep up;
    total complexity grows with N.
  - SHARED (reduced): a single convention latent, agent-neutral. Predicts every
    partner by the convention and treats individual deviations as observation
    variance. Complexity is O(1) in N, and pooling all partners sharpens the
    convention, but it cannot capture who is who.

Free energy is the proper variational quantity, accumulated per agent:
    F = sum_observations  -E_q[ ln p(o | theta) ]      (accuracy, surprise units)
      + sum_updated_latents KL[ q(theta) || p_pred(theta) ]   (complexity)
both terms DERIVED (no stipulated per-model penalty). Accuracy is the expected
log-likelihood at the fixed sensory precision, so an uncertain (stale) belief is
penalized rather than excused.

Results:
  (A) Crossover. Sweeping group size N, the dyadic model has lower free energy in
      small groups (individuation is cheap and accurate) and the shared
      convention has lower free energy in large groups (individuation is
      expensive and goes stale). The crossover emerges from accuracy vs
      complexity, not a stipulated cost.
  (B) Phase structure. The crossover group size rises with the attention budget K
      and with heterogeneity (spread): shared conventions win in large, low-
      heterogeneity groups; dyadic tracking wins in small or highly
      heterogeneous ones.
  (C) Selection by Bayesian model reduction. From the dyadic posteriors, exact
      Gaussian BMR prunes a partner's deviation toward the convention whenever
      that increases model evidence. The pruned (reduced) model is selected on
      evidence; the number pruned grows with N.
  (D) The dark side: stereotyping as BMR overshoot. Under finite attention, large
      groups give thin individuating evidence per partner, so BMR prunes
      genuinely deviating partners into the convention. The veridical error on
      these wrongly-pruned partners (stereotyping cost) grows with group size and
      with reduction aggressiveness, the same evidence-maximizing drive that
      yields efficient conventions, pushed until it discards real individual
      structure.

Linear-Gaussian throughout: posteriors are exact, KL and BMR have closed forms.
"""

from __future__ import annotations
import numpy as np


# ----------------------------------------------------------------------
# Gaussian helpers (scalar)
# ----------------------------------------------------------------------

def kl_gauss(m_post, v_post, m_pred, v_pred):
    """KL[ N(m_post, v_post) || N(m_pred, v_pred) ]: the complexity (belief
    update) cost of moving from the predictive prior to the posterior."""
    return 0.5 * (np.log(v_pred / v_post) + (v_post + (m_post - m_pred) ** 2) / v_pred - 1.0)


def accuracy_surprise(o, m_pred, v_pred, obs_var):
    """-E_q[ ln N(o; theta, obs_var) ] with q = N(m_pred, v_pred): the expected
    surprise (negative accuracy) of observation o at fixed sensory precision.
    Belief uncertainty v_pred adds a penalty, so stale uncertain beliefs are
    penalized, not excused."""
    return 0.5 * np.log(2 * np.pi * obs_var) + ((o - m_pred) ** 2 + v_pred) / (2 * obs_var)


DEFAULT_PARAMS = dict(
    obs_var=0.40,            # observation noise variance
    exec_noise=0.10,         # execution noise on emitted actions
    spread=1.00,             # heterogeneity: stationary s.d. of individual deviations
    offset_persistence=0.90, # AR(1) phi for individual deviations
    conv_persistence=0.98,   # AR(1) phi for the drifting convention
    conv_innov=0.15,         # convention innovation scale
    attention_budget=3,      # K: partner deviations refreshed per round (dyadic)
    pv_conv=0.05,            # convention belief growth per round
    pv_dev=0.40,             # deviation belief growth per round (drives staleness)
    init_var=10.0,
)

CANON_N_GRID = [2, 3, 4, 5, 6, 8, 10, 12, 15]


def run_group(N, rng, strategy, params=None, T=160, burn_in=50):
    """One group run; returns mean total free energy per agent per round for the
    chosen strategy, decomposed into accuracy and complexity."""
    p = params or DEFAULT_PARAMS
    ov = p["obs_var"]; exec_sd = p["exec_noise"]; spread = p["spread"]
    phi_d = p["offset_persistence"]; phi_g = p["conv_persistence"]
    conv_innov = p["conv_innov"]; K = p["attention_budget"]
    pv_g = p["pv_conv"]; pv_d = p["pv_dev"]; init_var = p["init_var"]
    ov_eff = ov + exec_sd ** 2

    g = 0.0
    delta = rng.normal(0.0, spread, N)
    innov_d = spread * np.sqrt(1.0 - phi_d ** 2)

    cg = 0.0; vcg = init_var
    cd = np.zeros(N); vcd = np.full(N, init_var)
    ptr = 0
    acc_sum = 0.0; cmp_sum = 0.0; nn = 0

    for t in range(T):
        g = phi_g * g + conv_innov * np.sqrt(1.0 - phi_g ** 2) * rng.normal()
        delta = phi_d * delta + innov_d * rng.normal(0.0, 1.0, N)
        actions = g + delta + rng.normal(0.0, exec_sd, N)
        others = np.arange(1, N)
        obs = actions[others] + rng.normal(0.0, np.sqrt(ov), N - 1)

        F_acc = 0.0; F_cmp = 0.0
        vcg_p = vcg + pv_g; cg_p = cg

        if strategy == "shared":
            # one convention latent; deviations enter as observation variance
            for o in obs:
                F_acc += accuracy_surprise(o, cg_p, vcg_p + spread ** 2, ov_eff)
            # pool all partners to estimate the convention; per-sample variance
            # for the mean includes the unmodeled deviation dispersion
            samp_var = ov_eff + spread ** 2
            prec = 1.0 / vcg_p + (N - 1) / samp_var
            cg = (cg_p / vcg_p + np.sum(obs) / samp_var) / prec
            vcg = 1.0 / prec
            F_cmp += kl_gauss(cg, vcg, cg_p, vcg_p)

        else:  # dyadic / full, with finite attention K
            vcd_p = vcd + pv_d; cd_p = cd.copy()
            for idx, j in enumerate(others):
                F_acc += accuracy_surprise(obs[idx], cg_p + cd_p[j], vcg_p + vcd_p[j], ov_eff)
            # refresh convention from deviation-removed residuals
            resid = obs - cd_p[others]
            prec = 1.0 / vcg_p + (N - 1) / ov_eff
            cg = (cg_p / vcg_p + np.sum(resid) / ov_eff) / prec
            vcg = 1.0 / prec
            F_cmp += kl_gauss(cg, vcg, cg_p, vcg_p)
            # refresh only K deviations (round-robin); others go stale
            k = min(K, N - 1)
            sel = set(((ptr + np.arange(k)) % (N - 1)).tolist())
            ptr = (ptr + k) % (N - 1)
            for pos in range(N - 1):
                j = others[pos]
                if pos in sel:
                    od = obs[pos] - cg
                    prec_d = 1.0 / vcd_p[j] + 1.0 / ov_eff
                    cd[j] = (cd_p[j] / vcd_p[j] + od / ov_eff) / prec_d
                    vcd[j] = 1.0 / prec_d
                    F_cmp += kl_gauss(cd[j], vcd[j], cd_p[j], vcd_p[j])
                else:
                    cd[j] = cd_p[j]; vcd[j] = vcd_p[j]

        if t >= burn_in:
            acc_sum += F_acc; cmp_sum += F_cmp; nn += 1

    nn = max(nn, 1)
    acc = acc_sum / nn; cmp = cmp_sum / nn
    return dict(accuracy=acc, complexity=cmp, free_energy=acc + cmp)


def run_vs_group_size(params=None, N_grid=None, n_seeds=40, T=160, burn_in=50, base_seed=0):
    params = params or DEFAULT_PARAMS
    N_grid = N_grid or CANON_N_GRID
    out = {s: {"accuracy": [], "complexity": [], "free_energy": [], "fe_sd": []}
           for s in ("dyadic", "shared")}
    for N in N_grid:
        for strat in ("dyadic", "shared"):
            a, c, f = [], [], []
            for s in range(n_seeds):
                r = run_group(N, np.random.default_rng(base_seed + 1000 * N + s),
                              strat, params, T, burn_in)
                a.append(r["accuracy"]); c.append(r["complexity"]); f.append(r["free_energy"])
            out[strat]["accuracy"].append(float(np.mean(a)))
            out[strat]["complexity"].append(float(np.mean(c)))
            out[strat]["free_energy"].append(float(np.mean(f)))
            out[strat]["fe_sd"].append(float(np.std(f)))
    return N_grid, out


def crossover_N(N_grid, out, margin=0.01):
    """Smallest N at which the shared strategy is cheaper than the dyadic one by a
    relative margin AND stays cheaper for every larger N in the grid (sustained).
    Returns None if no sustained crossover exists."""
    d = np.array(out["dyadic"]["free_energy"]); n = np.array(out["shared"]["free_energy"])
    scale = np.maximum(np.abs(d), 1e-9)
    cheaper = n < d - margin * scale
    for i in range(len(N_grid)):
        if cheaper[i] and bool(cheaper[i:].all()):
            return N_grid[i]
    return None


def run_threshold_vs_K(K_values=(2, 3, 4, 5), params=None, n_seeds=40, **kw):
    params = params or DEFAULT_PARAMS
    res = {}
    for K in K_values:
        p = dict(params); p["attention_budget"] = K
        N_grid, out = run_vs_group_size(params=p, n_seeds=n_seeds, **kw)
        res[K] = crossover_N(N_grid, out)
    return res


def run_phase(params=None, N_grid=None, spread_grid=None, n_seeds=24, T=140, burn_in=50, base_seed=0):
    """Phase diagram over (N, heterogeneity). Returns free-energy surfaces, the
    boolean map of where the shared convention wins, and the crossover N per
    spread."""
    params = dict(params or DEFAULT_PARAMS)
    N_grid = N_grid or [2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 16]
    spread_grid = spread_grid or [0.5, 0.7, 0.9, 1.1, 1.3, 1.5, 1.7]
    cost = {s: np.zeros((len(spread_grid), len(N_grid))) for s in ("dyadic", "shared")}
    for r, spread in enumerate(spread_grid):
        p = dict(params); p["spread"] = spread
        for c, N in enumerate(N_grid):
            for strat in ("dyadic", "shared"):
                f = [run_group(N, np.random.default_rng(base_seed + 7919 * r + 1000 * N + s),
                               strat, p, T, burn_in)["free_energy"] for s in range(n_seeds)]
                cost[strat][r, c] = float(np.mean(f))
    shared_wins = cost["shared"] < cost["dyadic"]
    crossovers = []
    for r in range(len(spread_grid)):
        out = {"dyadic": {"free_energy": list(cost["dyadic"][r])},
               "shared": {"free_energy": list(cost["shared"][r])}}
        crossovers.append(crossover_N(N_grid, out))
    return dict(N_grid=N_grid, spread_grid=spread_grid,
                cost_dyadic=cost["dyadic"], cost_shared=cost["shared"],
                shared_wins=shared_wins, crossovers=crossovers)


# ----------------------------------------------------------------------
# (C, D) Bayesian model reduction: select the convention, and overshoot
# ----------------------------------------------------------------------

def bmr_delta_F(eta_q, prec_q, prec_prior, prec_reduced, eta_prior=0.0, eta_reduced=0.0):
    """Exact scalar Gaussian Bayesian model reduction. Change in log model
    evidence from replacing the full prior N(eta_prior, 1/prec_prior) with a
    reduced prior N(eta_reduced, 1/prec_reduced), given the full posterior
    N(eta_q, 1/prec_q):

        dF = 0.5 [ ln prec_q + ln prec_reduced - ln prec_prior - ln prec_s
                   + prec_s eta_s^2 - prec_q eta_q^2
                   - prec_reduced eta_reduced^2 + prec_prior eta_prior^2 ]

    with prec_s = prec_q + prec_reduced - prec_prior and
    eta_s = (prec_q eta_q + prec_reduced eta_reduced - prec_prior eta_prior)/prec_s.
    dF > 0 means the reduced model has higher evidence (prune toward it)."""
    prec_s = prec_q + prec_reduced - prec_prior
    eta_s = (prec_q * eta_q + prec_reduced * eta_reduced - prec_prior * eta_prior) / prec_s
    return 0.5 * (np.log(prec_q) + np.log(prec_reduced) - np.log(prec_prior) - np.log(prec_s)
                  + prec_s * eta_s ** 2 - prec_q * eta_q ** 2
                  - prec_reduced * eta_reduced ** 2 + prec_prior * eta_prior ** 2)


def run_bmr_episode(N, rng, params=None, T=160, burn_in=50,
                    reduce_precision=None, aggressiveness=1.0, collect_truth=True,
                    prune_threshold=None, precision_mult=None, assumed_spread=None):
    """Run the dyadic model, then at each post-burn round apply Bayesian model
    reduction to each partner's deviation belief: test pruning the deviation
    toward the convention (reduced prior tight at 0). Prune when dF > threshold.

    aggressiveness scales the reduced-prior precision (how hard reduction pushes
    toward the convention) and lowers the evidential bar to prune. The two roles
    can be controlled independently for the decomposition analysis:
      precision_mult : if set, scales the reduced-prior precision instead of
                       aggressiveness (so the reduced model can be tightened
                       while the threshold is held at the Bayesian value).
      prune_threshold: if set, used directly as the keep/prune boundary instead
                       of the aggressiveness-derived one (so the bar can be
                       lowered while the reduced-prior precision is held fixed).
    Returns the pruning rate, the stereotyping error (veridical squared error on
    wrongly-pruned, genuinely deviating partners), the false-pruning rate among
    genuinely distinctive partners, and the realized free energy.
    """
    p = params or DEFAULT_PARAMS
    ov = p["obs_var"]; exec_sd = p["exec_noise"]; spread = p["spread"]
    phi_d = p["offset_persistence"]; phi_g = p["conv_persistence"]
    conv_innov = p["conv_innov"]; K = p["attention_budget"]
    pv_g = p["pv_conv"]; pv_d = p["pv_dev"]; init_var = p["init_var"]
    ov_eff = ov + exec_sd ** 2
    # The agent's prior on deviations may misrepresent the true heterogeneity:
    # assumed_spread > spread means the agent believes people differ more than
    # they do (overestimated between-person heterogeneity), which loosens the
    # full-model prior and, via the Occam term (-ln prec_prior in dF), makes the
    # exact Bayesian criterion prune more readily.
    prior_spread = spread if assumed_spread is None else assumed_spread
    prec_prior = 1.0 / (prior_spread ** 2)                # deviation prior (agent's belief)
    if reduce_precision is None:
        reduce_precision = 50.0                            # tight prior at 0 (prune)
    pmult = precision_mult if precision_mult is not None else aggressiveness
    prec_reduced = reduce_precision * pmult
    thresh = prune_threshold if prune_threshold is not None else -(aggressiveness - 1.0) * 2.0

    g = 0.0; delta = rng.normal(0.0, spread, N)
    innov_d = spread * np.sqrt(1.0 - phi_d ** 2)
    cg = 0.0; vcg = init_var
    cd = np.zeros(N); vcd = np.full(N, init_var)
    ptr = 0

    n_prune = 0; n_partner = 0
    stereo_err = 0.0; n_stereo = 0
    n_distinct = 0; n_distinct_pruned = 0
    fe_sum = 0.0; nn = 0

    for t in range(T):
        g = phi_g * g + conv_innov * np.sqrt(1.0 - phi_g ** 2) * rng.normal()
        delta = phi_d * delta + innov_d * rng.normal(0.0, 1.0, N)
        actions = g + delta + rng.normal(0.0, exec_sd, N)
        others = np.arange(1, N)
        obs = actions[others] + rng.normal(0.0, np.sqrt(ov), N - 1)

        vcg_p = vcg + pv_g; cg_p = cg
        vcd_p = vcd + pv_d; cd_p = cd.copy()

        # convention update
        resid = obs - cd_p[others]
        prec = 1.0 / vcg_p + (N - 1) / ov_eff
        cg = (cg_p / vcg_p + np.sum(resid) / ov_eff) / prec; vcg = 1.0 / prec
        # refresh K deviations
        k = min(K, N - 1)
        sel = set(((ptr + np.arange(k)) % (N - 1)).tolist()); ptr = (ptr + k) % (N - 1)
        for pos in range(N - 1):
            j = others[pos]
            if pos in sel:
                od = obs[pos] - cg
                prec_d = 1.0 / vcd_p[j] + 1.0 / ov_eff
                cd[j] = (cd_p[j] / vcd_p[j] + od / ov_eff) / prec_d; vcd[j] = 1.0 / prec_d
            else:
                cd[j] = cd_p[j]; vcd[j] = vcd_p[j]

        if t >= burn_in:
            F_acc = 0.0
            for pos in range(N - 1):
                j = others[pos]
                prec_q = 1.0 / vcd[j]
                dF = bmr_delta_F(cd[j], prec_q, prec_prior, prec_reduced)
                prune = dF > thresh
                n_partner += 1
                distinct = collect_truth and abs(delta[j]) > spread
                if distinct:
                    n_distinct += 1
                if prune:
                    n_prune += 1
                    pred = cg                      # stereotyped: convention only
                    if distinct:
                        stereo_err += (g + delta[j] - pred) ** 2; n_stereo += 1
                        n_distinct_pruned += 1
                else:
                    pred = cg + cd[j]
                F_acc += accuracy_surprise(obs[pos], pred, vcg_p + (0.0 if prune else vcd_p[j]), ov_eff)
            fe_sum += F_acc; nn += 1

    nn = max(nn, 1)
    return dict(prune_rate=n_prune / max(n_partner, 1),
                stereotype_error=(stereo_err / n_stereo if n_stereo else 0.0),
                n_stereo=n_stereo,
                false_prune_distinct_rate=(n_distinct_pruned / n_distinct if n_distinct else 0.0),
                n_distinct=n_distinct,
                free_energy_acc=fe_sum / nn)


def run_bmr_vs_N(params=None, N_grid=None, n_seeds=40, aggressiveness=1.0):
    params = params or DEFAULT_PARAMS
    N_grid = N_grid or [3, 4, 5, 6, 8, 10, 12, 15]
    rows = []
    for N in N_grid:
        pr, se = [], []
        for s in range(n_seeds):
            r = run_bmr_episode(N, np.random.default_rng(13 * N + s), params,
                                aggressiveness=aggressiveness)
            pr.append(r["prune_rate"]); se.append(r["stereotype_error"])
        rows.append((N, float(np.mean(pr)), float(np.mean(se))))
    return rows


def run_overshoot(params=None, N=10, n_seeds=50, aggressiveness_grid=None):
    params = params or DEFAULT_PARAMS
    aggressiveness_grid = aggressiveness_grid or [0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0]
    rows = []
    for a in aggressiveness_grid:
        pr, se, fp = [], [], []
        for s in range(n_seeds):
            r = run_bmr_episode(N, np.random.default_rng(101 * s + 7), params, aggressiveness=a)
            pr.append(r["prune_rate"]); se.append(r["stereotype_error"])
            fp.append(r["false_prune_distinct_rate"])
        rows.append((a, float(np.mean(pr)), float(np.mean(se)), float(np.mean(fp))))
    return rows


if __name__ == "__main__":
    print("Simulation 3: shared conventions selected by model evidence\n")
    N_grid, out = run_vs_group_size(n_seeds=60)
    print(f"{'N':>3}  {'dyadic F':>9} ({'acc':>6}+{'cmp':>6})   {'shared F':>9} ({'acc':>6}+{'cmp':>6})  winner")
    for i, N in enumerate(N_grid):
        d = out["dyadic"]; s = out["shared"]
        win = "shared" if s["free_energy"][i] < d["free_energy"][i] else "dyadic"
        print(f"{N:3d}  {d['free_energy'][i]:9.3f} ({d['accuracy'][i]:6.3f}+{d['complexity'][i]:6.3f})   "
              f"{s['free_energy'][i]:9.3f} ({s['accuracy'][i]:6.3f}+{s['complexity'][i]:6.3f})  {win}")
    print(f"\n(A) sustained crossover at N = {crossover_N(N_grid, out)}")
    print(f"(B) crossover vs attention budget K: {run_threshold_vs_K(n_seeds=50)}")

    print("\n(C) Bayesian model reduction prunes deviations into the convention (rate rises with N):")
    print(f"    {'N':>3}  {'prune rate':>10}  {'stereotype err':>14}")
    for N, pr, se in run_bmr_vs_N(n_seeds=50):
        print(f"    {N:3d}  {pr:10.3f}  {se:14.3f}")

    print("\n(D) dark side: reduction aggressiveness trades efficiency for stereotyping (N=10):")
    print(f"    {'aggressiveness':>14}  {'prune rate':>10}  {'stereotype err':>14}")
    for a, pr, se in run_overshoot(n_seeds=60):
        print(f"    {a:14.2f}  {pr:10.3f}  {se:14.3f}")
