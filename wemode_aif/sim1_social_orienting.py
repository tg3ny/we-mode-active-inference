"""
Simulation 1 (active inference): SOCIAL ORIENTING AS EMERGENT EPISTEMIC ACTION.

In the minimal model, the social channel was *forced*: the infant always
received the caregiver's belief and only the precision-weighting adapted. Here
we remove that assumption. Attending to a partner is a CONTROL the agent
selects, and the agent's only objective is to minimize expected free energy.

Setup. A target occupies one of L discrete locations and drifts as a smoothed
random walk. Each step the agent chooses one observation channel:

    ATTEND_SELF   : sample its own sensor. Reliable normally; during occlusion
                    windows the self-likelihood is (near-)flat: uninformative.
    ATTEND_SOCIAL : sample a competent caregiver who reports the target sharply.

Preferences over observations are FLAT, so the pragmatic (goal) value of the
two channels is identical. The ONLY thing that distinguishes them is epistemic
value (expected information gain about the target). Therefore:

  * A full active-inference agent should choose ATTEND_SOCIAL exactly when the
    social channel's epistemic value exceeds the self channel's, i.e. when its
    own evidence is unreliable (occlusion). Social orienting, AND its timing,
    EMERGE from expected-free-energy minimization rather than being wired in.

  * A pragmatic-only agent (epistemic term ablated) has no reason to prefer
    either channel and cannot orient socially; it tracks poorly under occlusion.

This operationalizes the manuscript's claim that social orienting is an
intrinsic, uncertainty-reducing drive, and that the timing of social
scaffolding need not be hand-coded.
"""

from __future__ import annotations
import numpy as np
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wemode_aif.core import AIFAgent, _log, softmax, entropy_cols

# ----------------------------------------------------------------------
# generative-model construction
# ----------------------------------------------------------------------

def gaussian_likelihood(L, sigma, n_obs=None):
    """Likelihood A[o, s] over a 1-D line of L states (and n_obs obs bins),
    a discretized Gaussian channel: observing o when the target is at s.
    Large sigma -> (near-)flat / uninformative."""
    n_obs = n_obs or L
    s = np.arange(L)[None, :]
    o = np.arange(n_obs)[:, None]
    A = np.exp(-(o - s) ** 2 / (2.0 * sigma ** 2))
    A = A / A.sum(axis=0, keepdims=True)
    return A


def drift_transition(L, sigma_drift):
    """Smoothed random-walk transition on a line with reflecting ends."""
    s = np.arange(L)[None, :]
    sp = np.arange(L)[:, None]
    B = np.exp(-(sp - s) ** 2 / (2.0 * sigma_drift ** 2))
    B = B / B.sum(axis=0, keepdims=True)
    return B


DEFAULT = dict(
    L=15,                 # number of target locations
    sigma_self=0.8,       # own-sensor std (bins) when clear: BETTER than social,
                          #   so a clear-sighted agent prefers its own sensor
    sigma_self_occ=60.0,  # own-sensor std during occlusion (near-flat)
    sigma_social=1.1,     # caregiver report std (competent, but not as sharp as
                          #   the infant's own clear view)
    sigma_drift=1.1,      # target drift std per step
    gamma=6.0,
)

OCCLUSIONS = [(18, 33), (55, 70)]   # windows where the infant's sensor degrades

# Canonical seed counts: used by BOTH the standalone __main__ below and the
# reproducibility pipeline (scripts/run_all.py), so they report the same numbers.
CANON_SEEDS_TS = 60     # time-series experiment
CANON_SEEDS_DOSE = 40   # dose-response experiment


def build_agent(p, occluded, use_info_gain=True):
    """Construct an active-sensing agent for the current occlusion status.

    Two controls = two observation channels (self, social). Transitions are the
    SAME target drift for both controls (attention does not move the target);
    the controls differ only in which likelihood is sampled.
    """
    L = p["L"]
    B_drift = drift_transition(L, p["sigma_drift"])
    B = np.stack([B_drift, B_drift], axis=2)          # control 0=self, 1=social
    sig_self = p["sigma_self_occ"] if occluded else p["sigma_self"]
    A_self = gaussian_likelihood(L, sig_self)
    A_social = gaussian_likelihood(L, p["sigma_social"])
    # action-conditioned sensing: control 0 -> self channel, 1 -> social channel
    A_by_control = [[A_self], [A_social]]
    C = [np.zeros(L)]                                  # FLAT preferences
    D = np.ones(L) / L
    agent = AIFAgent(A=[A_self], B=B, C=C, D=D,
                     policies=[(0,), (1,)], gamma=p["gamma"],
                     use_info_gain=use_info_gain, A_by_control=A_by_control)
    return agent, A_self, A_social


# ----------------------------------------------------------------------
# one online episode
# ----------------------------------------------------------------------

def run_episode(p, rng, occlusions, use_info_gain=True, force_channel=None):
    """Run an online tracking episode.

    force_channel : None (agent chooses), 0 (always self), 1 (always social).
    Returns per-step records.
    """
    L = p["L"]
    T = max(b for _, b in occlusions) + 20
    B_drift = drift_transition(L, p["sigma_drift"])

    # true target trajectory (a single random walk on the line)
    s_true = np.zeros(T, dtype=int)
    s_true[0] = L // 2
    for t in range(1, T):
        s_true[t] = int(np.clip(
            np.round(s_true[t - 1] + rng.normal(0, p["sigma_drift"])), 0, L - 1))

    occ = np.zeros(T, dtype=bool)
    for a, b in occlusions:
        occ[a:b] = True

    qs = np.ones(L) / L
    rec = {k: np.zeros(T) for k in
           ["err", "ent", "chose_social", "q_social", "epi_self", "epi_soc",
            "G_self", "G_soc"]}

    for t in range(T):
        agent, A_self, A_social = build_agent(p, occ[t], use_info_gain)
        agent.qs = qs.copy()                       # carry belief forward
        # one-step predictive prior already folded into qs at end of prev step
        q_pi, Gs, comps = agent.evaluate_policies()
        rec["epi_self"][t] = comps[0]["epistemic"]
        rec["epi_soc"][t] = comps[1]["epistemic"]
        rec["G_self"][t] = Gs[0]
        rec["G_soc"][t] = Gs[1]
        rec["q_social"][t] = float(q_pi[1])        # graded reliance on the partner

        if force_channel is None:
            # sample to be robust to exact ties (pragmatic agent is indifferent)
            u = int(rng.choice(2, p=np.clip([q_pi[0], q_pi[1]], 0, None) /
                               max(q_pi[0] + q_pi[1], 1e-12)))
        else:
            u = force_channel
        rec["chose_social"][t] = float(u == 1)

        # sample the observation from the TRUE process under the chosen channel
        A_obs = A_social if u == 1 else A_self
        o = int(rng.choice(L, p=A_obs[:, s_true[t]]))
        agent.infer_states([o], control=u)
        qs_post = agent.qs.copy()

        est = int(np.argmax(qs_post))
        rec["err"][t] = abs(est - s_true[t])
        rec["ent"][t] = float(-np.sum(qs_post * _log(qs_post)))

        # propagate belief one step (predictive prior for next t)
        qs = B_drift @ qs_post

    rec["occ"] = occ
    rec["s_true"] = s_true
    return rec


# ----------------------------------------------------------------------
# experiments
# ----------------------------------------------------------------------

def experiment_timeseries(p=None, n_seeds=60, occlusions=None, base_seed=0):
    """Compare four agents on identical worlds:
       full (chooses), pragmatic-only (chooses), forced-self, forced-social."""
    p = p or DEFAULT
    occlusions = occlusions or OCCLUSIONS
    conds = {
        "full":        dict(use_info_gain=True,  force_channel=None),
        "pragmatic":   dict(use_info_gain=False, force_channel=None),
        "self_only":   dict(use_info_gain=True,  force_channel=0),
        "social_only": dict(use_info_gain=True,  force_channel=1),
    }
    agg = {c: {k: [] for k in ["err", "ent", "social_frac",
                               "social_frac_occ", "social_frac_clear",
                               "qsoc_occ", "qsoc_clear"]}
           for c in conds}
    example = {}
    for s in range(n_seeds):
        for c, kw in conds.items():
            rng = np.random.default_rng(base_seed + s)
            rec = run_episode(p, rng, occlusions, **kw)
            occ = rec["occ"]
            agg[c]["err"].append(float(np.mean(rec["err"])))
            agg[c]["ent"].append(float(np.mean(rec["ent"])))
            agg[c]["social_frac"].append(float(np.mean(rec["chose_social"])))
            agg[c]["social_frac_occ"].append(float(np.mean(rec["chose_social"][occ])))
            agg[c]["social_frac_clear"].append(float(np.mean(rec["chose_social"][~occ])))
            agg[c]["qsoc_occ"].append(float(np.mean(rec["q_social"][occ])))
            agg[c]["qsoc_clear"].append(float(np.mean(rec["q_social"][~occ])))
            if s == 0:
                example[c] = rec
    summary = {c: {k: (float(np.mean(v)), float(np.std(v))) for k, v in d.items()}
               for c, d in agg.items()}
    return summary, example, agg


def experiment_dose_response(p=None, n_seeds=40, base_seed=100,
                             sigma_self_grid=(0.8, 1.5, 3, 6, 12, 25, 50)):
    """Vary the agent's own-sensor reliability (no occlusion windows; the whole
    episode runs at a fixed self-precision). Measure the fraction of social
    attention chosen by the full agent vs the pragmatic-only agent, and the
    mean epistemic-value advantage of the social channel. The full agent's
    social-attention fraction should rise monotonically as its own sensor
    worsens; the pragmatic-only agent should not respond."""
    p = dict(p or DEFAULT)
    out = {"sigma_self": list(sigma_self_grid),
           "full_social_frac": [], "prag_social_frac": [],
           "full_qsoc": [], "prag_qsoc": [], "epi_advantage": []}
    for sig in sigma_self_grid:
        pp = dict(p); pp["sigma_self"] = sig; pp["sigma_self_occ"] = sig
        full_fr, prag_fr, full_q, prag_q, epi_adv = [], [], [], [], []
        for s in range(n_seeds):
            rng = np.random.default_rng(base_seed + s)
            rec_f = run_episode(pp, rng, occlusions=[(0, 0)], use_info_gain=True)
            rng = np.random.default_rng(base_seed + s)
            rec_p = run_episode(pp, rng, occlusions=[(0, 0)], use_info_gain=False)
            full_fr.append(float(np.mean(rec_f["chose_social"])))
            prag_fr.append(float(np.mean(rec_p["chose_social"])))
            full_q.append(float(np.mean(rec_f["q_social"])))
            prag_q.append(float(np.mean(rec_p["q_social"])))
            epi_adv.append(float(np.mean(rec_f["epi_soc"] - rec_f["epi_self"])))
        out["full_social_frac"].append(float(np.mean(full_fr)))
        out["prag_social_frac"].append(float(np.mean(prag_fr)))
        out["full_qsoc"].append(float(np.mean(full_q)))
        out["prag_qsoc"].append(float(np.mean(prag_q)))
        out["epi_advantage"].append(float(np.mean(epi_adv)))
    return out


if __name__ == "__main__":
    summary, example, agg = experiment_timeseries(n_seeds=CANON_SEEDS_TS)
    print("Simulation 1: social orienting as emergent epistemic action\n")
    print(f"{'condition':12s}  {'err':>7s}  {'q_soc(occ)':>11s}  {'q_soc(clear)':>13s}  "
          f"{'chose_soc(occ)':>15s}")
    for c in ("full", "pragmatic", "self_only", "social_only"):
        e = summary[c]["err"][0]
        qo = summary[c]["qsoc_occ"][0]
        qc = summary[c]["qsoc_clear"][0]
        co = summary[c]["social_frac_occ"][0]
        print(f"{c:12s}  {e:7.3f}  {qo:11.3f}  {qc:13.3f}  {co*100:14.1f}%")
    print("\nDose-response (policy posterior for SOCIAL vs own-sensor noise):")
    dr = experiment_dose_response(n_seeds=CANON_SEEDS_DOSE)
    print(f"  {'sigma_self':>10s}  {'full q_soc':>10s}  {'prag q_soc':>10s}  {'epi_adv':>8s}")
    for i, sig in enumerate(dr["sigma_self"]):
        print(f"  {sig:10.1f}  {dr['full_qsoc'][i]:10.3f}  "
              f"{dr['prag_qsoc'][i]:10.3f}  {dr['epi_advantage'][i]:+8.3f}")
