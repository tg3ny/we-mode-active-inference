"""Reproducibility entry point: run all three active-inference simulations and
write machine-readable results to results/*.json. Deterministic given the seeds
inside each simulation module. Run from the package root:

    python3 scripts/run_all.py
"""
import os, sys, json
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wemode_aif import sim1_social_orienting as s1
from wemode_aif import sim2_coupled_inference as s2
from wemode_aif import sim3_shared_conventions as s3
from wemode_aif import robustness as rb

RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
os.makedirs(RESULTS, exist_ok=True)


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating, np.integer)):
        return float(x)
    return x


def dump(name, obj):
    path = os.path.join(RESULTS, name)
    with open(path, "w") as f:
        json.dump(jsonable(obj), f, indent=2)
    print("wrote", path)


def run_sim1():
    print("Simulation 1: social orienting ...")
    summary, example, agg = s1.experiment_timeseries(n_seeds=s1.CANON_SEEDS_TS)
    dose = s1.experiment_dose_response(n_seeds=s1.CANON_SEEDS_DOSE)
    # keep one example episode (the 'full' agent) for the time-series figure
    ex = {k: np.asarray(v).tolist() for k, v in example["full"].items()}
    mean = lambda c, k: float(np.mean(agg[c][k]))
    out = dict(
        conditions=list(summary.keys()),
        summary={c: {k: agg[c][k] for k in agg[c]} for c in agg},
        example_full=ex,
        dose_response=dose,
        # headline: scalar means (the reported numbers)
        headline=dict(
            full_qsoc_occ=mean("full", "qsoc_occ"),
            full_qsoc_clear=mean("full", "qsoc_clear"),
            pragmatic_qsoc_occ=mean("pragmatic", "qsoc_occ"),
            full_err=mean("full", "err"),
            social_only_err=mean("social_only", "err"),
            self_only_err=mean("self_only", "err"),
            n_seeds=s1.CANON_SEEDS_TS,
        ),
        # full per-seed arrays retained for variability/CIs
        headline_by_seed=dict(
            full_qsoc_occ=agg["full"]["qsoc_occ"],
            full_qsoc_clear=agg["full"]["qsoc_clear"],
            pragmatic_qsoc_occ=agg["pragmatic"]["qsoc_occ"],
            full_err=agg["full"]["err"],
            social_only_err=agg["social_only"]["err"],
            self_only_err=agg["self_only"]["err"],
        ),
    )
    dump("sim1_social_orienting.json", out)


def run_sim2():
    print("Simulation 2: coupled inference ...")
    grid, res = s2.run_sweep(n_seeds=150)
    sel = s2.run_selection(n_seeds=150)
    redun = s2.run_redundancy_analysis(n_seeds=120)
    cal = s2.run_calibration(n_seeds=120)
    dimspec = s2.run_dimension_specific(n_seeds=60)
    vfe = res["vfe"]["mean"]; vs = res["verid_surprise"]["mean"]
    out = dict(
        pi_grid=grid.tolist(),
        sweep=res,
        pi_freeenergy=float(grid[int(np.argmin(vfe))]),
        pi_veridical=float(grid[int(np.argmin(vs))]),
        selection=sel,
        redundancy_analysis=redun,
        calibration=cal,
        dimension_specific=dimspec,
    )
    dump("sim2_coupled_inference.json", out)


def run_sim3():
    print("Simulation 3: shared conventions ...")
    N_grid, out_fe = s3.run_vs_group_size(n_seeds=60)
    cross = s3.crossover_N(N_grid, out_fe)
    kdep = s3.run_threshold_vs_K(n_seeds=50)
    phase = s3.run_phase(n_seeds=24)
    bmr_calib = s3.run_bmr_vs_N(n_seeds=50, aggressiveness=1.0)
    bmr_overshoot_N = s3.run_bmr_vs_N(n_seeds=50, aggressiveness=2.5)
    overshoot = s3.run_overshoot(n_seeds=60)
    out = dict(
        N_grid=N_grid,
        free_energy=out_fe,
        crossover_N=cross,
        crossover_vs_K={str(k): v for k, v in kdep.items()},
        phase=dict(
            N_grid=phase["N_grid"], spread_grid=phase["spread_grid"],
            cost_dyadic=phase["cost_dyadic"], cost_shared=phase["cost_shared"],
            shared_wins=phase["shared_wins"].astype(int), crossovers=phase["crossovers"],
        ),
        bmr_calibrated=[dict(N=N, prune_rate=pr, stereotype_error=se) for N, pr, se in bmr_calib],
        bmr_overshoot_vs_N=[dict(N=N, prune_rate=pr, stereotype_error=se) for N, pr, se in bmr_overshoot_N],
        overshoot=[dict(aggressiveness=a, prune_rate=pr, stereotype_error=se, false_prune_distinct=fp) for a, pr, se, fp in overshoot],
    )
    dump("sim3_shared_conventions.json", out)


def run_sim3_extra():
    print("Simulation 3: aggressiveness decomposition and meaningful failures ...")
    dump("sim3_decomposition.json", rb.sim3_aggressiveness_decomposition(N=10, n_seeds=60))
    dump("sim3_meaningful_failure.json", rb.sim3_meaningful_failure(N=10, n_seeds=60))


if __name__ == "__main__":
    run_sim1()
    run_sim2()
    run_sim3()
    run_sim3_extra()
    print("\nall results written to", RESULTS)
