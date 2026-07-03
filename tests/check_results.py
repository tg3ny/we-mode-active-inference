#!/usr/bin/env python3
"""Check that the archived result files contain the headline values reported in
the manuscript, within explicit absolute tolerances.

This is a reproducibility guard, not a statistical test. Run it after
`scripts/run_all.py` (and the robustness scripts) to confirm that regenerated
results still match the values in the text and figures. It reads only the JSON
files in results/ and does not re-run the simulations, so it is fast.

Exit status is 0 if every headline value is within tolerance, 1 otherwise.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(HERE, "results")


def load(name):
    with open(os.path.join(RESULTS, name)) as f:
        return json.load(f)


def get(obj, path):
    cur = obj
    for key in path.split("/"):
        if key == "":
            continue
        if isinstance(cur, list):
            cur = cur[int(key)]
        else:
            cur = cur[key]
    return cur


def main():
    # (file, json path, expected value, absolute tolerance, label)
    checks = [
        # Simulation 1: social orienting
        ("sim1_social_orienting.json", "headline/full_qsoc_clear", 0.196, 0.03,
         "Sim1 partner reliance, scene clear"),
        ("sim1_social_orienting.json", "headline/full_qsoc_occ", 0.958, 0.03,
         "Sim1 partner reliance, occlusion"),
        ("sim1_social_orienting.json", "headline/pragmatic_qsoc_occ", 0.500, 0.02,
         "Sim1 pragmatic-ablation reliance (indifferent)"),
        ("sim1_social_orienting.json", "headline/full_err", 0.556, 0.03,
         "Sim1 full-agent tracking error"),
        ("sim1_social_orienting.json", "headline/social_only_err", 0.633, 0.03,
         "Sim1 always-social tracking error"),
        ("sim1_social_orienting.json", "headline/self_only_err", 1.117, 0.05,
         "Sim1 self-only tracking error"),
        # Simulation 2: coupled inference
        ("sim2_coupled_inference.json", "pi_freeenergy", 0.6, 1e-6,
         "Sim2 subjective evidence optimum (pi)"),
        ("sim2_coupled_inference.json", "pi_veridical", 0.1, 1e-6,
         "Sim2 target-accuracy optimum (pi)"),
        ("sim2_coupled_inference.json", "selection/expected_pi", 0.668, 0.03,
         "Sim2 expected selected precision"),
        ("sim2_coupled_inference.json", "redundancy_analysis/0/excess_verid_surprise",
         2.17, 0.10, "Sim2 excess target-based surprise at redundancy 0"),
        # Simulation 3: shared conventions
        ("sim3_shared_conventions.json", "crossover_N", 12, 1,
         "Sim3 dyadic-to-shared crossover N"),
        ("sim3_shared_conventions.json", "overshoot/-1/stereotype_error", 2.13, 0.20,
         "Sim3 stereotype error at high aggressiveness"),
        ("sim3_shared_conventions.json", "overshoot/-1/false_prune_distinct", 0.82, 0.08,
         "Sim3 false-pruning of distinctive partners at high aggressiveness"),
        # Simulation 3: aggressiveness decomposition (calibrated point)
        ("sim3_decomposition.json", "calibrated/stereo_error", 0.63, 0.08,
         "Sim3 calibrated stereotype error (alpha=1)"),
        ("sim3_decomposition.json", "calibrated/false_prune_distinct", 0.14, 0.05,
         "Sim3 calibrated false-pruning of distinctive partners"),
        ("sim3_decomposition.json", "precision_only/stereo_error/-1", 0.63, 0.08,
         "Sim3 precision-only endpoint (flat: threshold drives overshoot)"),
        ("sim3_decomposition.json", "threshold_only/stereo_error/-1", 2.13, 0.20,
         "Sim3 threshold-only endpoint (reproduces the full effect)"),
        ("sim2_coupled_inference.json", "calibration/1/coverage95", 0.66, 0.07,
         "Sim2 95% coverage at target optimum kappa=0.1"),
        ("sim2_coupled_inference.json", "calibration/2/coverage95", 0.53, 0.07,
         "Sim2 95% coverage at free-energy optimum kappa=0.6 (overconfidence)"),
        ("sim2_coupled_inference.json", "dimension_specific/excess_dimspec", 2.9, 0.6,
         "Sim2 over-coupling persists with dimension-specific precision"),
        ("sim3_meaningful_failure.json", "reduced_data/stereo_error/-1", 0.81, 0.15,
         "Sim3 sparse-data stereotyping at alpha=1"),
        ("sim3_meaningful_failure.json", "misbelieved_heterogeneity/false_prune_distinct/-1", 0.53, 0.10,
         "Sim3 over-estimated-heterogeneity false pruning at alpha=1"),
    ]

    cache = {}
    n_pass = 0
    failures = []
    for fname, path, expected, tol, label in checks:
        if fname not in cache:
            try:
                cache[fname] = load(fname)
            except FileNotFoundError:
                failures.append(f"MISSING  {fname} ({label}); run scripts/run_all.py first")
                continue
        try:
            value = get(cache[fname], path)
        except (KeyError, IndexError, TypeError):
            failures.append(f"NO KEY   {fname}:{path} ({label})")
            continue
        if abs(float(value) - float(expected)) <= tol:
            n_pass += 1
            print(f"  ok   {label}: {float(value):.4g} (expected {expected} +/- {tol})")
        else:
            failures.append(
                f"DRIFT    {label}: {float(value):.4g} vs expected {expected} +/- {tol}")

    print()
    if failures:
        for msg in failures:
            print("  " + msg)
        print(f"\n{n_pass} checks passed, {len(failures)} failed.")
        return 1
    print(f"All {n_pass} headline checks passed within tolerance.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
