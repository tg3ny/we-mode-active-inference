"""
Run the full robustness analysis and write results/robustness.json.

Runtime is dominated by Simulation 2 (continuous filtering over a fine precision
grid at every cell of the map). Approximate wall time on a typical laptop is a
few minutes. Progress is printed per block.

Usage:
    python3 scripts/run_robustness.py            # full analysis
    python3 scripts/run_robustness.py --quick    # coarse seeds, for a fast check
"""
from __future__ import annotations
import os, sys, json, time, math, argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wemode_aif import robustness as rb

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")


def jsonable(o):
    if isinstance(o, dict):
        return {k: jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, (np.floating, float)):
        f = float(o)
        return None if math.isnan(f) else f
    if isinstance(o, (np.integer,)):
        return int(o)
    if o is None or isinstance(o, (str, int, bool)):
        return o
    return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="coarse seed counts for a fast check")
    args = ap.parse_args()

    if args.quick:
        seeds = dict(s1=12, s2=12, s3=10)
    else:
        seeds = dict(s1=40, s2=48, s3=30)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    t0 = time.time()

    print(f"Robustness analysis (seeds: {seeds})\n")
    print("Simulation 1: selective orienting under structural variation ...")
    r1 = rb.sim1_robustness(n_seeds=seeds["s1"])
    print(f"  done ({time.time()-t0:.0f} s elapsed)\n")

    print("Simulation 2: over-coupling under sensor-reliability x redundancy ...")
    r2 = rb.sim2_robustness(n_seeds=seeds["s2"])
    print(f"  done ({time.time()-t0:.0f} s elapsed)\n")

    print("Simulation 3: crossover under attention x heterogeneity, overshoot ...")
    r3 = rb.sim3_robustness(n_seeds=seeds["s3"])
    print(f"  done ({time.time()-t0:.0f} s elapsed)\n")

    out = {"seeds": seeds, "sim1": r1, "sim2": r2, "sim3": r3}
    path = os.path.join(RESULTS_DIR, "robustness.json")
    with open(path, "w") as f:
        json.dump(jsonable(out), f, indent=2)
    print(f"wrote {path}")
    print(f"total wall time: {time.time()-t0:.0f} s")


if __name__ == "__main__":
    main()
