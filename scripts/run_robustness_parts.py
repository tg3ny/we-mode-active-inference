"""
Part-based robustness runner. Each part writes results/_robust_<part>.json so the
full analysis can be produced in pieces and then combined with --combine.

Parts: sim1, sim2map, sim2sweeps, sim3map, sim3sweeps
"""
from __future__ import annotations
import os, sys, json, time, math, argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wemode_aif import robustness as rb

RD = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")


def jsonable(o):
    if isinstance(o, dict):
        return {k: jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, (np.floating, float)):
        f = float(o); return None if math.isnan(f) else f
    if isinstance(o, np.integer):
        return int(o)
    return o


PARTS = {
    "sim1":      lambda s: rb.sim1_robustness(n_seeds=s["s1"]),
    "sim2map":   lambda s: rb.sim2_robustness_map(n_seeds=s["s2"]),
    "sim2sweeps": lambda s: rb.sim2_robustness_sweeps(n_seeds=s["s2"]),
    "sim3map":   lambda s: rb.sim3_robustness_map(n_seeds=s["s3"]),
    "sim3sweeps": lambda s: rb.sim3_robustness_sweeps(n_seeds=s["s3"]),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=list(PARTS) + ["combine"], required=True)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    os.makedirs(RD, exist_ok=True)

    if args.part == "combine":
        out = {"sim1": load("sim1"),
               "sim2": {"twod": load("sim2map"), "sweeps": load("sim2sweeps")},
               "sim3": {"twod": load("sim3map"),
                        **{k: load("sim3sweeps")[k] for k in ("sweeps", "overshoot")}}}
        with open(os.path.join(RD, "robustness.json"), "w") as f:
            json.dump(out, f, indent=2)
        print("wrote results/robustness.json")
        return

    seeds = dict(s1=12, s2=12, s3=10) if args.quick else dict(s1=40, s2=48, s3=30)
    t0 = time.time()
    print(f"part={args.part} seeds={seeds}")
    res = PARTS[args.part](seeds)
    with open(os.path.join(RD, f"_robust_{args.part}.json"), "w") as f:
        json.dump(jsonable(res), f, indent=2)
    print(f"wrote results/_robust_{args.part}.json  ({time.time()-t0:.0f} s)")


def load(part):
    with open(os.path.join(RD, f"_robust_{part}.json")) as f:
        return json.load(f)


if __name__ == "__main__":
    main()
