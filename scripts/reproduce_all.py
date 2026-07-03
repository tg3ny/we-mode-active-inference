"""
Master reproduction script. Runs the full pipeline end to end:

    1. engine validation
    2. main results            -> results/sim*.json
    3. main figures            -> figures/fig1..3
    4. robustness analyses     -> results/robustness.json
    5. robustness figures      -> figures/figR1..R3

Usage:
    python3 scripts/reproduce_all.py          # full reproduction
    python3 scripts/reproduce_all.py --quick   # coarse robustness seeds (fast check)
    python3 scripts/reproduce_all.py --no-robustness   # main results + figures only

Approximate wall time on a typical laptop: main pipeline about 3 minutes; the
robustness pass adds roughly 10 to 12 minutes (Simulation 2 dominates). Each stage
prints progress so a long run never appears stalled.
"""
from __future__ import annotations
import os, sys, time, argparse, subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def run(label, argv):
    print(f"\n=== {label} ===", flush=True)
    t0 = time.time()
    r = subprocess.run([sys.executable] + argv, cwd=ROOT)
    if r.returncode != 0:
        print(f"FAILED: {label} (exit {r.returncode})", flush=True)
        sys.exit(r.returncode)
    print(f"--- {label} done ({time.time()-t0:.0f} s) ---", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="coarse robustness seeds")
    ap.add_argument("--no-robustness", action="store_true", help="skip the robustness pass")
    args = ap.parse_args()

    t0 = time.time()
    run("1. engine validation", ["tests/validate_core.py"])
    run("2. continuous-component validation", ["tests/validate_continuous.py"])
    run("3. main results", ["scripts/run_all.py"])
    run("4. main figures", ["figures/make_figures.py"])

    if not args.no_robustness:
        rob = ["scripts/run_robustness.py"] + (["--quick"] if args.quick else [])
        run("4. robustness analyses", rob)
        run("5. robustness figures", ["figures/make_robustness_figures.py"])

    print(f"\nAll stages complete. Total wall time: {time.time()-t0:.0f} s")
    print("Results in results/, figures in figures/.")


if __name__ == "__main__":
    main()
