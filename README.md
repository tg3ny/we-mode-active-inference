# wemode_aif: a computational formulation of three inferential operations of the we-mode

Reproducibility package for the manuscript *Toward Social AI: An Active Inference Account of Shared Social Cognition*.

The manuscript gives a computational account of three inferential operations that
can scaffold the we-mode: selectively attending to social information (social
orienting), calibrating how strongly to integrate a partner's beliefs (coupled
inference), and compressing person-by-person tracking into a shared group-level
representation (shared conventions). Each follows from a common free-energy
objective, implemented through three complementary operations (epistemic policy
selection, social precision control, and Bayesian model reduction), and the same
operation, miscalibrated, produces a corresponding failure mode (echo-chamber
over-coupling and stereotype-like assimilation). These are inferential
prerequisites of the we-mode, not a sufficient model of shared intentionality.
The operations are derived within supplied model spaces (a social channel,
candidate coupling strengths, dyadic versus shared representations); the
simulations address the computational organization of the hierarchy, not its
ontogenetic acquisition.

The work develops ideas from two related manuscripts, a unified theory of the
we-mode and a developmental roadmap for social AI, but is self-contained and
stands alone; see the manuscript for the full writeup, formal specification,
robustness analyses, and references.

## What is here

| Strategy | Module | What is derived |
|---|---|---|
| 1. Social orienting | `wemode_aif/sim1_social_orienting.py` | Orienting as epistemic action. With flat preferences, only information gain distinguishes attending to a partner from attending to one's own sensor, so the agent orients to whichever channel currently resolves the most uncertainty. The pragmatic-only ablation has no basis to prefer either channel and stays indifferent. |
| 2. Coupled inference | `wemode_aif/sim2_coupled_inference.py` | Coupling as a selected social precision. The interior optimum is scored by free energy, not swept by hand. The same selection over-couples when the generative model omits redundancy between sources, a minimal mechanism relevant to echo-chamber overconfidence. |
| 3. Shared conventions | `wemode_aif/sim3_shared_conventions.py` | The dyadic-to-shared crossover from variational free energy, balancing predictive accuracy and derived complexity, the convention selected by Bayesian model reduction, and stereotype-like assimilation as reduction overshoot. |

The engine is `wemode_aif/core.py`: a small, transparent active inference engine
for categorical partially observed Markov models (exact Bayesian beliefs, expected
free energy with an exact epistemic/pragmatic decomposition, softmax policy
selection), plus a closed-form Gaussian variational free energy helper for the
continuous simulations.

## Install and run

Requires Python 3.10 or newer, with `numpy` and `matplotlib` only.

The exact environment used to generate the archived results is recorded in
`requirements-lock.txt` and `VERSION`. The broad `requirements.txt` is kept for
usability; use the lock file to reproduce the archived numbers exactly.

Approximate runtimes (single core, recent laptop; hardware dependent): engine
and continuous-component validation a few seconds each, the main pipeline
(`run_all.py`) several minutes on a recent laptop and potentially longer on
constrained environments, and the full robustness suite roughly 10 to 20 minutes.
The main pipeline prints a line as each simulation starts, and Simulation 2 prints
incremental progress during its longer grid analyses, so a pause there is expected
rather than a stall.

```bash
pip install numpy matplotlib

# master script: validation + main results + figures + robustness + robustness figures
python3 scripts/reproduce_all.py            # full reproduction
python3 scripts/reproduce_all.py --quick     # coarse robustness seeds (fast check)
python3 scripts/reproduce_all.py --no-robustness   # main pipeline only
```

The individual stages can also be run on their own:

```bash
# 1a. validate the discrete engine against closed-form and Monte-Carlo checks
python3 tests/validate_core.py

# 1b. validate the continuous components (Gaussian inference, marginal
#     likelihood, Bayesian model reduction, and limiting cases)
python3 tests/validate_continuous.py

# 2. regenerate every main result (writes results/*.json)
python3 scripts/run_all.py

# 3. rebuild the three figures (300 dpi PNG and vector PDF)
python3 figures/make_figures.py

# 4. check regenerated headline values against the archived ones (within tolerance)
python3 tests/check_results.py
```

### Reproducibility and tolerances

All randomness is seeded, so on the recorded environment the regenerated results
match the archived `results/*.json` to within floating-point rounding. Across
platforms, BLAS versions, and numpy builds, small numerical differences are
expected; results should be read as numerically equivalent within tolerance, not
bit-for-bit identical. `tests/check_results.py` recomputes the headline values
and compares them to the archived files within explicit absolute tolerances, and
reports any drift. Figures are regenerated from the result files and should be
visually identical but are not guaranteed byte-identical across matplotlib
versions.

### Robustness analyses

Each headline result is re-run across variation in the parameters that were fixed
in the main report, using 2-D maps over the two parameters most likely to interact
and 1-D sweeps over the rest. This is a separate, heavier pass (a few minutes;
Simulation 2 dominates the runtime), kept out of `run_all.py` so the main pipeline
stays fast.

```bash
# full robustness analysis (writes results/robustness.json), ~10-12 min total
python3 scripts/run_robustness_parts.py --part sim1
python3 scripts/run_robustness_parts.py --part sim2map
python3 scripts/run_robustness_parts.py --part sim2sweeps
python3 scripts/run_robustness_parts.py --part sim3map
python3 scripts/run_robustness_parts.py --part sim3sweeps
python3 scripts/run_robustness_parts.py --part combine

# or the single-process runner (add --quick for a coarse, fast check)
python3 scripts/run_robustness.py

# build the three robustness figures (figR1, figR2, figR3)
python3 figures/make_robustness_figures.py
```

The parts runner exists because the full Simulation 2 map is the slow piece; each
part finishes in well under three minutes and writes its own file, and `--combine`
assembles `results/robustness.json`.

Each simulation module is also runnable on its own and prints its headline numbers:

```bash
python3 -m wemode_aif.sim1_social_orienting
python3 -m wemode_aif.sim2_coupled_inference
python3 -m wemode_aif.sim3_shared_conventions
```

## Reproducibility

All randomness is seeded. `scripts/run_all.py` is the single entry point that
regenerates the machine-readable results in `results/`, and `figures/make_figures.py`
builds the figures from those results, so the entire pipeline is reproducible from
scratch. The package contains no empirical human or animal data; every file under
`results/` is a machine-readable simulation output (JSON) generated by the code. Headline numbers (canonical parameters, fixed seeds):

- **Sim 1.** Reliance on the partner is 0.196 when the scene is clear and 0.958
  under occlusion; the pragmatic-only ablation is pinned at 0.500 and cannot
  orient. Full-agent tracking error (0.556) beats always-social (0.633) and
  self-only (1.117). Reliance rises monotonically (0.19 to 0.97) as the own sensor
  is degraded.
- **Sim 2.** Subjective free energy has an interior optimum at social precision
  κ = 0.6; selection converges on an expected κ of 0.67. The free-energy choice
  exceeds the veridical optimum (κ = 0.1), and the excess veridical surprise from
  over-coupling grows with redundancy, 2.17 to 4.41 nats.
- **Sim 3.** Sustained dyadic-to-shared crossover at N = 12; the crossover scales
  with the attention budget K (8, 12, 15 for K = 2, 3, 4) and with heterogeneity.
  Calibrated Bayesian model reduction is cautious but not error-free: at the
  calibrated criterion it still assimilates about 14% of genuinely distinctive
  partners (assimilation error 0.63). Overshoot raises stereotyping error
  monotonically (0.62 to 2.13) and, in the
  overshoot regime, with group size (1.05 to 2.37 across N = 3 to 15).

**Robustness (results/robustness.json).** The three headline results survive
parameter variation. Sim 1: the full agent beats both fixed policies across
partner-report noise, target drift, policy precision, and grid size, and the
pragmatic ablation stays at 0.500 throughout; the one exception is when the
partner's sensor uniformly dominates the agent's own (always-social then wins by
a hair). Sim 2: over-coupling is positive across the entire poor-sensor-variance
by redundancy map (1.37 to 4.58 nats) and across four further parameter sweeps.
Sim 3: the crossover rises with attention budget K and heterogeneity with a clean
phase boundary, persists across observation variance and staleness, and the
overshoot stereotyping error is monotone at every group size (N = 3, 6, 10, 15).

## License

MIT. See `LICENSE`. Self-contained (numpy and matplotlib only), matching the
conventions of the accompanying simulation repository.
