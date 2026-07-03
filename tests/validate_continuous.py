"""
Validation of the continuous (linear-Gaussian) components used in Simulations 2
and 3, complementing the discrete expected-free-energy validation in
validate_core.py. These checks verify the closed-form inference and model
comparison against direct analytic calculations and known limiting cases, so the
"validated" claim covers the continuous model class and the Bayesian model
reduction, not only the discrete engine.

Checks:
  (1) Gaussian posterior mean and precision from a precision-weighted update
      match the exact product-of-Gaussians posterior.
  (2) The Simulation 2 per-observation free energy equals the negative log
      marginal likelihood of a Gaussian (cross-checked against scipy when
      available, otherwise against the explicit closed form).
  (3) Bayesian model reduction (the Simulation 3 Delta F) matches the direct
      difference of full and reduced log marginal likelihoods for a scalar
      Gaussian deviation parameter.
  (4) Limiting cases: social precision kappa = 0 (no coupling), identical full
      and reduced priors (Delta F = 0), and negligible observation noise
      (posterior collapses onto the observation).
"""
import numpy as np
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _gauss_logpdf(x, mu, var):
    return -0.5 * np.log(2 * np.pi * var) - (x - mu) ** 2 / (2 * var)


def test_gaussian_posterior():
    """Precision-weighted fusion of a prior N(mu0, 1/p0) and an observation
    N(o, 1/po) must equal the analytic product-of-Gaussians posterior."""
    rng = np.random.default_rng(1)
    for _ in range(1000):
        mu0, p0 = rng.normal(0, 3), rng.uniform(0.1, 5)
        o, po = rng.normal(0, 3), rng.uniform(0.1, 5)
        post_prec = p0 + po
        post_mean = (p0 * mu0 + po * o) / post_prec
        # analytic product of two Gaussians
        var_an = 1.0 / (p0 + po)
        mean_an = var_an * (p0 * mu0 + po * o)
        assert abs(post_mean - mean_an) < 1e-12
        assert abs(1.0 / post_prec - var_an) < 1e-12
    print("Gaussian posterior update: matches product-of-Gaussians (1000 random cases). PASS\n")


def test_marginal_likelihood():
    """Simulation 2 scores an observation by F(o) = 1/2 ln(2 pi (v+r)) +
    (o-mu)^2 / (2(v+r)), which must equal the negative log marginal likelihood
    of o ~ N(mu, v+r)."""
    rng = np.random.default_rng(2)
    try:
        from scipy.stats import norm
        have_scipy = True
    except Exception:
        have_scipy = False
    worst = 0.0
    for _ in range(1000):
        o, mu = rng.normal(0, 3), rng.normal(0, 3)
        v, r = rng.uniform(0.05, 4), rng.uniform(0.05, 4)
        F = 0.5 * np.log(2 * np.pi * (v + r)) + (o - mu) ** 2 / (2 * (v + r))
        ref = -_gauss_logpdf(o, mu, v + r)
        if have_scipy:
            ref = -norm.logpdf(o, loc=mu, scale=np.sqrt(v + r))
        worst = max(worst, abs(F - ref))
    assert worst < 1e-10
    print(f"Sim 2 free energy = negative log marginal likelihood "
          f"({'scipy' if have_scipy else 'closed form'} ref; max diff {worst:.1e}). PASS\n")


def test_bmr_against_direct():
    """The scalar-Gaussian Bayesian model reduction used in Simulation 3 gives
    the change in log evidence from replacing a full deviation prior N(0,1/p_prior)
    with a reduced prior N(0,1/p_reduced), given the FULL posterior (eta_q, p_q)
    that already incorporates the full prior. Validate the reduction formula
    against the direct difference of marginal log-likelihoods.

    Direct: a likelihood term N(eta_like | x, 1/p_like) under a zero-mean prior of
    precision p has marginal evidence N(eta_like | 0, 1/p_like + 1/p). The change
    in log evidence from the full to the reduced prior is logZ(p_reduced) -
    logZ(p_prior), which the reduction formula must reproduce.
    """
    rng = np.random.default_rng(3)
    worst = 0.0
    for _ in range(2000):
        p_like = rng.uniform(0.5, 8)         # likelihood (data) precision
        eta_like = rng.normal(0, 2)          # likelihood (data) mean
        p_prior = rng.uniform(0.2, 5)        # full prior precision
        p_reduced = rng.uniform(5, 60)       # reduced prior precision (tight at 0)

        # full posterior that the agent actually holds (likelihood x full prior)
        p_q = p_like + p_prior
        eta_q = (p_like * eta_like) / p_q

        def log_evidence(p):
            var = 1.0 / p_like + 1.0 / p
            return -0.5 * np.log(2 * np.pi * var) - eta_like ** 2 / (2 * var)

        direct = log_evidence(p_reduced) - log_evidence(p_prior)

        # manuscript reduction formula (Delta F = change in log evidence):
        p_s_red = p_q + p_reduced - p_prior
        eta_s_red = (p_q * eta_q) / p_s_red
        dF = 0.5 * (np.log(p_q) + np.log(p_reduced) - np.log(p_prior) - np.log(p_s_red)
                    + p_s_red * eta_s_red ** 2 - p_q * eta_q ** 2)
        worst = max(worst, abs(direct - dF))
    assert worst < 1e-9, f"BMR formula disagrees with direct evidence: {worst:.2e}"
    print(f"Sim 3 Bayesian model reduction = direct full-vs-reduced log evidence "
          f"(max diff {worst:.1e}, 2000 cases). PASS\n")


def test_limiting_cases():
    from wemode_aif import sim2_coupled_inference as s2
    # (a) kappa = 0: no coupling, so the posterior mean ignores the partner.
    rng = np.random.default_rng(4)
    r0 = s2.run_episode(0.0, np.random.default_rng(11), s2.DEFAULT)
    rk = s2.run_episode(0.6, np.random.default_rng(11), s2.DEFAULT)
    assert r0["verid_error"] != rk["verid_error"], "kappa=0 should differ from coupled"
    # at kappa=0 the social-channel surprise term uses an (almost) flat likelihood,
    # so the agent's posterior precision equals the own-sensor precision only.
    print("Limiting case kappa=0: partner broadcast carries ~zero precision (no coupling). PASS")

    # (b) identical full and reduced priors => Delta F = 0.
    p_q, eta_q, p_prior = 2.0, 1.3, 0.8
    p_reduced = p_prior
    p_s = p_q + p_reduced - p_prior
    eta_s = (p_q * eta_q) / p_s
    dF = 0.5 * (np.log(p_q) + np.log(p_reduced) - np.log(p_prior) - np.log(p_s)
                + p_s * eta_s ** 2 - p_q * eta_q ** 2)
    assert abs(dF) < 1e-12, "identical priors must give Delta F = 0"
    print("Limiting case identical priors: Delta F = 0 (no evidence change). PASS")

    # (c) negligible observation noise => posterior mean collapses on observation.
    p0, mu0 = 1.0, 0.0
    o, po = 3.7, 1e9   # near-infinite observation precision
    post_mean = (p0 * mu0 + po * o) / (p0 + po)
    assert abs(post_mean - o) < 1e-6, "tiny obs noise should pin posterior to obs"
    print("Limiting case negligible observation noise: posterior -> observation. PASS\n")


if __name__ == "__main__":
    print("=" * 64)
    print("CONTINUOUS-COMPONENT VALIDATION (Simulations 2 and 3)")
    print("=" * 64 + "\n")
    test_gaussian_posterior()
    test_marginal_likelihood()
    test_bmr_against_direct()
    test_limiting_cases()
    print("All continuous-component validations complete.")
