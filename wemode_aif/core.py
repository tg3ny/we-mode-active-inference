"""
Transparent discrete active-inference core (categorical POMDP agent).

This module implements a small, auditable active-inference agent over discrete
(categorical) hidden states and observations, in the standard formulation of
Friston et al. (2017), Da Costa et al. (2020) and the pymdp reference
(Heins et al. 2022). Every quantity is computed in closed form from the
generative model so the agent is fully inspectable, matching the transparency
philosophy of the accompanying minimal-model repository.

Generative model (single hidden-state factor, single observation modality
unless extended by composition):

    P(o, s_{1:T}, pi) = P(pi) prod_t P(o_t | s_t) P(s_t | s_{t-1}, pi)

with categorical parameters

    A : likelihood          P(o | s)         shape (n_obs, n_states)
    B : transitions         P(s' | s, u)     shape (n_states, n_states, n_controls)
    C : log-preferences     ln P(o)          shape (n_obs,)  (per time step)
    D : initial-state prior P(s_1)           shape (n_states,)

Perception (state estimation) is exact Bayesian filtering for this discrete
model (the variational posterior equals the exact posterior when the
approximate posterior is unconstrained categorical and observations are
discrete). Planning scores each policy pi (a sequence of controls) by its
expected free energy

    G(pi) = sum_tau [ ambiguity_tau + risk_tau ]

      ambiguity_tau = E_{Q(s_tau|pi)} [ H[ P(o | s_tau) ] ]        (expected likelihood entropy)
      risk_tau      = D_KL[ Q(o_tau | pi) || P(o) ]                (predicted vs preferred obs)

equivalently G = - (epistemic value) - (pragmatic value), with

      epistemic value = E[ D_KL[ Q(s_tau | o_tau, pi) || Q(s_tau | pi) ] ]   (info gain / salience)
      pragmatic value = E_{Q(o_tau|pi)} [ ln P(o_tau) ]                        (preference satisfaction)

The agent reports BOTH the ambiguity/risk and the epistemic/pragmatic
decompositions, because the social-orienting claim of the roadmap is precisely
that social attention carries high *epistemic value*.

Policy posterior:  Q(pi) = softmax( ln E(pi) - gamma * G(pi) ),
action = expected control under Q(pi) (or argmax). gamma is the policy
precision.

Author: built to extend the we-mode simulations (developmental roadmap for
social AI). MIT-licensed, same as the parent repository.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np

EPS = 1e-16


# ----------------------------------------------------------------------
# numerical helpers
# ----------------------------------------------------------------------

def _norm_cols(X):
    """Normalize each column of a 2D array to sum to 1 (a valid categorical)."""
    X = np.asarray(X, dtype=float)
    return X / np.clip(X.sum(axis=0, keepdims=True), EPS, None)


def _log(x):
    return np.log(np.clip(np.asarray(x, dtype=float), EPS, None))


def softmax(x, axis=-1):
    x = np.asarray(x, dtype=float)
    x = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(x)
    return e / np.clip(e.sum(axis=axis, keepdims=True), EPS, None)


def entropy_cols(A):
    """Per-column (per-state) entropy of a categorical likelihood, H[P(o|s)]."""
    A = np.asarray(A, dtype=float)
    return -np.sum(A * _log(A), axis=0)


# ----------------------------------------------------------------------
# the agent
# ----------------------------------------------------------------------

@dataclass
class AIFAgent:
    """A discrete active-inference agent with one hidden-state factor and one
    observation modality. Multi-modality observations are supported by passing
    a list of A matrices (one per modality) and a list of C vectors; the joint
    likelihood entropy and risk sum over modalities, which is exact when
    modalities are conditionally independent given the state.

    Parameters
    ----------
    A : np.ndarray or list[np.ndarray]
        Likelihood(s) P(o_m | s), each (n_obs_m, n_states).
    B : np.ndarray
        Transitions P(s' | s, u), (n_states, n_states, n_controls).
    C : np.ndarray or list[np.ndarray]
        Log-preference(s) over observations (per modality), each (n_obs_m,).
        Interpreted as ln P(o); need not be normalized.
    D : np.ndarray
        Initial state prior, (n_states,).
    policies : list[tuple[int, ...]] or None
        Each policy is a sequence of control indices of length `horizon`.
        If None, all length-`horizon` sequences over controls are enumerated.
    horizon : int
        Planning horizon (steps look-ahead) used to build default policies.
    gamma : float
        Policy precision (inverse temperature on -G).
    use_info_gain : bool
        If False, the epistemic (ambiguity) term is dropped from G, giving a
        purely pragmatic (reward-seeking) agent. Used for ablations.
    """

    A: object
    B: np.ndarray
    C: object
    D: np.ndarray
    policies: object = None
    horizon: int = 1
    gamma: float = 16.0
    use_info_gain: bool = True
    A_by_control: object = None   # optional: list over controls; each entry a
                                  # list of per-modality A matrices. Enables
                                  # ACTIVE SENSING (the action selects which
                                  # observation channel is sampled), which is
                                  # how social orienting is modelled: attending
                                  # to a partner is a control that changes the
                                  # observation likelihood, not the dynamics.

    # filled in post-init
    A_list: list = field(default_factory=list, init=False)
    C_list: list = field(default_factory=list, init=False)

    def __post_init__(self):
        self.A_list = [self._as_array(A) for A in self._aslist(self.A)]
        self.A_list = [_norm_cols(A) for A in self.A_list]
        self.C_list = [self._as_array(C).astype(float) for C in self._aslist(self.C)]
        self.B = np.asarray(self.B, dtype=float)
        # normalize transitions per (action) column block
        for u in range(self.B.shape[2]):
            self.B[:, :, u] = _norm_cols(self.B[:, :, u])
        self.D = _norm_cols(self.D.reshape(-1, 1)).ravel()
        self.n_states = self.A_list[0].shape[1]
        self.n_controls = self.B.shape[2]
        if self.A_by_control is not None:
            self.A_by_control = [
                [_norm_cols(self._as_array(A)) for A in self._aslist(Au)]
                for Au in self.A_by_control]
        if self.policies is None:
            self.policies = [tuple(p) for p in itertools.product(
                range(self.n_controls), repeat=self.horizon)]
        # preference distributions P(o) per modality (softmax of C)
        self.Pref = [softmax(C) for C in self.C_list]
        self.reset()

    def _A_for(self, u):
        """Likelihood list active under control u (action-conditioned sensing)."""
        if self.A_by_control is not None:
            return self.A_by_control[u]
        return self.A_list

    @staticmethod
    def _aslist(x):
        return x if isinstance(x, (list, tuple)) else [x]

    @staticmethod
    def _as_array(x):
        return np.asarray(x, dtype=float)

    # -- belief state -------------------------------------------------
    def reset(self):
        self.qs = self.D.copy()      # current posterior over states
        self.t = 0
        return self.qs

    # -- perception ---------------------------------------------------
    def infer_states(self, obs, control=None):
        """Exact Bayesian state update given observation(s).

        obs : int or list[int]   (one index per modality)
        control : int or None    if action-conditioned sensing is used, the
                  control whose likelihood generated this observation.
        Updates self.qs in place and returns it.
        """
        obs = self._aslist(obs)
        A_list = self._A_for(control) if control is not None else self.A_list
        # prior from previous posterior is handled by step(); here qs already
        # holds the predictive prior P(s_t | o_{<t}). Multiply by likelihood.
        ll = np.ones(self.n_states)
        for m, o in enumerate(obs):
            ll *= A_list[m][o, :]
        post = self.qs * ll
        self.qs = post / np.clip(post.sum(), EPS, None)
        return self.qs

    def predict(self, u):
        """Predictive prior after taking control u: P(s_{t+1}) = B[:,:,u] qs."""
        return self.B[:, :, u] @ self.qs

    # -- expected free energy of a policy -----------------------------
    def _G_policy(self, policy, qs0):
        """Expected free energy of one policy, rolled forward from qs0.

        Returns total G and its (ambiguity, risk, epistemic, pragmatic)
        components summed over the horizon.
        """
        qs = qs0.copy()
        amb_tot = risk_tot = epi_tot = prag_tot = 0.0
        for u in policy:
            qs = self.B[:, :, u] @ qs                       # predicted states Q(s_tau|pi)
            A_list = self._A_for(u)                          # action-conditioned sensing
            for m, A in enumerate(A_list):
                qo = A @ qs                                 # predicted obs Q(o_tau|pi)
                qo = qo / np.clip(qo.sum(), EPS, None)
                # ambiguity: expected entropy of the likelihood
                amb = float(entropy_cols(A) @ qs)
                # risk: KL(predicted obs || preferred obs)
                risk = float(np.sum(qo * (_log(qo) - _log(self.Pref[m]))))
                # epistemic value = expected info gain about states (salience)
                #   = H[Q(s|pi)] - E_{o}[ H[Q(s|o,pi)] ]
                Hs = float(-np.sum(qs * _log(qs)))
                joint = A * qs[None, :]                      # P(o,s) under predicted qs
                qo_safe = np.clip(qo, EPS, None)
                qs_given_o = joint / qo_safe[:, None]        # Q(s|o,pi) rows
                Hs_given_o = -np.sum(qs_given_o * _log(qs_given_o), axis=1)  # per obs
                exp_Hs_given_o = float(qo @ Hs_given_o)
                epistemic = Hs - exp_Hs_given_o
                # pragmatic value = E_q[o] . ln P(o)
                pragmatic = float(qo @ _log(self.Pref[m]))
                amb_tot += amb
                risk_tot += risk
                epi_tot += epistemic
                prag_tot += pragmatic
        # Canonical expected free energy via the exact identity
        #   G = ambiguity + risk = -(epistemic value + pragmatic value).
        # The pragmatic-only ablation drops the epistemic (salience) term,
        # leaving pure expected-utility planning G = -pragmatic. This is the
        # clean ablation: it removes the drive to resolve uncertainty about
        # hidden states without smuggling in the negative-entropy novelty bonus
        # that a bare 'risk' term carries under flat preferences.
        if self.use_info_gain:
            G = -(epi_tot + prag_tot)
        else:
            G = -prag_tot
        return G, dict(ambiguity=amb_tot, risk=risk_tot,
                       epistemic=epi_tot, pragmatic=prag_tot,
                       G_ambiguity_risk=amb_tot + risk_tot,
                       G_epistemic_pragmatic=-(epi_tot + prag_tot))

    def evaluate_policies(self, E=None):
        """Score every policy from the current belief. Returns policy posterior
        Q(pi), the G vector, and a list of component dicts.
        """
        qs0 = self.qs
        Gs = np.zeros(len(self.policies))
        comps = []
        for i, pi in enumerate(self.policies):
            G, c = self._G_policy(pi, qs0)
            Gs[i] = G
            comps.append(c)
        lnE = _log(E) if E is not None else 0.0
        q_pi = softmax(lnE - self.gamma * Gs)
        return q_pi, Gs, comps

    def act(self, E=None, mode="sample", rng=None):
        """Select a control for the *first* step. Returns (control, q_pi, Gs).

        mode : 'sample' draws from the marginal over first actions;
               'max' takes the most likely first action.
        """
        q_pi, Gs, comps = self.evaluate_policies(E=E)
        # marginal over the first control in each policy
        u_marg = np.zeros(self.n_controls)
        for i, pi in enumerate(self.policies):
            u_marg[pi[0]] += q_pi[i]
        u_marg = u_marg / np.clip(u_marg.sum(), EPS, None)
        if mode == "max":
            u = int(np.argmax(u_marg))
        else:
            rng = rng or np.random.default_rng()
            u = int(rng.choice(self.n_controls, p=u_marg))
        return u, dict(q_pi=q_pi, G=Gs, components=comps, u_marginal=u_marg)

    def step_state(self, u):
        """Advance the agent's predictive prior by control u (call after act,
        before observing). Sets qs to the one-step prediction."""
        self.qs = self.predict(u)
        self.t += 1
        return self.qs


# ----------------------------------------------------------------------
# free energy of the *past* (variational free energy) for model comparison
# ----------------------------------------------------------------------

def variational_free_energy(A_list, obs_seq, qs_seq, D, B_seq=None):
    """Negative log model evidence bound (variational free energy) accumulated
    over a sequence, in the accuracy - complexity form

        F = sum_t [ complexity_t - accuracy_t ]
        accuracy_t   = E_q[ ln P(o_t | s_t) ]
        complexity_t = D_KL[ Q(s_t) || P(s_t | s_{t-1}) ]   (prior from dynamics)

    Used by the convention/model-reduction analysis (Simulation 3) to compare
    a many-parameter (dyadic) model against a reduced (shared-convention) model
    on the same data. Lower F = higher model evidence.
    """
    F = 0.0
    prior = D
    for t, (obs, qs) in enumerate(zip(obs_seq, qs_seq)):
        obs = obs if isinstance(obs, (list, tuple)) else [obs]
        acc = 0.0
        for m, o in enumerate(obs):
            acc += float(qs @ _log(A_list[m][o, :]))
        comp = float(np.sum(qs * (_log(qs) - _log(prior))))
        F += comp - acc
        if B_seq is not None:
            prior = B_seq[t] @ qs
        else:
            prior = qs
    return F
