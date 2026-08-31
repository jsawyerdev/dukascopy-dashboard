# Copyright (c) 2026 James Sawyer. Licensed under the MIT License.

"""Gaussian HMM fitting, chronological splitting, and emission-based novelty scoring.

Regimes are treated as temporally persistent latent states (an HMM's transition
matrix captures that a bar's regime is usually the same as the previous bar's),
not as i.i.d. clusters -- the reason for choosing hmmlearn's GaussianHMM over a
plain KMeans/GMM.
"""

from __future__ import annotations

from typing import Protocol, cast

import numpy as np
from hmmlearn.hmm import GaussianHMM
from scipy.special import logsumexp
from scipy.stats import multivariate_normal
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


def chronological_split(
    X: np.ndarray, train_frac: float = 0.7
) -> tuple[np.ndarray, np.ndarray]:
    """Split in time order (never randomly): a random split would leak a
    persistent regime's later bars into training and its earlier bars into
    validation, making held-out likelihood meaningless."""
    n_train = int(len(X) * train_frac)
    return X[:n_train], X[n_train:]


N_EM_RESTARTS = 5


class StateGaussian(Protocol):
    def logpdf(self, x: np.ndarray) -> np.ndarray:
        """Return log density for each observation row."""


def fit_hmm(
    X_train_scaled: np.ndarray,
    n_states: int,
    covariance_type: str,
    seed: int = 0,
    n_iter: int = 200,
) -> GaussianHMM:
    """Fit with several EM restarts, keep the highest-training-likelihood one.

    EM only finds a local optimum, and with one restart per config the run
    -to-run winner among close configs was observed to flip on this
    project's own data even with a fixed random_state (which seeds only the
    initial guess, not which local optimum a single restart lands in).
    Restarting from several different initial guesses and keeping the best
    is the standard fix, not a workaround -- it also produces a genuinely
    better fit, not just a reproducible one.
    """
    best_model: GaussianHMM | None = None
    best_score = -np.inf
    # threadpool_limits controls OpenMP/OpenBLAS thread counts; on macOS,
    # NumPy is commonly built against Apple's Accelerate framework instead,
    # which this may or may not actually pin (unconfirmed on this machine).
    # Harmless either way, so it stays as a best-effort second guard -- the
    # restarts above are the confirmed, load-bearing fix for run-to-run
    # config selection flipping; do not rely on this alone for that.
    with threadpool_limits(limits=1):
        for restart in range(N_EM_RESTARTS):
            model = GaussianHMM(
                n_components=n_states,
                covariance_type=covariance_type,
                n_iter=n_iter,
                random_state=seed + restart,
            )
            model.fit(X_train_scaled)
            score = model.score(X_train_scaled)
            if score > best_score:
                best_model, best_score = model, score
    assert best_model is not None
    return best_model


def _state_gaussian(model: GaussianHMM, state: int) -> StateGaussian:
    mean = model.means_[state]
    cov_type = model.covariance_type
    if cov_type in ("full", "tied"):
        # hmmlearn stores "tied" as the same (n_features, n_features) matrix
        # broadcast across the leading state axis, so indexing by state works
        # for both.
        cov = model.covars_[state]
    elif cov_type == "diag":
        cov = np.diag(model.covars_[state])
    elif cov_type == "spherical":
        cov = np.eye(len(mean)) * model.covars_[state]
    else:
        raise ValueError(f"unsupported covariance_type: {cov_type}")
    return cast(
        StateGaussian,
        multivariate_normal(mean=mean, cov=cov, allow_singular=True),
    )


def _emission_log_density_matrix(
    model: GaussianHMM, X_scaled: np.ndarray
) -> np.ndarray:
    """(T, n_states) log-density of every row under EVERY state's Gaussian
    (not just the state it's eventually assigned) -- the input the forward
    algorithm needs."""
    return np.column_stack(
        [
            _state_gaussian(model, state).logpdf(X_scaled)
            for state in range(model.n_components)
        ]
    )


def filtered_state_probs(model: GaussianHMM, X_scaled: np.ndarray) -> np.ndarray:
    """Causal state posterior P(state_t | obs_1..t) via the scaled forward
    algorithm, shape (T, n_states).

    This is deliberately NOT model.predict()/predict_proba(): those run
    Viterbi/forward-backward, which use the WHOLE sequence including
    observations after t -- a "smoothed" decode. A live system deciding
    "what regime is this bar" cannot see bars that haven't happened yet, so
    measuring how fast a regime change is actually detectable requires the
    forward pass alone, which only ever conditions on obs_1..t.
    """
    log_emission = _emission_log_density_matrix(model, X_scaled)
    log_startprob = np.log(model.startprob_ + np.finfo(float).tiny)
    log_transmat = np.log(model.transmat_ + np.finfo(float).tiny)

    n_steps = len(X_scaled)
    log_alpha = np.empty_like(log_emission)
    log_alpha[0] = log_startprob + log_emission[0]
    log_alpha[0] -= logsumexp(log_alpha[0])
    for t in range(1, n_steps):
        log_alpha[t] = (
            logsumexp(log_alpha[t - 1][:, None] + log_transmat, axis=0)
            + log_emission[t]
        )
        log_alpha[t] -= logsumexp(log_alpha[t])
    return np.exp(log_alpha)


def emission_neg_log_density(
    model: GaussianHMM, X_scaled: np.ndarray, states: np.ndarray
) -> np.ndarray:
    """Negative log-density of each row under its assigned state's fitted
    Gaussian. High values mean "this bar looks unlike anything the model
    considers typical for the state it was nonetheless forced into" -- the
    novelty signal, calibrated against training data in fit_final()."""
    nld = np.empty(len(X_scaled))
    for state in np.unique(states):
        mask = states == state
        nld[mask] = -_state_gaussian(model, state).logpdf(X_scaled[mask])
    return nld


class RegimeModel:
    """A fitted HMM plus its scaler and novelty threshold, calibrated on the
    training split only so held-out/live data can be honestly evaluated
    against it."""

    def __init__(
        self,
        model: GaussianHMM,
        scaler: StandardScaler,
        novelty_threshold: float,
        n_states: int,
    ) -> None:
        self.model = model
        self.scaler = scaler
        self.novelty_threshold = novelty_threshold
        self.n_states = n_states

    def predict(
        self, X: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return (smoothed_state, filtered_state, emission_neg_log_density,
        is_novel_candidate) per row. smoothed_state is the usual Viterbi
        decode (uses the whole sequence, past and future -- what a
        historical chart should show). filtered_state uses only
        observations up to and including that row (what a live system
        actually sees) -- the two agree at the last row by construction
        (there is no future there yet) and can lag behind each other
        earlier in the sequence; that lag is the real "how fast do we catch
        a move" answer.
        """
        X_scaled = self.scaler.transform(X)
        smoothed_states = self.model.predict(X_scaled)
        filtered_states = filtered_state_probs(self.model, X_scaled).argmax(axis=1)
        nld = emission_neg_log_density(self.model, X_scaled, smoothed_states)
        is_novel = nld > self.novelty_threshold
        return smoothed_states, filtered_states, nld, is_novel


def fit_final(
    X: np.ndarray,
    n_states: int,
    covariance_type: str,
    seed: int = 0,
    train_frac: float = 0.7,
    novelty_percentile: float = 99.0,
) -> RegimeModel:
    """Fit on the training split only; calibrate the novelty threshold from
    that same split's own residuals so it reflects what the model has
    actually seen, not the full (partly held-out) history."""
    X_train, _ = chronological_split(X, train_frac)
    scaler = StandardScaler().fit(X_train)
    X_train_scaled = scaler.transform(X_train)

    model = fit_hmm(X_train_scaled, n_states, covariance_type, seed=seed)
    train_states = model.predict(X_train_scaled)
    train_nld = emission_neg_log_density(model, X_train_scaled, train_states)
    novelty_threshold = float(np.percentile(train_nld, novelty_percentile))

    return RegimeModel(model, scaler, novelty_threshold, n_states)
