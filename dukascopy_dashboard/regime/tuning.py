# Copyright (c) 2026 James Sawyer. Licensed under the MIT License.

"""SMAC3-driven search over HMM state count and covariance type.

Objective is out-of-sample (chronological, not random-split) average
log-likelihood per bar, with a hard penalty for any configuration that
produces a near-empty state -- otherwise both "always pick the largest k"
(overfits, a state can end up owning a handful of bars) and "pick k=1"
(degenerate, no regime structure at all) are attractive local optima for a
plain held-out-likelihood objective.
"""

from __future__ import annotations

import logging
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from ConfigSpace import Categorical, Configuration, ConfigurationSpace, Integer
from sklearn.preprocessing import StandardScaler
from smac import HyperparameterOptimizationFacade, Scenario

from .model import chronological_split, fit_hmm

logger = logging.getLogger(__name__)

MIN_STATE_OCCUPANCY = 0.02
# Standard covariance-estimation stability rule of thumb: a d-dimensional
# covariance matrix needs several times as many samples as dimensions to be
# well-conditioned. Verified as load-bearing, not theoretical, on this
# project's own data: with ~900 training bars over 22 features, calling the
# exact same objective({"n_states": 2, "covariance_type": "full"}) twice in a
# row returned 10.50 and then 10.44 -- a small but real divergence from
# floating-point-order effects in EM, and other configs it explored have
# swung as high as 1e13-1e15. That is a near-singular per-state covariance
# reporting spuriously high held-out likelihood on a handful of
# near-collinear points, not a generalizing fit -- SMAC3 must not be allowed
# to pick it regardless of what score a given run happens to report.
MIN_SAMPLES_PER_DIM = 5
BAD_SCORE = 1.0e6


def _build_objective(
    X: np.ndarray, train_frac: float
) -> Callable[[Configuration, int], float]:
    X_train, X_val = chronological_split(X, train_frac)
    n_features = X_train.shape[1]
    scaler = StandardScaler().fit(X_train)
    X_train_scaled = scaler.transform(X_train)
    X_val_scaled = scaler.transform(X_val)

    def objective(config: Configuration, seed: int = 0) -> float:
        n_states = int(config["n_states"])
        covariance_type = str(config["covariance_type"])
        try:
            model = fit_hmm(X_train_scaled, n_states, covariance_type, seed=seed)
        except (ValueError, np.linalg.LinAlgError):
            return BAD_SCORE

        occupancy_counts = np.bincount(
            model.predict(X_train_scaled), minlength=n_states
        )
        occupancy_fraction = occupancy_counts / len(X_train_scaled)
        shortfall = MIN_STATE_OCCUPANCY - occupancy_fraction.min()
        if shortfall > 0:
            return BAD_SCORE + shortfall * BAD_SCORE

        # "full" needs every state's own sample count above the threshold;
        # "tied" pools one covariance across all states, so the training set
        # total is the relevant count instead.
        if (
            covariance_type == "full"
            and occupancy_counts.min() < MIN_SAMPLES_PER_DIM * n_features
        ):
            return BAD_SCORE
        if (
            covariance_type == "tied"
            and len(X_train_scaled) < MIN_SAMPLES_PER_DIM * n_features
        ):
            return BAD_SCORE

        try:
            val_log_likelihood = float(model.score(X_val_scaled)) / len(X_val_scaled)
        except (ValueError, np.linalg.LinAlgError):
            return BAD_SCORE
        return float(-val_log_likelihood)

    return objective


def search(
    X: np.ndarray,
    instrument: str,
    seed: int = 0,
    train_frac: float = 0.7,
    min_states: int = 2,
    max_states: int = 6,
) -> dict[str, Any]:
    """Return the best {"n_states": int, "covariance_type": str} found."""
    cs = ConfigurationSpace(seed=seed)
    cs.add(Integer("n_states", (min_states, max_states)))
    covariance_types = ["diag", "full", "tied"]
    cs.add(Categorical("covariance_type", covariance_types))

    # n_states range x 3 covariance types is a small, fully enumerable grid
    # (<=15 combinations at the defaults). Verified empirically (brute-forced
    # against this project's own data): SMAC3's default model-based sampler
    # does NOT reliably cover a space this small within a matching trial
    # budget -- its random-forest surrogate can repeatedly propose configs it
    # already tried and give up (ConfigurationSpaceExhaustedException) with
    # several combinations, including the true best, never evaluated. So the
    # full grid is injected directly into the initial design below,
    # guaranteeing every combination is actually evaluated; SMAC3 still owns
    # trial execution, the run history, and incumbent selection.
    all_configs = [
        Configuration(cs, values={"n_states": n, "covariance_type": cov})
        for n in range(min_states, max_states + 1)
        for cov in covariance_types
    ]
    # The trial budget must equal the grid size exactly: below it, the
    # initial design can't fit every config into the budget; above it, SMAC
    # tries to sample additional configs from an already-fully-enumerated
    # space and can hit ConfigurationSpaceExhaustedException, the exact
    # failure this grid injection exists to eliminate. There is deliberately
    # no caller-facing "how many trials" knob: every combination in the
    # grid always gets evaluated, no more and no fewer.
    n_trials = len(all_configs)

    objective = _build_objective(X, train_frac)
    # A fresh temp directory every call. Observed on this project's own data:
    # reusing a fixed output_directory across separate fit-from-scratch
    # invocations let an earlier run's result change a later, differently
    # -configured run's outcome despite overwrite=True -- confirmed by
    # diffing against a from-scratch run in an isolated directory, which
    # found the true best config the contaminated run had missed. The exact
    # mechanism inside SMAC3 wasn't independently confirmed (a second
    # review couldn't find a matching code path in the resume/overwrite
    # logic for the installed version), but every CLI invocation here always
    # refits from nothing, so there is no run to resume regardless of
    # mechanism -- not persisting removes the failure mode without
    # depending on knowing why it happened.
    with tempfile.TemporaryDirectory(prefix=f"smac-{instrument}-") as tmp_dir:
        scenario = Scenario(
            cs,
            deterministic=True,
            n_trials=n_trials,
            seed=seed,
            output_directory=Path(tmp_dir),
        )
        initial_design = HyperparameterOptimizationFacade.get_initial_design(
            scenario, additional_configs=all_configs, n_configs=0
        )
        facade = HyperparameterOptimizationFacade(
            scenario, objective, initial_design=initial_design, overwrite=True
        )
        best_config = facade.optimize()
    selected_config = best_config[0] if isinstance(best_config, list) else best_config
    best = {
        "n_states": selected_config["n_states"],
        "covariance_type": selected_config["covariance_type"],
    }
    logger.info("%s: SMAC3 selected %s", instrument, best)
    return best
