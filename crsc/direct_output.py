"""Causal Kalman filtering of a frozen base-model output stream.

The hidden state is the production level itself and each already-issued base
forecast is treated as a noisy observation of that state.  No target label or
forecast residual is used by this control.  It is therefore a direct-output
filtering baseline, distinct from causal residual-state correction.
"""

from __future__ import annotations

import numpy as np


def causal_direct_output_kf(
    base_prediction: np.ndarray,
    q_over_r: float,
    *,
    observation_variance: float = 1.0,
    initial_variance_ratio: float = 1.0,
    return_diagnostics: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict[str, np.ndarray]]:
    """Filter base predictions online with a scalar random-walk KF.

    The normalized model is

    ``x_t = x_{t-1} + w_t`` and ``z_t = x_t + v_t``,

    where ``z_t`` is the frozen base prediction available at forecast issue
    time.  Only the dimensionless ratio ``Q/R`` is selected.  Fixing ``R=1``
    and ``P0/R=1`` removes the otherwise redundant covariance scale.

    The first state is initialized from the first base prediction, so the
    control does not receive an arbitrary zero-state penalty.
    """
    observation = np.asarray(base_prediction, dtype=float).reshape(-1)
    if not np.isfinite(observation).all():
        raise ValueError("base predictions must be finite")
    if not np.isfinite(q_over_r) or q_over_r < 0:
        raise ValueError("Q/R must be finite and non-negative")
    if not np.isfinite(observation_variance) or observation_variance <= 0:
        raise ValueError("observation variance must be finite and positive")
    if not np.isfinite(initial_variance_ratio) or initial_variance_ratio < 0:
        raise ValueError("initial variance ratio must be finite and non-negative")
    if observation.size == 0:
        empty = observation.copy()
        if return_diagnostics:
            return empty, {
                "innovation": empty.copy(),
                "innovation_covariance": empty.copy(),
                "kalman_gain": empty.copy(),
                "posterior_variance": empty.copy(),
            }
        return empty

    r = float(observation_variance)
    q = float(q_over_r) * r
    state = float(observation[0])
    covariance = float(initial_variance_ratio) * r
    filtered = np.empty_like(observation)
    filtered[0] = state
    innovation = np.full_like(observation, np.nan)
    innovation_covariance = np.full_like(observation, np.nan)
    gain_history = np.full_like(observation, np.nan)
    posterior_variance = np.full_like(observation, np.nan)
    posterior_variance[0] = covariance

    for index in range(1, len(observation)):
        predicted_state = state
        predicted_covariance = covariance + q
        covariance_of_innovation = predicted_covariance + r
        if covariance_of_innovation <= 0:
            raise ValueError("innovation covariance must be positive")
        current_innovation = observation[index] - predicted_state
        gain = predicted_covariance / covariance_of_innovation
        state = predicted_state + gain * current_innovation
        covariance = (1.0 - gain) * predicted_covariance
        filtered[index] = state
        innovation[index] = current_innovation
        innovation_covariance[index] = covariance_of_innovation
        gain_history[index] = gain
        posterior_variance[index] = covariance

    if return_diagnostics:
        return filtered, {
            "innovation": innovation,
            "innovation_covariance": innovation_covariance,
            "kalman_gain": gain_history,
            "posterior_variance": posterior_variance,
        }
    return filtered


__all__ = ["causal_direct_output_kf"]
