"""Frozen action-state tracking-error metric (milestone 8.2.7.5, sec D).

E(k) = mean(||state[t+k] - action[t]||_2) for k in {1..5}
E_episode = min_k E(k); best_lag = argmin.

No circular alignment, interpolation or episode wrapping.
Episodes that cannot be assessed return status NOT_ASSESSED.
"""
import numpy as np

LAGS = (1, 2, 3, 4, 5)


def tracking_error(state, action):
    """Return dict with per-lag errors, min error, best lag, status."""
    state = np.asarray(state, dtype=np.float64)
    action = np.asarray(action, dtype=np.float64)
    if state.ndim != 2 or action.ndim != 2:
        return {"status": "NOT_ASSESSED",
                "reason": "state/action must be 2-D matrices"}
    if state.shape[1] != 2 or action.shape[1] != 2:
        return {"status": "NOT_ASSESSED",
                "reason": "expected 2-D state and action vectors"}
    if state.shape[0] != action.shape[0]:
        return {"status": "NOT_ASSESSED",
                "reason": "state/action row counts differ"}
    if state.shape[0] <= 5:
        return {"status": "NOT_ASSESSED",
                "reason": "episode too short (<=5 rows)"}
    if not np.isfinite(state).all() or not np.isfinite(action).all():
        return {"status": "NOT_ASSESSED",
                "reason": "non-finite values present"}
    errors = []
    for k in LAGS:
        e = float(np.linalg.norm(state[k:] - action[:-k],
                                axis=1).mean())
        errors.append(e)
    i = int(np.argmin(errors))
    return {
        "status": "ASSESSED",
        "lag_errors": {str(k): errors[k - 1] for k in LAGS},
        "e_episode": float(errors[i]),
        "best_lag": LAGS[i],
        "n_valid_rows": int(state.shape[0] - LAGS[i]),
    }


def episode_tracking_table(cols, spans):
    """cols: pydict of dataset columns; spans: {episode_index:(s,t)}.
    Returns {episode_index: tracking_error(...)}."""
    st = np.asarray(cols["observation.state"], dtype=np.float64)
    ac = np.asarray(cols["action"], dtype=np.float64)
    out = {}
    for e, (s, t) in sorted(spans.items()):
        out[e] = tracking_error(st[s:t], ac[s:t])
    return out
