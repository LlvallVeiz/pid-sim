"""Step-response metrics.

Definitions (step from y0 to setpoint r, amplitude A = r - y0):
- rise time: time from 10% to 90% of A (linear interpolation).
- overshoot %: 100 * (y_peak - r) / A   (0 if y never exceeds r).
- settling time: last time |y - r| leaves the 2% band around r
  (band half-width 0.02*|A|); inf if never settled within the record.
- steady-state error: r - mean(y over the final 10% of samples).
- IAE: sum |r - y| * dt  (integral of absolute error).
"""
from __future__ import annotations

import math


def _crossing_time(t, y, level):
    """First time y crosses `level` upward, linearly interpolated."""
    for i in range(1, len(y)):
        if y[i - 1] < level <= y[i]:
            frac = (level - y[i - 1]) / (y[i] - y[i - 1])
            return t[i - 1] + frac * (t[i] - t[i - 1])
    return None


def step_metrics(t, y, setpoint, dt=None) -> dict:
    """Compute metrics for response y(t) tracking constant `setpoint`."""
    if len(t) < 2 or len(y) != len(t):
        raise ValueError("t and y must have equal length >= 2")
    if dt is None:
        dt = t[1] - t[0]
    y0 = y[0]
    amp = setpoint - y0
    if amp == 0:
        raise ValueError("setpoint must differ from initial output")

    t10 = _crossing_time(t, y, y0 + 0.10 * amp)
    t90 = _crossing_time(t, y, y0 + 0.90 * amp)
    rise = (t90 - t10) if (t10 is not None and t90 is not None) else math.inf

    peak = max(y) if amp > 0 else min(y)
    overshoot = max(0.0, 100.0 * (peak - setpoint) / amp)

    band = 0.02 * abs(amp)
    settling = 0.0
    settled = True
    for ti, yi in zip(t, y):
        if abs(yi - setpoint) > band:
            settling = ti
            settled = False
        else:
            settled = True
    if not settled:
        settling = math.inf

    n_tail = max(1, len(y) // 10)
    ess = setpoint - sum(y[-n_tail:]) / n_tail
    iae = sum(abs(setpoint - yi) for yi in y) * dt

    return {
        "rise_time": rise,
        "overshoot_pct": overshoot,
        "settling_time": settling,
        "steady_state_error": ess,
        "iae": iae,
        "peak": peak,
        "final_value": sum(y[-n_tail:]) / n_tail,
    }
