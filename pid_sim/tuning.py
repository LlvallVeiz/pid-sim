"""Ziegler-Nichols ultimate-gain tuning (classic table).

Given the ultimate gain Ku (gain at which the loop oscillates with
constant amplitude under P-only control) and ultimate period Tu [s]:

    Type   Kp        Ti        Td
    P      0.50*Ku   -         -
    PI     0.45*Ku   Tu/1.2    -
    PID    0.60*Ku   0.50*Tu   0.125*Tu

Parallel-form gains:  Ki = Kp/Ti,  Kd = Kp*Td.

Example: Ku=4, Tu=2 -> PID: Kp=2.4, Ti=1.0, Td=0.25,
Ki=2.4, Kd=0.6.
"""
from __future__ import annotations

_TABLE = {
    "p":   (0.50, None, None),
    "pi":  (0.45, 1.0 / 1.2, None),
    "pid": (0.60, 0.50, 0.125),
}


def ziegler_nichols(ku: float, tu: float, kind: str = "pid") -> dict:
    """Return {'kp','ki','kd','ti','td'} for the requested controller type."""
    if ku <= 0 or tu <= 0:
        raise ValueError("Ku and Tu must be > 0")
    kind = kind.lower()
    if kind not in _TABLE:
        raise ValueError("kind must be 'p', 'pi' or 'pid'")
    kp_f, ti_f, td_f = _TABLE[kind]
    kp = kp_f * ku
    ti = ti_f * tu if ti_f is not None else None
    td = td_f * tu if td_f is not None else None
    return {
        "kp": kp,
        "ki": kp / ti if ti else 0.0,
        "kd": kp * td if td else 0.0,
        "ti": ti,
        "td": td,
    }
