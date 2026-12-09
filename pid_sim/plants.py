"""Simulated discrete-time plants.

1) First-order thermal lag
--------------------------
Continuous model (temperature-like output y, heater input u)::

    tau * dy/dt + y = K * u + d          d = ambient / disturbance offset
    G(s) = K / (tau*s + 1)

Exact zero-order-hold discretisation with sample period dt::

    a     = exp(-dt / tau)
    y_{k+1} = a*y_k + (1 - a)*(K*u_k + d_k)

This is exact for piecewise-constant u and d, for any dt.

2) DC-motor speed
-----------------
Electrical and mechanical equations (armature voltage V = u)::

    L * di/dt     = V - R*i - Ke*omega      (back-EMF Ke*omega)
    J * domega/dt = Kt*i - b*omega - tau_load

State [omega, i]. Integrated with sub-stepped explicit Euler
(sub-step <= 1 ms) because the electrical time constant L/R is fast.
Steady-state speed gain (tau_load = 0)::

    omega_ss / V = Kt / (R*b + Kt*Ke)       [rad/s per volt]

Default parameters are those of a small 12 V hobby motor.
"""
from __future__ import annotations

import math


class FirstOrderThermal:
    """tau*dy/dt + y = K*u + d, exact ZOH discretisation."""

    def __init__(self, tau=10.0, gain=1.0, y0=0.0, ambient=0.0):
        if tau <= 0:
            raise ValueError("tau must be > 0")
        self.tau = float(tau)
        self.gain = float(gain)      # DC gain K
        self.ambient = float(ambient)
        self.y0 = float(y0)
        self.reset()

    def reset(self):
        self.y = self.y0

    @property
    def output(self) -> float:
        return self.y

    def step(self, u: float, dt: float, disturbance: float = 0.0) -> float:
        a = math.exp(-dt / self.tau)
        target = self.gain * u + self.ambient + disturbance
        self.y = a * self.y + (1.0 - a) * target
        return self.y


class DCMotorSpeed:
    """DC-motor angular speed; state [omega (rad/s), i (A)], input V."""

    def __init__(self, resistance=1.0, inductance=0.01, kt=0.05, ke=0.05,
                 inertia=0.001, friction=0.0001, omega0=0.0):
        self.R = float(resistance)   # ohm
        self.L = float(inductance)   # H
        self.Kt = float(kt)          # N*m/A
        self.Ke = float(ke)          # V/(rad/s)
        self.J = float(inertia)      # kg*m^2
        self.b = float(friction)     # N*m*s/rad
        self.omega0 = float(omega0)
        self.reset()

    def reset(self):
        self.omega = self.omega0
        self.current = 0.0

    @property
    def output(self) -> float:
        return self.omega

    @property
    def dc_gain(self) -> float:
        """Steady-state omega per volt with no load: Kt/(R*b + Kt*Ke)."""
        return self.Kt / (self.R * self.b + self.Kt * self.Ke)

    def step(self, u: float, dt: float, disturbance: float = 0.0) -> float:
        """Advance one sample; `disturbance` is load torque [N*m]."""
        n = max(1, math.ceil(dt / 0.001))   # sub-step <= 1 ms
        h = dt / n
        for _ in range(n):
            di = (u - self.R * self.current - self.Ke * self.omega) / self.L
            domega = (self.Kt * self.current - self.b * self.omega
                      - disturbance) / self.J
            self.current += di * h
            self.omega += domega * h
        return self.omega


PLANTS = {
    "thermal": FirstOrderThermal,
    "motor": DCMotorSpeed,
}


def make_plant(name: str):
    try:
        return PLANTS[name]()
    except KeyError:
        raise ValueError(f"unknown plant {name!r}; choose from {sorted(PLANTS)}")
