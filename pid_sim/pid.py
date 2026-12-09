"""Discrete-time PID controller.

Positional form (derivative on measurement)::

    e_k   = r_k - y_k
    I_k   = I_{k-1} + e_k * dt                    (conditional integration)
    D_k   = -(y_k - y_{k-1}) / dt                 (derivative on measurement)
    u_k   = Kp*e_k + Ki*I_k + Kd*D_k
    u_k   = clamp(u_k, u_min, u_max)

Derivative on *measurement* (not on error) avoids "derivative kick":
a step change in setpoint r does not produce a spike in u, because r
does not appear in D_k.

Incremental (velocity) form::

    du_k  = Kp*(e_k - e_{k-1}) + Ki*dt*e_k
            - (Kd/dt)*(y_k - 2*y_{k-1} + y_{k-2})
    u_k   = clamp(u_{k-1} + du_k, u_min, u_max)

Anti-windup: conditional integration (clamping). The integrator is
frozen while the output is saturated *and* the error would drive it
further into saturation. The integral state is additionally hard-clamped
so that ``|Ki * I|`` can never exceed the output span.
"""
from __future__ import annotations


def _clamp(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else hi if x > hi else x


class PIDController:
    """Discrete PID with saturation, anti-windup, and two output forms.

    Parameters
    ----------
    kp, ki, kd : proportional / integral / derivative gains
        (parallel form: u = Kp*e + Ki*int(e) + Kd*d(-y)/dt).
    dt : sample period [s]; must be > 0.
    u_min, u_max : output saturation limits.
    form : "positional" or "incremental".
    anti_windup : enable conditional integration + integral clamping.
    """

    def __init__(self, kp=1.0, ki=0.0, kd=0.0, dt=0.1,
                 u_min=-1e9, u_max=1e9, form="positional",
                 anti_windup=True):
        if dt <= 0:
            raise ValueError("dt must be > 0")
        if u_max <= u_min:
            raise ValueError("u_max must exceed u_min")
        if form not in ("positional", "incremental"):
            raise ValueError("form must be 'positional' or 'incremental'")
        self.kp, self.ki, self.kd = float(kp), float(ki), float(kd)
        self.dt = float(dt)
        self.u_min, self.u_max = float(u_min), float(u_max)
        self.form = form
        self.anti_windup = bool(anti_windup)
        self.reset()

    def reset(self):
        self.integral = 0.0        # I_k = sum(e * dt)
        self.prev_error = None
        self.prev_y = None
        self.prev_prev_y = None
        self.prev_u = 0.0
        self.last_u = 0.0

    @property
    def integral_term(self) -> float:
        """Ki * I — the integral contribution to the output."""
        return self.ki * self.integral

    def _clamp_integral(self):
        # Hard bound: the integral term alone may not exceed the output span.
        if self.ki != 0.0:
            span = self.u_max - self.u_min
            if span < 1e18:
                lim = span / abs(self.ki)
                self.integral = _clamp(self.integral, -lim, lim)

    def update(self, setpoint: float, measurement: float) -> float:
        """Compute the control output for one sample."""
        e = setpoint - measurement
        if self.form == "incremental":
            return self._update_incremental(e, measurement)
        return self._update_positional(e, measurement)

    def _update_positional(self, e, y):
        # Derivative on measurement (zero on the first sample).
        d_term = 0.0
        if self.prev_y is not None:
            d_term = -self.kd * (y - self.prev_y) / self.dt

        # Tentative integration.
        tentative = self.integral + e * self.dt
        u = self.kp * e + self.ki * tentative + d_term
        u_sat = _clamp(u, self.u_min, self.u_max)

        saturated = u_sat != u
        # Conditional integration: freeze the integrator when saturated
        # and the error pushes further into the same saturation.
        pushing_further = (u > self.u_max and e > 0) or (u < self.u_min and e < 0)
        if self.anti_windup and saturated and pushing_further:
            u = self.kp * e + self.ki * self.integral + d_term
            u_sat = _clamp(u, self.u_min, self.u_max)
        else:
            self.integral = tentative
            if self.anti_windup:
                self._clamp_integral()

        self.prev_error, self.prev_y = e, y
        self.prev_u = self.last_u = u_sat
        return u_sat

    def _update_incremental(self, e, y):
        # Zero initial conditions (e_{-1} = 0, u_{-1} = 0) make the
        # incremental form exactly equivalent to the positional form.
        e_prev = self.prev_error if self.prev_error is not None else 0.0
        # Second difference of measurement for the derivative increment.
        if self.prev_y is None or self.prev_prev_y is None:
            d2 = 0.0
        else:
            d2 = y - 2.0 * self.prev_y + self.prev_prev_y
        du = (self.kp * (e - e_prev)
              + self.ki * self.dt * e
              - (self.kd / self.dt) * d2)
        u = self.prev_u + du
        u_sat = _clamp(u, self.u_min, self.u_max)

        # Track an equivalent integral state for inspection / anti-windup.
        if not (self.anti_windup and u_sat != u
                and ((u > self.u_max and e > 0) or (u < self.u_min and e < 0))):
            self.integral += e * self.dt
            if self.anti_windup:
                self._clamp_integral()

        self.prev_prev_y = self.prev_y
        self.prev_y = y
        self.prev_error = e
        self.prev_u = self.last_u = u_sat
        return u_sat
