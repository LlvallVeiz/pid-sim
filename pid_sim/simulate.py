"""Closed-loop simulation runner and scenarios.

Loop order per sample k: read plant output y_k, add optional seeded
measurement noise, compute u_k = PID(r_k, y_meas_k), advance plant.
"""
from __future__ import annotations

import random

from .pid import PIDController
from .plants import make_plant


def run_simulation(plant, controller, setpoint=1.0, duration=60.0, dt=0.1,
                   setpoint_step=None, disturbance=0.0, disturbance_time=None,
                   noise_std=0.0, seed=None):
    """Run a closed-loop simulation.

    setpoint_step: optional (time, new_setpoint) mid-run setpoint change.
    disturbance: constant plant disturbance (offset for thermal,
        load torque for motor); if disturbance_time is given it is
        applied as a step at that time, otherwise from t=0.
    noise_std / seed: Gaussian measurement noise, reproducible by seed.

    Returns dict with lists t, y (true output), y_meas, u, r.
    """
    plant.reset()
    controller.reset()
    rng = random.Random(seed)
    n = int(round(duration / dt)) + 1
    t, y, y_meas, u, r = [], [], [], [], []
    r_now = float(setpoint)
    for k in range(n):
        tk = k * dt
        if setpoint_step is not None and tk >= setpoint_step[0]:
            r_now = float(setpoint_step[1])
        d = disturbance
        if disturbance_time is not None and tk < disturbance_time:
            d = 0.0
        y_true = plant.output
        noise = rng.gauss(0.0, noise_std) if noise_std > 0 else 0.0
        ym = y_true + noise
        uk = controller.update(r_now, ym)
        t.append(tk); y.append(y_true); y_meas.append(ym); u.append(uk); r.append(r_now)
        plant.step(uk, dt, disturbance=d)
    return {"t": t, "y": y, "y_meas": y_meas, "u": u, "r": r, "dt": dt}


def scenario(name: str, plant_name="thermal", kp=2.0, ki=0.3, kd=0.0,
             duration=60.0, dt=0.1, seed=42):
    """Named scenarios: 'step', 'setpoint-change', 'disturbance', 'noise'."""
    plant = make_plant(plant_name)
    ctrl = PIDController(kp=kp, ki=ki, kd=kd, dt=dt, u_min=-50.0, u_max=50.0)
    if name == "step":
        return run_simulation(plant, ctrl, setpoint=1.0, duration=duration, dt=dt)
    if name == "setpoint-change":
        return run_simulation(plant, ctrl, setpoint=1.0, duration=duration, dt=dt,
                              setpoint_step=(duration / 2, 2.0))
    if name == "disturbance":
        d = 0.02 if plant_name == "motor" else -0.3
        return run_simulation(plant, ctrl, setpoint=1.0, duration=duration, dt=dt,
                              disturbance=d, disturbance_time=duration / 2)
    if name == "noise":
        return run_simulation(plant, ctrl, setpoint=1.0, duration=duration, dt=dt,
                              noise_std=0.02, seed=seed)
    raise ValueError(f"unknown scenario {name!r}")
