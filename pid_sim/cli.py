"""Command-line interface: simulate / tune / compare / plot."""
from __future__ import annotations

import argparse
import math
import os
import sys

from .metrics import step_metrics
from .pid import PIDController
from .plants import make_plant
from .simulate import run_simulation
from .tuning import ziegler_nichols


def _fmt(x):
    return "inf" if x == math.inf else f"{x:.4g}"


def _print_metrics(m):
    print(f"  rise time (10-90%) : {_fmt(m['rise_time'])} s")
    print(f"  overshoot          : {_fmt(m['overshoot_pct'])} %")
    print(f"  settling (2% band) : {_fmt(m['settling_time'])} s")
    print(f"  steady-state error : {_fmt(m['steady_state_error'])}")
    print(f"  IAE                : {_fmt(m['iae'])}")


def _add_common(p):
    p.add_argument("--plant", choices=["thermal", "motor"], default="thermal")
    p.add_argument("--kp", type=float, default=2.0)
    p.add_argument("--ki", type=float, default=0.3)
    p.add_argument("--kd", type=float, default=0.0)
    p.add_argument("--setpoint", type=float, default=1.0)
    p.add_argument("--duration", type=float, default=60.0)
    p.add_argument("--dt", type=float, default=0.1)
    p.add_argument("--u-min", type=float, default=-50.0)
    p.add_argument("--u-max", type=float, default=50.0)
    p.add_argument("--form", choices=["positional", "incremental"],
                   default="positional")
    p.add_argument("--noise", type=float, default=0.0, help="measurement noise std")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--disturbance", type=float, default=0.0)
    p.add_argument("--disturbance-time", type=float, default=None)


def _run(args, kp=None, ki=None, kd=None):
    plant = make_plant(args.plant)
    ctrl = PIDController(kp=args.kp if kp is None else kp,
                         ki=args.ki if ki is None else ki,
                         kd=args.kd if kd is None else kd,
                         dt=args.dt, u_min=args.u_min, u_max=args.u_max,
                         form=args.form)
    return run_simulation(plant, ctrl, setpoint=args.setpoint,
                          duration=args.duration, dt=args.dt,
                          disturbance=args.disturbance,
                          disturbance_time=args.disturbance_time,
                          noise_std=args.noise, seed=args.seed)


def cmd_simulate(args):
    res = _run(args)
    m = step_metrics(res["t"], res["y"], args.setpoint, dt=args.dt)
    print(f"plant={args.plant} Kp={args.kp} Ki={args.ki} Kd={args.kd} "
          f"setpoint={args.setpoint}")
    _print_metrics(m)
    return 0


def cmd_tune(args):
    g = ziegler_nichols(args.ku, args.tu, kind=args.type)
    print(f"Ziegler-Nichols {args.type.upper()} (Ku={args.ku}, Tu={args.tu})")
    print(f"  Kp = {g['kp']:.4g}")
    if g["ti"] is not None:
        print(f"  Ti = {g['ti']:.4g} s   Ki = {g['ki']:.4g}")
    if g["td"] is not None:
        print(f"  Td = {g['td']:.4g} s   Kd = {g['kd']:.4g}")
    return 0


def cmd_compare(args):
    rows = []
    for label, (kp, ki, kd) in {
        "P":   (args.kp, 0.0, 0.0),
        "PI":  (args.kp, args.ki, 0.0),
        "PID": (args.kp, args.ki, args.kd),
    }.items():
        res = _run(args, kp=kp, ki=ki, kd=kd)
        m = step_metrics(res["t"], res["y"], args.setpoint, dt=args.dt)
        rows.append((label, kp, ki, kd, m))
    print(f"{'ctrl':<5}{'Kp':>7}{'Ki':>7}{'Kd':>7}{'rise':>9}"
          f"{'overshoot%':>12}{'settle':>9}{'ess':>10}{'IAE':>10}")
    for label, kp, ki, kd, m in rows:
        print(f"{label:<5}{kp:>7.3g}{ki:>7.3g}{kd:>7.3g}"
              f"{_fmt(m['rise_time']):>9}{_fmt(m['overshoot_pct']):>12}"
              f"{_fmt(m['settling_time']):>9}{_fmt(m['steady_state_error']):>10}"
              f"{_fmt(m['iae']):>10}")
    return 0


def cmd_plot(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    res = _run(args)
    fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True, figsize=(8, 6))
    ax1.plot(res["t"], res["r"], "--", label="setpoint")
    ax1.plot(res["t"], res["y"], label="output y")
    ax1.set_ylabel("y"); ax1.legend(); ax1.grid(True, alpha=0.3)
    ax1.set_title(f"{args.plant} plant — Kp={args.kp} Ki={args.ki} Kd={args.kd}")
    ax2.plot(res["t"], res["u"], label="control u")
    ax2.set_ylabel("u"); ax2.set_xlabel("t [s]"); ax2.legend()
    ax2.grid(True, alpha=0.3)
    fig.tight_layout()
    out = args.out
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    fig.savefig(out, dpi=120)
    plt.close(fig)
    print(f"saved plot to {out}")
    return 0


def build_parser():
    p = argparse.ArgumentParser(prog="pid-sim",
                                description="PID controller simulator")
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("simulate", help="run one simulation, print metrics")
    _add_common(s); s.set_defaults(func=cmd_simulate)

    s = sub.add_parser("tune", help="Ziegler-Nichols gains from Ku, Tu")
    s.add_argument("--ku", type=float, required=True)
    s.add_argument("--tu", type=float, required=True)
    s.add_argument("--type", choices=["p", "pi", "pid"], default="pid")
    s.set_defaults(func=cmd_tune)

    s = sub.add_parser("compare", help="compare P vs PI vs PID metrics")
    _add_common(s); s.set_defaults(func=cmd_compare)

    s = sub.add_parser("plot", help="simulate and save a PNG response plot")
    _add_common(s)
    s.add_argument("--out", default="out/response.png")
    s.set_defaults(func=cmd_plot)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
