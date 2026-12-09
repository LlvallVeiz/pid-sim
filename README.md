# pid-sim — PID Controller Simulator

A discrete-time PID controller simulator for embedded-style control loops,
written in Python (standard library + matplotlib). It simulates closed-loop
control of two plants, computes step-response metrics, and provides
Ziegler–Nichols tuning.

## What it does

- **PID controller** (`pid_sim/pid.py`)
  - Positional and incremental (velocity) forms — verified equivalent
    for PI control in the test suite.
  - Derivative on measurement (no derivative kick on setpoint steps).
  - Output saturation limits.
  - Anti-windup by conditional integration (clamping): the integrator
    freezes while the output is saturated and the error pushes further
    into saturation; the integral term is also hard-clamped to the
    output span.
- **Plants** (`pid_sim/plants.py`)
  - First-order thermal lag, exact zero-order-hold discretisation.
  - DC-motor speed, two-state electrical + mechanical model.
- **Tuning** (`pid_sim/tuning.py`) — classic Ziegler–Nichols ultimate-gain
  table (P / PI / PID) plus manual gains via CLI flags.
- **Metrics** (`pid_sim/metrics.py`) — rise time (10–90%), overshoot %,
  settling time (2% band), steady-state error, IAE.
- **Scenarios** (`pid_sim/simulate.py`) — setpoint step, mid-run setpoint
  change, load-disturbance step, seeded Gaussian measurement noise.
- **CLI** (`pid_sim/cli.py`) — `simulate`, `tune`, `compare`, `plot`
  (matplotlib PNG output).

## How to run

```bash
cd pid-sim
python3 -m pid_sim simulate --plant thermal --kp 2 --ki 0.3 --kd 1.5 --duration 80
python3 -m pid_sim tune --ku 4 --tu 2 --type pid
python3 -m pid_sim compare --kp 2 --ki 0.3 --kd 1.5 --duration 80
python3 -m pid_sim plot --kp 2 --ki 0.3 --kd 1.5 --duration 80 --out out/response.png
python3 -m pid_sim simulate --plant motor --kp 0.5 --ki 0.2 --kd 0.01 \
    --setpoint 100 --duration 10 --dt 0.01 --u-min 0 --u-max 12
```

Run the tests (stdlib `unittest`, no pytest needed):

```bash
python3 -m unittest discover -s tests -v
```

## Control math

### PID (parallel form, discrete time)

```
e_k = r_k - y_k
I_k = I_{k-1} + e_k * dt                       (conditional integration)
D_k = -(y_k - y_{k-1}) / dt                    (derivative on measurement)
u_k = clamp(Kp*e_k + Ki*I_k + Kd*D_k, u_min, u_max)
```

Incremental form:

```
du_k = Kp*(e_k - e_{k-1}) + Ki*dt*e_k - (Kd/dt)*(y_k - 2*y_{k-1} + y_{k-2})
u_k  = clamp(u_{k-1} + du_k, u_min, u_max)
```

Anti-windup (conditional integration): if `u_k` saturates and the error
has the sign that drives it further into saturation, the integral update
for that sample is discarded. Additionally `|Ki*I|` is clamped to the
output span `u_max - u_min`.

### Plants

Thermal lag (heater input `u`, disturbance/ambient offset `d`):

```
tau * dy/dt + y = K*u + d        G(s) = K / (tau*s + 1)
a = exp(-dt/tau)
y_{k+1} = a*y_k + (1 - a)*(K*u_k + d_k)     (exact ZOH discretisation)
```

Defaults: `tau = 10 s`, `K = 1`.

DC-motor speed (armature voltage `V = u`, load torque disturbance):

```
L * di/dt     = V - R*i - Ke*omega
J * domega/dt = Kt*i - b*omega - tau_load
```

Defaults (small 12 V motor): `R = 1 Ω`, `L = 0.01 H`, `Kt = 0.05 N·m/A`,
`Ke = 0.05 V/(rad/s)`, `J = 0.001 kg·m²`, `b = 0.0001 N·m·s/rad`.
Steady-state gain `omega_ss/V = Kt/(R*b + Kt*Ke) ≈ 19.2 (rad/s)/V`.
Integrated with sub-stepped Euler (sub-step ≤ 1 ms) because the
electrical time constant `L/R = 10 ms` is fast.

### Ziegler–Nichols (ultimate gain Ku, period Tu)

| Type | Kp      | Ti      | Td       |
|------|---------|---------|----------|
| P    | 0.50·Ku | —       | —        |
| PI   | 0.45·Ku | Tu/1.2  | —        |
| PID  | 0.60·Ku | 0.50·Tu | 0.125·Tu |

Parallel gains: `Ki = Kp/Ti`, `Kd = Kp·Td`.
Example: `Ku=4, Tu=2` → PID `Kp=2.4, Ti=1.0, Td=0.25, Ki=2.4, Kd=0.6`.

### Metrics

Rise time 10–90% of the step amplitude (interpolated crossings);
overshoot `100·(y_peak − r)/(r − y_0)` %; settling time = last exit from
the ±2% band around the setpoint; steady-state error = setpoint minus the
mean of the final 10% of samples; IAE = `Σ|r − y|·dt`.

## Example results

P-only on the thermal plant (`Kp=3`, `K=1`, setpoint 1) leaves exactly the
theoretical offset `ess = r/(1 + K·Kp) = 0.25`:

```
$ python3 -m pid_sim simulate --kp 3 --ki 0 --kd 0 --duration 80 --dt 0.05
  steady-state error : 0.25
  IAE                : 21.89
```

Adding integral action removes the offset (thermal, 80 s run):

```
$ python3 -m pid_sim compare --kp 2 --ki 0.3 --kd 1.5 --duration 80
ctrl      Kp     Ki     Kd     rise  overshoot%   settle       ess       IAE
P          2      0      0      inf           0      inf    0.3333     28.93
PI         2    0.3      0    7.852       3.784     26.4 9.138e-06     4.418
PID        2    0.3    1.5    8.239       5.702     30.4 1.375e-05     5.029
```

DC-motor speed loop to 100 rad/s (12 V saturation):

```
$ python3 -m pid_sim simulate --plant motor --kp 0.5 --ki 0.2 --kd 0.01 \
      --setpoint 100 --duration 10 --dt 0.01 --u-min 0 --u-max 12
  rise time (10-90%) : 0.2493 s
  overshoot          : 0 %
  settling (2% band) : 4.25 s
  steady-state error : 0.2896
  IAE                : 35.03
```

## Project structure

```
pid_sim/
  pid.py       PID controller (positional/incremental, anti-windup)
  plants.py    thermal lag + DC-motor plants
  tuning.py    Ziegler–Nichols table
  metrics.py   step-response metrics
  simulate.py  closed-loop runner + named scenarios
  cli.py       simulate / tune / compare / plot commands
tests/
  test_pid_sim.py   20 unittest tests (theory checks, anti-windup,
                    ZN known case, metric known cases, seeded-noise
                    determinism, CLI smoke tests)
```

Requirements: Python ≥ 3.9, matplotlib (only for the `plot` command).
