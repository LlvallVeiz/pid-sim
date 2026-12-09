"""Tests for pid-sim. Run: python3 -m unittest discover -s tests -v"""
import math
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from pid_sim import (PIDController, FirstOrderThermal, DCMotorSpeed,
                     ziegler_nichols, step_metrics, run_simulation, scenario)
from pid_sim.cli import main


class TestSteadyStateTheory(unittest.TestCase):
    def test_p_only_steady_state_error_matches_theory(self):
        # Unity feedback, plant DC gain K=1, P gain Kp:
        # y_ss = K*Kp/(1+K*Kp) * r  =>  ess = r/(1+K*Kp)
        r, kp, K = 1.0, 3.0, 1.0
        plant = FirstOrderThermal(tau=5.0, gain=K)
        ctrl = PIDController(kp=kp, ki=0.0, kd=0.0, dt=0.05)
        res = run_simulation(plant, ctrl, setpoint=r, duration=80.0, dt=0.05)
        m = step_metrics(res["t"], res["y"], r, dt=0.05)
        expected = r / (1.0 + K * kp)   # 0.25
        self.assertAlmostEqual(m["steady_state_error"], expected, delta=0.01)

    def test_integral_action_removes_offset(self):
        plant = FirstOrderThermal(tau=5.0, gain=1.0)
        ctrl = PIDController(kp=2.0, ki=0.5, kd=0.0, dt=0.05)
        res = run_simulation(plant, ctrl, setpoint=1.0, duration=80.0, dt=0.05)
        m = step_metrics(res["t"], res["y"], 1.0, dt=0.05)
        self.assertLess(abs(m["steady_state_error"]), 0.01)


class TestAntiWindup(unittest.TestCase):
    def _saturate(self, anti_windup):
        ctrl = PIDController(kp=1.0, ki=1.0, kd=0.0, dt=0.1,
                             u_min=0.0, u_max=1.0, anti_windup=anti_windup)
        for _ in range(1000):
            u = ctrl.update(100.0, 0.0)   # huge error, output saturated
        return ctrl, u

    def test_anti_windup_bounds_integral(self):
        ctrl, u = self._saturate(True)
        self.assertEqual(u, 1.0)
        # Integral term bounded by the output span (u_max - u_min = 1).
        self.assertLessEqual(abs(ctrl.integral_term), 1.0 + 1e-9)

    def test_without_anti_windup_integral_grows(self):
        ctrl, _ = self._saturate(False)
        self.assertGreater(abs(ctrl.integral_term), 100.0)

    def test_output_saturation_limits(self):
        ctrl = PIDController(kp=100.0, dt=0.1, u_min=-2.0, u_max=3.0)
        self.assertEqual(ctrl.update(10.0, 0.0), 3.0)
        self.assertEqual(ctrl.update(-10.0, 0.0), -2.0)


class TestTuning(unittest.TestCase):
    def test_ziegler_nichols_pid_known_case(self):
        g = ziegler_nichols(ku=4.0, tu=2.0, kind="pid")
        self.assertAlmostEqual(g["kp"], 2.4)    # 0.6*4
        self.assertAlmostEqual(g["ti"], 1.0)    # 0.5*2
        self.assertAlmostEqual(g["td"], 0.25)   # 0.125*2
        self.assertAlmostEqual(g["ki"], 2.4)    # Kp/Ti
        self.assertAlmostEqual(g["kd"], 0.6)    # Kp*Td

    def test_ziegler_nichols_p_and_pi(self):
        self.assertAlmostEqual(ziegler_nichols(4, 2, "p")["kp"], 2.0)
        pi = ziegler_nichols(4, 2, "pi")
        self.assertAlmostEqual(pi["kp"], 1.8)
        self.assertAlmostEqual(pi["ki"], 1.8 / (2 / 1.2))

    def test_ziegler_nichols_rejects_bad_input(self):
        with self.assertRaises(ValueError):
            ziegler_nichols(0, 2)


class TestMetrics(unittest.TestCase):
    def test_overshoot_known_case(self):
        t = [0.0, 1.0, 2.0, 3.0, 4.0]
        y = [0.0, 0.5, 1.2, 1.0, 1.0]   # peak 1.2 vs setpoint 1.0 -> 20%
        m = step_metrics(t, y, 1.0, dt=1.0)
        self.assertAlmostEqual(m["overshoot_pct"], 20.0)

    def test_iae_known_case(self):
        t = [0.0, 1.0, 2.0]
        y = [0.0, 0.5, 1.0]             # |e| = 1, 0.5, 0 -> IAE = 1.5*dt
        m = step_metrics(t, y, 1.0, dt=1.0)
        self.assertAlmostEqual(m["iae"], 1.5)


class TestFormsAndPlants(unittest.TestCase):
    def test_incremental_matches_positional_pi(self):
        results = {}
        for form in ("positional", "incremental"):
            plant = FirstOrderThermal(tau=5.0, gain=1.0)
            ctrl = PIDController(kp=2.0, ki=0.4, kd=0.0, dt=0.05, form=form)
            results[form] = run_simulation(plant, ctrl, setpoint=1.0,
                                           duration=40.0, dt=0.05)["y"]
        for a, b in zip(results["positional"], results["incremental"]):
            self.assertAlmostEqual(a, b, delta=0.02)

    def test_derivative_on_measurement_no_kick(self):
        # Setpoint step with unchanged measurement must not spike u
        # through the derivative term: D depends on y only.
        ctrl = PIDController(kp=0.0, ki=0.0, kd=10.0, dt=0.1)
        ctrl.update(0.0, 0.0)
        u = ctrl.update(5.0, 0.0)       # r steps, y unchanged
        self.assertEqual(u, 0.0)

    def test_thermal_exact_discretisation(self):
        # After one tau with u=1 (K=1): y = 1 - exp(-1) = 0.6321
        plant = FirstOrderThermal(tau=10.0, gain=1.0)
        y = plant.step(1.0, dt=10.0)
        self.assertAlmostEqual(y, 1.0 - math.exp(-1.0), places=9)

    def test_motor_steady_state_gain(self):
        motor = DCMotorSpeed()
        for _ in range(2000):
            w = motor.step(10.0, dt=0.01)
        self.assertAlmostEqual(w, 10.0 * motor.dc_gain, delta=1.0)


class TestScenarios(unittest.TestCase):
    def test_seeded_noise_determinism(self):
        a = scenario("noise", seed=7)
        b = scenario("noise", seed=7)
        c = scenario("noise", seed=8)
        self.assertEqual(a["y_meas"], b["y_meas"])
        self.assertNotEqual(a["y_meas"], c["y_meas"])

    def test_setpoint_change_tracks_new_setpoint(self):
        res = scenario("setpoint-change", duration=80.0)
        self.assertAlmostEqual(res["y"][-1], 2.0, delta=0.05)

    def test_disturbance_rejected_by_integral(self):
        res = scenario("disturbance", duration=80.0)
        self.assertAlmostEqual(res["y"][-1], 1.0, delta=0.05)


class TestCLI(unittest.TestCase):
    def test_cli_simulate_smoke(self):
        self.assertEqual(main(["simulate", "--plant", "thermal",
                               "--kp", "2", "--ki", "0.3",
                               "--duration", "20"]), 0)

    def test_cli_tune_smoke(self):
        self.assertEqual(main(["tune", "--ku", "4", "--tu", "2"]), 0)

    def test_cli_compare_smoke(self):
        self.assertEqual(main(["compare", "--duration", "20"]), 0)


if __name__ == "__main__":
    unittest.main()
