"""Milestone 3 tests: servo model, PID controller, closed-loop flight."""
import numpy as np
import pytest

from tvcsim.actuator import Servo
from tvcsim.config import load_config
from tvcsim.controller import PID
from tvcsim.sim import flight_metrics, run_closed_loop


def servo_cfg(**tvc):
    base = {"max_gimbal_deg": 5.0, "servo_rate_limit_degps": 100.0,
            "servo_delay_s": 0.02, "servo_deadband_deg": 0.1}
    base.update(tvc)
    return {"tvc": base}


def test_servo_delay_then_rate_limited_move():
    s = Servo(servo_cfg())
    s.command(0.0, np.radians(2.0))
    s.deliver_arrived(0.01)            # too early: still in flight
    assert s.angle_at(0.01) == 0.0
    assert s.next_arrival_s() == pytest.approx(0.02)
    s.deliver_arrived(0.02)            # arrives; starts moving at 100 deg/s
    assert np.degrees(s.angle_at(0.03)) == pytest.approx(1.0)   # 10 ms * 100 deg/s
    assert np.degrees(s.angle_at(0.05)) == pytest.approx(2.0)   # reached, stops
    assert np.degrees(s.angle_at(1.00)) == pytest.approx(2.0)


def test_servo_clips_to_max_angle():
    s = Servo(servo_cfg(servo_delay_s=0.0))
    s.command(0.0, np.radians(20.0))
    s.deliver_arrived(0.0)
    assert np.degrees(s.angle_at(1.0)) == pytest.approx(5.0)


def test_servo_deadband_ignores_tiny_changes():
    s = Servo(servo_cfg(servo_delay_s=0.0))
    s.command(0.0, np.radians(0.05))   # below the 0.1 deg deadband
    s.deliver_arrived(0.0)
    assert s.angle_at(1.0) == 0.0
    s.command(1.0, np.radians(0.15))   # above it
    s.deliver_arrived(1.0)
    assert np.degrees(s.angle_at(2.0)) == pytest.approx(0.15)


def pid_cfg(kp=1.0, ki=0.0, kd=0.0):
    return {"controller": {"kp": kp, "ki": ki, "kd": kd, "integral_limit_degs": 2.0},
            "tvc": {"max_gimbal_deg": 5.0}}


def test_pid_pushes_back_against_tilt():
    pid = PID(pid_cfg(kp=0.8, kd=0.1))
    # Tilted +2 deg and rotating +10 deg/s: command must be negative (turn back).
    cmd = pid.update(2.0, 10.0, 0.01)
    assert cmd == pytest.approx(-0.8 * 2.0 - 0.1 * 10.0)


def test_pid_saturates_and_anti_windup():
    pid = PID(pid_cfg(kp=10.0, ki=1.0))
    for _ in range(1000):
        cmd = pid.update(3.0, 0.0, 0.01)  # big constant error for 10 s
    assert cmd == -5.0                     # clipped to the gimbal limit
    assert abs(pid.integral_degs) <= 2.0   # integral clamped, not 30 deg*s


@pytest.fixture(scope="module")
def cfg():
    return load_config()


def test_starts_vertical_stays_vertical(cfg):
    res = run_closed_loop(cfg, theta0_deg=0.0, stop_after_burnout_s=0.2)
    assert np.max(np.abs(res["theta_deg"])) < 1e-9
    assert np.max(np.abs(res["servo_deg"])) < 1e-9


def test_recovers_from_initial_tilt(cfg):
    res = run_closed_loop(cfg, theta0_deg=3.0, stop_after_burnout_s=0.2)
    m = flight_metrics(res)
    assert m["settling_time_s"] < 1.0          # back within 1 deg in under a second
    after = res["t_s"] > 1.0
    assert np.max(np.abs(res["theta_deg"][after & (res["t_s"] < 3.4)])) < 0.5
    # Ideal gyro: the integrated estimate tracks the truth closely.
    assert np.max(np.abs(res["theta_est_deg"] - res["theta_deg"])) < 0.05
    # Actual servo never exceeds the limit.
    assert np.max(np.abs(res["servo_deg"])) <= cfg["tvc"]["max_gimbal_deg"] + 1e-9
