"""Milestone 5 tests: quaternions, 3D rigid body, two-axis gimbal, 3D closed loop."""
import numpy as np
import pytest

from tvcsim.config import deep_merge, load_config
from tvcsim.dynamics3d import (derivatives_3d, forces_3d, quat_from_axis_angle, quat_from_rotvec,
                               quat_mul, quat_to_matrix, tilt_angles_body)
from tvcsim.motor import load_eng
from tvcsim.sim import run_closed_loop
from tvcsim.sim3d import metrics_3d, run_3d


@pytest.fixture(scope="module")
def cfg():
    return load_config()


@pytest.fixture
def no_thrust_vacuum(tmp_path):
    p = tmp_path / "zero.eng"
    p.write_text("ZERO 18 70 0 0.0 0.0 TEST\n0.001 0.0\n")
    return load_config(overrides={"environment": {"air_density_kgpm3": 0.0},
                                  "motor": {"eng_file": str(p)}})


def test_quaternion_rotation_matches_2d_convention():
    """+theta about body y tilts the nose toward +x, exactly like the 2D sim's theta."""
    th = np.radians(10)
    R = quat_to_matrix(quat_from_axis_angle([0, 1, 0], th))
    assert R @ [0, 0, 1] == pytest.approx([np.sin(th), 0, np.cos(th)])
    assert tilt_angles_body(quat_from_axis_angle([0, 1, 0], th)) == pytest.approx((0.0, th))
    assert tilt_angles_body(quat_from_axis_angle([1, 0, 0], th)) == pytest.approx((th, 0.0))


def test_quaternion_composition():
    a = quat_from_axis_angle([0, 0, 1], 0.3)
    b = quat_from_rotvec(np.array([0, 0, 0.2]))
    assert quat_mul(a, b) == pytest.approx(quat_from_axis_angle([0, 0, 1], 0.5))


def test_gimbal_signs(cfg):
    """Positive gimbal about an axis -> positive torque about that axis."""
    motor = load_eng(cfg["motor"]["eng_file"])
    state = np.concatenate([[0, 0, 5.0], np.zeros(3), [1, 0, 0, 0], np.zeros(3)])
    d = np.radians(1.0)
    tx = forces_3d(0.5, state, cfg, motor, (d, 0.0), np.zeros(3))["torque_b"]
    ty = forces_3d(0.5, state, cfg, motor, (0.0, d), np.zeros(3))["torque_b"]
    assert tx[0] > 0 and abs(tx[1]) < 1e-12
    assert ty[1] > 0 and abs(ty[0]) < 1e-12


def test_torque_free_spin_conserves_angular_momentum(no_thrust_vacuum):
    """No thrust, no air: angular momentum in the WORLD frame must stay constant, even for
    a wobbling spin where the body rates change (Euler's equations at work)."""
    from scipy.integrate import solve_ivp
    from tvcsim.dynamics3d import inertia_tensor
    c = no_thrust_vacuum
    motor = load_eng(c["motor"]["eng_file"])
    y0 = np.concatenate([[0, 0, 500.0], np.zeros(3), [1, 0, 0, 0], [0.5, 0.0, 3.0]])
    sol = solve_ivp(lambda t, y: derivatives_3d(t, y, c, motor, (0.0, 0.0), np.zeros(3)),
                    (0, 3), y0, rtol=1e-10, atol=1e-12, max_step=0.002)
    _, I = inertia_tensor(c, motor, 1.0)
    L = [quat_to_matrix(y[6:10]) @ (I * y[10:13]) for y in sol.y.T]
    assert np.allclose(L, L[0], atol=1e-8)
    assert np.allclose(np.linalg.norm(sol.y[6:10], axis=0), 1.0, atol=1e-8)
    # and the body x rate really did change (so the test isn't trivial)
    assert np.ptp(sol.y[10]) > 0.1


def test_no_thrust_no_rotation_change_3d(no_thrust_vacuum):
    """Spinning only about one axis with no torque: the rate stays exactly the same."""
    motor = load_eng(no_thrust_vacuum["motor"]["eng_file"])
    y = np.concatenate([[0, 0, 500.0], [1, 2, 0], [1, 0, 0, 0], [0.4, 0, 0]])
    d = derivatives_3d(1.0, y, no_thrust_vacuum, motor, (0.05, 0.05), np.zeros(3))
    assert d[10:13] == pytest.approx([0, 0, 0], abs=1e-15)
    assert d[3:6] == pytest.approx([0, 0, -no_thrust_vacuum["environment"]["gravity_mps2"]])


def test_3d_reduces_to_2d_in_plane(cfg):
    """Everything in the x-z plane: 3D tilt about body y must match the 2D theta."""
    a = run_closed_loop(cfg, theta0_deg=3.0, stop_after_burnout_s=0.3)
    b = run_3d(cfg, tilt0_deg=(0.0, 3.0), stop_after_burnout_s=0.3)
    assert len(a["t_s"]) == len(b["t_s"])
    assert np.max(np.abs(a["theta_deg"] - b["tilt_y_deg"])) < 1e-3
    assert np.max(np.abs(a["x_m"] - b["x_m"])) < 1e-3
    assert np.max(np.abs(b["tilt_x_deg"])) == 0.0 and np.max(np.abs(b["y_m"])) == 0.0


def test_3d_reduces_to_2d_disturbed_in_plane(cfg):
    c = deep_merge(cfg, {"disturbances": {"wind_direction_deg": 0.0, "thrust_misalignment_direction_deg": 0.0},
                         "sensors": {"gyro_noise_std_degps": 0.0, "gyro_bias_degps": 0.0,
                                     "gyro_bias_instability_degps": 0.0}})
    a = run_closed_loop(c, stop_after_burnout_s=0.3, disturbances=True)
    b = run_3d(c, stop_after_burnout_s=0.3, disturbances=True)
    assert np.max(np.abs(a["theta_deg"] - b["tilt_y_deg"])) < 1e-3


def test_3d_vertical_stays_vertical_and_recovers_both_axes(cfg):
    r0 = run_3d(cfg, stop_after_burnout_s=0.1)
    assert np.max(r0["tilt_total_deg"]) < 1e-9
    r = run_3d(cfg, tilt0_deg=(2.0, 3.0), stop_after_burnout_s=0.1)
    late = (r["t_s"] > 1.0) & (r["t_s"] < 3.3)
    assert np.max(r["tilt_total_deg"][late]) < 0.6
    assert metrics_3d(r)["saturation_fraction"] == 0.0
    assert np.max(np.abs(r["omega_degps"][:, 2])) < 1e-9  # nothing makes it roll


def test_3d_wind_direction_pushes_both_axes(cfg):
    """Wind toward 45 deg: both gimbal axes have to work."""
    r = run_3d(cfg, disturbances=True, stop_after_burnout_s=0.1)
    burn = r["t_s"] < 3.4
    assert np.max(np.abs(r["servo_x"][burn])) > 0.2 and np.max(np.abs(r["servo_y"][burn])) > 0.2
