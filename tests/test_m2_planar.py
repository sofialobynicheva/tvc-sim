"""Milestone 2 tests: 2D pitch-plane rigid body."""
import numpy as np
import pytest

from tvcsim.config import load_config
from tvcsim.dynamics import pitch_mass_properties, planar_derivatives
from tvcsim.motor import load_eng
from tvcsim.sim import run_open_loop


@pytest.fixture
def cfg():
    return load_config()


@pytest.fixture
def no_thrust_vacuum(tmp_path):
    p = tmp_path / "zero.eng"
    p.write_text("ZERO 18 70 0 0.0 0.0 TEST\n0.001 0.0\n")
    return load_config(overrides={"environment": {"air_density_kgpm3": 0.0},
                                  "motor": {"eng_file": str(p)}})


def test_no_thrust_no_change_in_rotation(no_thrust_vacuum):
    """No thrust and no air means no torque: the pitch rate must stay exactly constant
    and the angle must grow linearly. (Gravity acts at the CG, so it can't spin the rocket.)"""
    q0 = 0.3  # rad/s
    state0 = [0.0, 500.0, 5.0, 0.0, 0.1, q0]
    res = run_open_loop(no_thrust_vacuum, gimbal_deg=3.0, state0=state0, t_end_s=5.0)
    assert np.allclose(res["q_radps"], q0, atol=1e-12)
    assert np.allclose(res["theta_rad"], 0.1 + q0 * res["t_s"], atol=1e-8)


def test_no_thrust_free_fall_2d(no_thrust_vacuum):
    """Projectile motion: x moves at constant speed, z follows gravity."""
    g = no_thrust_vacuum["environment"]["gravity_mps2"]
    res = run_open_loop(no_thrust_vacuum, 0.0, state0=[0.0, 500.0, 5.0, 0.0, 0.0, 0.0], t_end_s=3.0)
    t = res["t_s"]
    assert np.allclose(res["x_m"], 5.0 * t, atol=1e-8)
    assert np.allclose(res["z_m"], 500.0 - 0.5 * g * t ** 2, atol=1e-6)


def test_zero_gimbal_stays_vertical_and_matches_1d(cfg):
    """With the gimbal centered and no wind, nothing pushes it sideways: it flies straight up,
    and the altitude matches the Milestone 1 1D sim."""
    from tvcsim.sim import run_vertical
    res = run_open_loop(cfg, 0.0)
    assert np.max(np.abs(res["theta_rad"])) < 1e-12
    assert np.max(np.abs(res["x_m"])) < 1e-9
    assert np.max(res["z_m"]) == pytest.approx(run_vertical(cfg)["summary"]["apogee_m"], rel=1e-4)


def test_gimbal_sign_and_initial_angular_accel(cfg):
    """Right after liftoff: angular acceleration = L * T * sin(delta) / I (lever arm times
    sideways thrust, divided by inertia), and positive gimbal means positive theta."""
    motor = load_eng(cfg["motor"]["eng_file"])
    t = 0.5
    delta = np.radians(1.0)
    state = [0.0, 1.0, 0.0, 0.0, 0.0, 0.0]  # in the air, vertical, not moving (no drag torque)
    d = planar_derivatives(t, state, cfg, motor, delta)
    mp = pitch_mass_properties(cfg, motor, t)
    L = cfg["tvc"]["gimbal_pivot_from_nose_m"] - mp["cg_from_nose_m"]
    expected = L * motor.thrust(t) * np.sin(delta) / mp["pitch_inertia_kgm2"]
    assert d[5] == pytest.approx(expected, rel=1e-12)
    assert d[5] > 0


def test_fixed_gimbal_tips_over(cfg):
    """The point of Milestone 2: even a 0.5 deg stuck gimbal tips the rocket past 45 deg."""
    res = run_open_loop(cfg, 0.5)
    assert np.max(res["theta_deg"]) > 45.0
    assert res["x_m"][-1] > 10.0  # lands downrange, toward +x


def test_inertia_parallel_axis(cfg):
    """After burnout the motor is just its casing; check the inertia by hand."""
    motor = load_eng(cfg["motor"]["eng_file"])
    r, m = cfg["rocket"], cfg["motor"]
    mc = motor.casing_mass_kg
    m_tot = r["dry_mass_kg"] + mc
    cg = (r["dry_mass_kg"] * r["dry_cg_from_nose_m"] + mc * m["motor_cg_from_nose_m"]) / m_tot
    expected = (r["pitch_inertia_dry_kgm2"] + r["dry_mass_kg"] * (r["dry_cg_from_nose_m"] - cg) ** 2
                + mc * motor.length_m ** 2 / 12 + mc * (m["motor_cg_from_nose_m"] - cg) ** 2)
    assert pitch_mass_properties(cfg, motor, 10.0)["pitch_inertia_kgm2"] == pytest.approx(expected)
