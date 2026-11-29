"""Milestone 1 tests: config loading, .eng parsing, thrust/impulse, free fall."""
import numpy as np
import pytest
from scipy.integrate import quad

from tvcsim.config import load_config
from tvcsim.motor import load_eng
from tvcsim.sim import run_vertical


@pytest.fixture
def cfg():
    return load_config()


@pytest.fixture
def triangle_eng(tmp_path):
    """A made-up motor with a triangle thrust curve: peak 20 N at 0.5 s, burnout at 1 s.
    Its impulse is exactly the triangle's area = 1/2 * 1 s * 20 N = 10 N*s."""
    p = tmp_path / "tri.eng"
    p.write_text("; test motor\nTRI 18 70 0 0.010 0.020 TEST\n0.5 20.0\n1.0 0.0\n")
    return str(p)


def test_config_loads_and_overrides(cfg):
    assert cfg["rocket"]["dry_mass_kg"] > 0
    c2 = load_config(overrides={"rocket": {"dry_mass_kg": 1.23}})
    assert c2["rocket"]["dry_mass_kg"] == 1.23
    assert c2["rocket"]["length_m"] == cfg["rocket"]["length_m"]  # other keys untouched


def test_eng_header_parsed(triangle_eng):
    m = load_eng(triangle_eng)
    assert m.name == "TRI"
    assert m.diameter_m == pytest.approx(0.018)
    assert m.propellant_mass_kg == pytest.approx(0.010)
    assert m.times_s[0] == 0.0 and m.thrust_N[0] == 0.0  # implicit (0, 0) point added


def test_thrust_curve_integrates_to_known_impulse(triangle_eng):
    m = load_eng(triangle_eng)
    assert m.total_impulse_Ns == pytest.approx(10.0)
    # Integrating thrust(t) numerically must give the same impulse.
    numeric, _ = quad(m.thrust, 0, m.burn_time_s, points=list(m.times_s), limit=200)
    assert numeric == pytest.approx(10.0, rel=1e-6)


def test_real_motor_file_impulse_matches_curve(cfg):
    """Total impulse of the configured motor = integral of its thrust curve,
    and it falls in the right letter class (F = 40-80 N*s for the placeholder)."""
    m = load_eng(cfg["motor"]["eng_file"])
    numeric, _ = quad(m.thrust, 0, m.burn_time_s, points=list(m.times_s), limit=200)
    assert numeric == pytest.approx(m.total_impulse_Ns, rel=1e-6)
    assert 40.0 <= m.total_impulse_Ns <= 80.0


def test_motor_mass_burns_down(triangle_eng):
    m = load_eng(triangle_eng)
    assert m.mass(0.0) == pytest.approx(0.020)
    assert m.mass(0.5) == pytest.approx(0.015)   # half the impulse delivered at the peak
    assert m.mass(2.0) == pytest.approx(0.010)   # only the casing is left


def test_free_fall_matches_g(tmp_path):
    """No thrust, no air: dropped from 100 m, altitude must follow z = z0 - g t^2 / 2
    and the rocket must hit the ground at t = sqrt(2 h / g)."""
    p = tmp_path / "zero.eng"
    p.write_text("ZERO 18 70 0 0.0 0.0 TEST\n0.001 0.0\n")  # a motor that never pushes
    c = load_config(overrides={"environment": {"air_density_kgpm3": 0.0},
                               "motor": {"eng_file": str(p)}})
    res = run_vertical(c, z0_m=100.0)
    g = c["environment"]["gravity_mps2"]
    t = res["t_s"]
    assert np.allclose(res["az_mps2"], -g, atol=1e-9)
    assert np.allclose(res["z_m"], 100.0 - 0.5 * g * t ** 2, atol=1e-6)
    assert t[-1] == pytest.approx(np.sqrt(2 * 100.0 / g), rel=1e-4)


def test_apogee_reasonable(cfg):
    """Sanity: with drag, apogee is below the vacuum apogee, and both are plausible
    for a ~50 N*s motor on a ~0.7 kg rocket (tens to a few hundred meters)."""
    air = run_vertical(cfg)["summary"]
    vac = run_vertical(load_config(overrides={"environment": {"air_density_kgpm3": 0.0}}))["summary"]
    assert 50.0 < air["apogee_m"] < vac["apogee_m"] < 400.0
    assert 15.0 < air["max_velocity_mps"] < 100.0
