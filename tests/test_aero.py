"""Barrowman CP, normal force, stability margin."""
import numpy as np
import pytest

from tvcsim.aero import barrowman, fin_component, nose_component, stability_margin_cal
from tvcsim.config import deep_merge, load_config
from tvcsim.dynamics import planar_forces
from tvcsim.motor import load_eng


@pytest.fixture(scope="module")
def cfg():
    return load_config()


@pytest.mark.parametrize("shape,frac", [("cone", 2 / 3), ("ogive", 0.466), ("parabolic", 0.5)])
def test_nose_only(cfg, shape, frac):
    c = deep_merge(cfg, {"aero": {"nose": {"shape": shape, "length_m": 0.2}, "fins": {"count": 0}}})
    assert nose_component(c) == (2.0, pytest.approx(frac * 0.2))
    bw = barrowman(c)
    assert bw["cn_alpha_per_rad"] == 2.0
    assert bw["cp_from_nose_m"] == pytest.approx(frac * 0.2)


def test_fin_formula_hand_calc():
    """Worked by hand (see NOTES.md) for: 4 fins, d = 76 mm, root 80 mm, tip 40 mm,
    span 35 mm, sweep 40 mm, root LE at 0.70 m."""
    c = {"rocket": {"diameter_m": 0.076},
         "aero": {"fins": {"count": 4, "root_chord_m": 0.08, "tip_chord_m": 0.04, "span_m": 0.035,
                           "sweep_m": 0.04, "root_leading_edge_from_nose_m": 0.70}}}
    R, d, s = 0.038, 0.076, 0.035
    l_mid = np.hypot(s, 0.04 + 0.02 - 0.04)
    cn_hand = (1 + R / (s + R)) * 4 * 4 * (s / d) ** 2 / (1 + np.sqrt(1 + (2 * l_mid / 0.12) ** 2))
    x_hand = 0.70 + 0.04 * (0.08 + 0.08) / (3 * 0.12) + (0.12 - 0.0032 / 0.12) / 6
    cn, x = fin_component(c)
    assert cn == pytest.approx(cn_hand) and cn == pytest.approx(2.34, abs=0.01)
    assert x == pytest.approx(x_hand) and x == pytest.approx(0.7333, abs=1e-4)


def test_bigger_fins_move_cp_back_and_stabilize(cfg):
    small = barrowman(cfg)
    big_cfg = deep_merge(cfg, {"aero": {"fins": {"span_m": 0.10}}})
    big = barrowman(big_cfg)
    assert big["cp_from_nose_m"] > small["cp_from_nose_m"]
    assert stability_margin_cal(cfg, 0.49) < 0 < stability_margin_cal(big_cfg, 0.49)


def test_cp_override(cfg):
    c = deep_merge(cfg, {"aero": {"cp_override_from_nose_m": 0.6}})
    assert barrowman(c)["cp_from_nose_m"] == 0.6


def flying_up_with_crosswind(c, wind):
    motor = load_eng(c["motor"]["eng_file"])
    # Rocket vertical, climbing at 30 m/s, after burnout (no thrust torque), wind toward +x.
    return planar_forces(5.0, np.array([0, 50, 0, 30, 0, 0]), c, motor, 0.0, wind)


def test_normal_force_pushes_with_the_wind(cfg):
    """Wind toward +x = the rocket moves toward -x relative to the air, so the sideways
    air push is toward +x."""
    f = flying_up_with_crosswind(cfg, 5.0)
    assert f["F_normal"][0] > 0
    # Size check: q * A * CN_alpha * sin(alpha)
    v = np.hypot(5.0, 30.0)
    q = 0.5 * 1.225 * v ** 2
    A = np.pi * 0.076 ** 2 / 4
    expected = q * A * barrowman(cfg)["cn_alpha_per_rad"] * (5.0 / v)
    assert np.linalg.norm(f["F_normal"]) == pytest.approx(expected, rel=1e-9)


def test_stable_rocket_weathercocks_unstable_turns_away(cfg):
    """Crosswind from -x toward +x. A STABLE rocket turns its nose INTO the wind (toward -x,
    negative torque); an UNSTABLE one turns away from it."""
    stable = deep_merge(cfg, {"aero": {"cp_override_from_nose_m": 0.60}})
    unstable = deep_merge(cfg, {"aero": {"cp_override_from_nose_m": 0.30}})
    assert flying_up_with_crosswind(stable, 5.0)["torque"] < 0
    assert flying_up_with_crosswind(unstable, 5.0)["torque"] > 0
