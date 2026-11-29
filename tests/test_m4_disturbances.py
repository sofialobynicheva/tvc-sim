"""Milestone 4 tests: wind gust, gyro noise/bias, thrust misalignment, sweep tooling."""
import numpy as np
import pytest

from tvcsim.config import deep_merge, load_config
from tvcsim.dynamics import wind_x_mps
from tvcsim.sensors import Imu
from tvcsim.sim import run_closed_loop
from tvcsim import sweep


@pytest.fixture(scope="module")
def cfg():
    return load_config()


def test_wind_gust_shape(cfg):
    d = cfg["disturbances"]
    t0, dur = d["gust_start_s"], d["gust_duration_s"]
    assert wind_x_mps(cfg, t0 - 0.01) == pytest.approx(d["wind_steady_mps"])
    assert wind_x_mps(cfg, t0 + dur / 2) == pytest.approx(d["wind_steady_mps"] + d["gust_peak_mps"])
    assert wind_x_mps(cfg, t0 + dur + 0.01) == pytest.approx(d["wind_steady_mps"])


def test_gyro_bias_makes_estimate_drift(cfg):
    """Rocket not rotating at all: the estimate still drifts at exactly the bias rate."""
    c = deep_merge(cfg, {"sensors": {"gyro_noise_std_degps": 0.0, "gyro_bias_degps": 0.5}})
    imu = Imu(c, noisy=True)
    imu.process(2.0, lambda t: 0.0)
    assert np.degrees(imu.theta_est_rad) == pytest.approx(0.5 * 2.0, rel=0.01)


def test_gyro_noise_statistics(cfg):
    c = deep_merge(cfg, {"sensors": {"gyro_noise_std_degps": 0.3, "gyro_bias_degps": 0.0}})
    imu = Imu(c, noisy=True, rng=np.random.default_rng(0))
    samples = np.degrees([imu.read_gyro(0.0) for _ in range(20000)])
    assert np.mean(samples) == pytest.approx(0.0, abs=0.01)
    assert np.std(samples) == pytest.approx(0.3, rel=0.03)


def only_misalignment(cfg, deg):
    return deep_merge(cfg, {
        "disturbances": {"thrust_misalignment_deg": deg, "wind_steady_mps": 0.0, "gust_peak_mps": 0.0},
        "sensors": {"gyro_noise_std_degps": 0.0, "gyro_bias_degps": 0.0},
        "controller": {"ki": 1.0}})


def test_integral_cancels_thrust_misalignment(cfg):
    """With a crooked motor (+0.5 deg) the integral term should learn to hold the gimbal
    at about -0.5 deg, so the net thrust goes straight through the CG again."""
    res = run_closed_loop(only_misalignment(cfg, 0.5), stop_after_burnout_s=0.0, disturbances=True)
    late = (res["t_s"] > 2.0) & (res["t_s"] < 3.2)
    assert np.mean(res["servo_deg"][late]) == pytest.approx(-0.5, abs=0.12)
    assert np.max(np.abs(res["theta_deg"][late])) < 0.2


def test_disturbances_off_matches_milestone3(cfg):
    a = run_closed_loop(cfg, theta0_deg=2.0, stop_after_burnout_s=0.1, disturbances=False)
    b = run_closed_loop(deep_merge(cfg, {"disturbances": {"thrust_misalignment_deg": 3.0}}),
                        theta0_deg=2.0, stop_after_burnout_s=0.1, disturbances=False)
    assert np.allclose(a["theta_deg"], b["theta_deg"])


def test_random_bad_days_repeatable_and_in_range(cfg):
    d1 = sweep.random_bad_days(cfg, 20)
    d2 = sweep.random_bad_days(cfg, 20)
    assert d1 == d2
    t = cfg["tuning"]
    for d in d1:
        assert abs(d["disturbances"]["thrust_misalignment_deg"]) <= t["mc_misalignment_max_deg"]
        assert abs(d["sensors"]["gyro_bias_degps"]) <= t["mc_gyro_bias_max_degps"]
        assert d["tvc"]["servo_delay_s"] >= cfg["tvc"]["servo_delay_s"]


def test_quick_sweep_end_to_end(cfg):
    out = sweep.main(["--quick", "--workers", "2"])
    assert (out / "recommended_gains.yaml").exists()
    assert (out / "sweep_results.csv").exists()
    assert (out / "m4_sweep_heatmaps.png").exists()
    assert (out / "m4_monte_carlo.png").exists()
