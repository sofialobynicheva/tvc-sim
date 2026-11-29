"""IMU model and attitude estimate.

The flight computer can't see the true pitch angle. It reads a gyro (which measures pitch
RATE) at the IMU rate and adds up rate * dt to estimate the angle ("dead reckoning").
This module does exactly that, sampling the true pitch rate from the physics.

Milestone 3: ideal gyro (no noise), so the estimate tracks the truth closely.
Milestone 4: real gyros have
  * noise: a random error on every sample. Integrating it makes the angle estimate
    wander a little (a "random walk"), and it makes the D term jittery.
  * bias:  a small constant offset. Integrated, it becomes an angle error that grows
    steadily with time (0.2 deg/s for 3 s = 0.6 deg). The controller holds the ESTIMATE
    at zero, so the TRUE rocket ends up leaning by that much, and a gyro alone can't
    notice. This is why flight computers calibrate the gyro on the pad.

Pad calibration (sensors.pad_calibration_s > 0): before launch the rocket sits still,
so the true rate is 0 and every gyro reading is pure bias + noise. Averaging N readings
gives a bias estimate whose noise shrinks like noise / sqrt(N) (2 s at 500 Hz = 1000
samples -> 0.1 deg/s noise averages down to ~0.003 deg/s). The flight computer subtracts
that estimate from every in-flight reading.
What calibration can NOT remove: the bias shifting between calibration and flight
(temperature change, launch vibration, motor heat). That is `gyro_bias_instability_degps`:
each flight, the in-flight bias = calibrated bias + a random shift of that size.
"""
from __future__ import annotations

import numpy as np


class Imu:
    def __init__(self, cfg: dict, theta0_rad: float = 0.0, noisy: bool = False,
                 rng: np.random.Generator | None = None):
        sens = cfg["sensors"]
        self.dt_s = 1.0 / sens["imu_rate_hz"]
        self.noise_std_radps = np.radians(sens["gyro_noise_std_degps"]) if noisy else 0.0
        self.rng = rng if rng is not None else np.random.default_rng(0)
        # Bias while sitting on the pad, and in flight (pad bias + a random shift).
        self.bias_pad_radps = np.radians(sens["gyro_bias_degps"]) if noisy else 0.0
        shift_std = np.radians(sens.get("gyro_bias_instability_degps", 0.0)) if noisy else 0.0
        shift = self.rng.normal(0.0, shift_std) if shift_std > 0 else 0.0
        self.bias_flight_radps = self.bias_pad_radps + shift
        self.bias_estimate_radps = 0.0  # what the flight computer subtracts
        cal_s = sens.get("pad_calibration_s", 0.0)
        if cal_s > 0:
            self.calibrate(cal_s)
        self.n_samples = 0  # sample k is taken at t = k * dt (counting avoids float drift)
        # Before launch the flight computer levels itself on the pad (normally with the
        # accelerometer), so the estimate starts at the true initial tilt.
        self.theta_est_rad = theta0_rad
        self.last_gyro_radps = 0.0

    def _raw_gyro(self, q_true_radps: float, bias_radps: float) -> float:
        """What the sensor chip outputs: truth + bias + random noise."""
        noise = self.rng.normal(0.0, self.noise_std_radps) if self.noise_std_radps > 0 else 0.0
        return q_true_radps + bias_radps + noise

    def calibrate(self, duration_s: float) -> None:
        """On the pad (true rate = 0): average the readings to estimate the bias."""
        n = max(1, int(round(duration_s / self.dt_s)))
        readings = [self._raw_gyro(0.0, self.bias_pad_radps) for _ in range(n)]
        self.bias_estimate_radps = float(np.mean(readings))

    def read_gyro(self, q_true_radps: float) -> float:
        """One in-flight gyro sample, with the calibrated bias subtracted."""
        return self._raw_gyro(q_true_radps, self.bias_flight_radps) - self.bias_estimate_radps

    def process(self, t_end_s: float, q_of_t) -> None:
        """Take every IMU sample up to and including t_end, integrating the angle.

        q_of_t(t) returns the true pitch rate at time t (from the integrator's dense output).
        """
        while self.n_samples * self.dt_s <= t_end_s + 1e-12:
            gyro = self.read_gyro(q_of_t(self.n_samples * self.dt_s))
            self.theta_est_rad += gyro * self.dt_s
            self.last_gyro_radps = gyro
            self.n_samples += 1


class Imu3D:
    """Milestone 5: three-axis gyro + quaternion attitude estimate.

    Same error model as Imu (noise, bias, pad calibration, bias shift), applied
    independently to each axis. Each gyro sample is a small rotation omega * dt; the
    estimate is updated by multiplying it on: q_est <- q_est (x) rotation(omega * dt).
    """

    def __init__(self, cfg: dict, q0: np.ndarray, noisy: bool = False,
                 rng: np.random.Generator | None = None):
        sens = cfg["sensors"]
        self.dt_s = 1.0 / sens["imu_rate_hz"]
        self.rng = rng if rng is not None else np.random.default_rng(0)
        self.noise_std_radps = np.radians(sens["gyro_noise_std_degps"]) if noisy else 0.0
        # The bias differs per axis on a real chip; each axis gets the configured size with
        # a random sign, so the 3D runs aren't all tilting the same diagonal way.
        mag = np.radians(sens["gyro_bias_degps"]) if noisy else 0.0
        self.bias_pad = mag * self.rng.choice([-1.0, 1.0], size=3)
        shift_std = np.radians(sens.get("gyro_bias_instability_degps", 0.0)) if noisy else 0.0
        shift = self.rng.normal(0.0, shift_std, size=3) if shift_std > 0 else np.zeros(3)
        self.bias_flight = self.bias_pad + shift
        self.bias_estimate = np.zeros(3)
        cal_s = sens.get("pad_calibration_s", 0.0)
        if cal_s > 0 and noisy:
            n = max(1, int(round(cal_s / self.dt_s)))
            samples = self.bias_pad + self.rng.normal(0.0, self.noise_std_radps, size=(n, 3)) \
                if self.noise_std_radps > 0 else np.tile(self.bias_pad, (n, 1))
            self.bias_estimate = samples.mean(axis=0)
        self.q_est = np.array(q0, dtype=float)
        self.last_gyro = np.zeros(3)
        self.n_samples = 0

    def read_gyro(self, w_true: np.ndarray) -> np.ndarray:
        noise = self.rng.normal(0.0, self.noise_std_radps, size=3) if self.noise_std_radps > 0 \
            else np.zeros(3)
        return w_true + self.bias_flight + noise - self.bias_estimate

    def process(self, t_end_s: float, w_of_t) -> None:
        from .dynamics3d import quat_from_rotvec, quat_mul  # avoid a circular import
        while self.n_samples * self.dt_s <= t_end_s + 1e-12:
            gyro = self.read_gyro(w_of_t(self.n_samples * self.dt_s))
            self.q_est = quat_mul(self.q_est, quat_from_rotvec(gyro * self.dt_s))
            self.q_est /= np.linalg.norm(self.q_est)
            self.last_gyro = gyro
            self.n_samples += 1
