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
"""
from __future__ import annotations

import numpy as np


class Imu:
    def __init__(self, cfg: dict, theta0_rad: float = 0.0, noisy: bool = False,
                 rng: np.random.Generator | None = None):
        sens = cfg["sensors"]
        self.dt_s = 1.0 / sens["imu_rate_hz"]
        self.noise_std_radps = np.radians(sens["gyro_noise_std_degps"]) if noisy else 0.0
        self.bias_radps = np.radians(sens["gyro_bias_degps"]) if noisy else 0.0
        self.rng = rng if rng is not None else np.random.default_rng(0)
        self.n_samples = 0  # sample k is taken at t = k * dt (counting avoids float drift)
        # Before launch the flight computer levels itself on the pad (normally with the
        # accelerometer), so the estimate starts at the true initial tilt.
        self.theta_est_rad = theta0_rad
        self.last_gyro_radps = 0.0

    def read_gyro(self, q_true_radps: float) -> float:
        """One gyro sample: truth + constant bias + random noise."""
        noise = self.rng.normal(0.0, self.noise_std_radps) if self.noise_std_radps > 0 else 0.0
        return q_true_radps + self.bias_radps + noise

    def process(self, t_end_s: float, q_of_t) -> None:
        """Take every IMU sample up to and including t_end, integrating the angle.

        q_of_t(t) returns the true pitch rate at time t (from the integrator's dense output).
        """
        while self.n_samples * self.dt_s <= t_end_s + 1e-12:
            gyro = self.read_gyro(q_of_t(self.n_samples * self.dt_s))
            self.theta_est_rad += gyro * self.dt_s
            self.last_gyro_radps = gyro
            self.n_samples += 1
