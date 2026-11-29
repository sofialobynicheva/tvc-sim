"""PID attitude controller: pitch angle error -> gimbal angle command.

    error  e      = setpoint - theta_estimate           (deg)
    P term        = Kp * e                              push back proportional to the tilt
    I term        = Ki * integral(e dt)                 slowly cancels steady offsets
                                                        (e.g. a crooked motor mount)
    D term        = -Kd * q_measured                    damping: resist rotating too fast
    command       = P + I + D, clipped to the gimbal limit

Two standard details, both what real flight software does:
  * "Derivative on measurement": the D term uses the gyro's rate directly instead of
    differentiating the (noisy) error. With a constant setpoint the two are the same.
  * Anti-windup: the integral is clamped, and it stops growing while the command is
    saturated (otherwise it "winds up" and causes a big overshoot later).

Gains are in deg of gimbal per deg of error (Kp), per deg*s (Ki), per deg/s (Kd).
"""
from __future__ import annotations

import numpy as np


class PID:
    def __init__(self, cfg: dict):
        c = cfg["controller"]
        self.kp = c["kp"]
        self.ki = c["ki"]
        self.kd = c["kd"]
        self.setpoint_deg = c.get("setpoint_deg", 0.0)
        self.integral_limit_degs = c["integral_limit_degs"]
        self.max_cmd_deg = cfg["tvc"]["max_gimbal_deg"]
        self.integral_degs = 0.0
        self.saturated = False

    def update(self, theta_est_deg: float, q_meas_degps: float, dt_s: float) -> float:
        """One control-loop tick. Returns the gimbal command in degrees."""
        error = self.setpoint_deg - theta_est_deg

        if not self.saturated:  # anti-windup: only integrate while not saturated
            self.integral_degs += error * dt_s
            self.integral_degs = float(np.clip(self.integral_degs, -self.integral_limit_degs,
                                               self.integral_limit_degs))

        raw = self.kp * error + self.ki * self.integral_degs - self.kd * q_meas_degps
        cmd = float(np.clip(raw, -self.max_cmd_deg, self.max_cmd_deg))
        self.saturated = cmd != raw
        return cmd
