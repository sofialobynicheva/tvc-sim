"""Servo model for the TVC mount: what the gimbal ACTUALLY does when the controller commands it.

A real servo is not instant. This model has four imperfections, all from config `tvc:`:
  1. max angle:   the mount can only tilt so far (e.g. +/-5 deg); commands are clipped.
  2. delay:       a command takes some time to arrive and start acting (PWM frame, servo
                  electronics). Modeled as a pure time delay.
  3. rate limit:  the servo moves at most N deg/s, so big moves take time.
  4. deadband:    if the new command is within `deadband` of where the servo already is,
                  it does not bother moving (real servos ignore tiny changes).

Between commands, the servo moves in a straight line toward its target at the max rate,
then stops there. That motion is exact, so the physics integrator can ask
`angle_at(t)` at any instant inside a step.
"""
from __future__ import annotations

from collections import deque

import numpy as np


class Servo:
    def __init__(self, cfg: dict, initial_angle_rad: float = 0.0):
        tvc = cfg["tvc"]
        self.max_rad = np.radians(tvc["max_gimbal_deg"])
        self.rate_radps = np.radians(tvc["servo_rate_limit_degps"])
        self.delay_s = tvc["servo_delay_s"]
        self.deadband_rad = np.radians(tvc["servo_deadband_deg"])

        self.target_rad = initial_angle_rad
        self._seg_t0 = 0.0            # start time of the current straight-line move
        self._seg_angle0 = initial_angle_rad
        self._queue = deque()          # commands in flight: (arrival_time_s, angle_rad)

    # ---- called by the flight software (controller side) -----------------------------
    def command(self, t_s: float, angle_rad: float) -> None:
        """Controller sends a new angle at time t; it reaches the servo at t + delay."""
        clipped = float(np.clip(angle_rad, -self.max_rad, self.max_rad))
        self._queue.append((t_s + self.delay_s, clipped))

    # ---- called by the simulation loop ------------------------------------------------
    def next_arrival_s(self) -> float:
        """When the next delayed command will reach the servo (inf if none pending)."""
        return self._queue[0][0] if self._queue else np.inf

    def deliver_arrived(self, t_s: float, eps: float = 1e-9) -> None:
        """Hand the servo every command whose delay has elapsed by time t."""
        while self._queue and self._queue[0][0] <= t_s + eps:
            _, cmd = self._queue.popleft()
            here = self.angle_at(t_s)
            # Restart the straight-line move from where the servo is right now.
            self._seg_t0, self._seg_angle0 = t_s, here
            if abs(cmd - here) >= self.deadband_rad:
                self.target_rad = cmd
            else:
                self.target_rad = here  # inside the deadband: stay put

    def angle_at(self, t_s: float) -> float:
        """Actual servo angle (rad) at time t, moving at max rate toward the target."""
        error = self.target_rad - self._seg_angle0
        max_move = self.rate_radps * max(0.0, t_s - self._seg_t0)
        if abs(error) <= max_move:
            return self.target_rad
        return self._seg_angle0 + np.sign(error) * max_move
