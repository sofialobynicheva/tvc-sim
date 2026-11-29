"""Rocket motor: thrust curve from a standard .eng file, plus how mass changes as it burns.

.eng format (RASP format, what thrustcurve.org serves):
    ; comment lines start with a semicolon
    NAME  DIAMETER_mm  LENGTH_mm  DELAYS  PROPELLANT_MASS_kg  TOTAL_MASS_kg  MANUFACTURER
    time_s  thrust_N
    time_s  thrust_N
    ...
Thrust is assumed to be 0 at t = 0 and to go linearly between the listed points.

Physics: total impulse I = integral of thrust over time (N*s). It is what changes the
rocket's momentum. We assume propellant burns in proportion to impulse delivered, so when
half the impulse is gone, half the propellant mass is gone (standard assumption, used by
OpenRocket and RockSim).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Motor:
    name: str
    diameter_m: float
    length_m: float
    propellant_mass_kg: float
    total_mass_kg: float        # loaded motor (casing + propellant)
    times_s: np.ndarray         # thrust curve sample times, starting at 0
    thrust_N: np.ndarray        # thrust at those times
    cum_impulse_Ns: np.ndarray  # impulse delivered from 0 up to each sample time

    @property
    def burn_time_s(self) -> float:
        return float(self.times_s[-1])

    @property
    def total_impulse_Ns(self) -> float:
        return float(self.cum_impulse_Ns[-1])

    @property
    def casing_mass_kg(self) -> float:
        return self.total_mass_kg - self.propellant_mass_kg

    def thrust(self, t_s: float) -> float:
        """Thrust in newtons at time t after ignition (0 before ignition and after burnout)."""
        if t_s <= 0.0 or t_s >= self.burn_time_s:
            return 0.0
        return float(np.interp(t_s, self.times_s, self.thrust_N))

    def impulse_delivered(self, t_s: float) -> float:
        """Impulse (N*s) delivered from ignition up to time t.

        Exact for a piecewise-linear curve: integrate the linear segment we are in.
        """
        if t_s <= 0.0:
            return 0.0
        if t_s >= self.burn_time_s:
            return self.total_impulse_Ns
        i = int(np.searchsorted(self.times_s, t_s) - 1)  # segment index
        t0, f0 = self.times_s[i], self.thrust_N[i]
        f_t = self.thrust(t_s)
        return float(self.cum_impulse_Ns[i] + 0.5 * (f0 + f_t) * (t_s - t0))

    def mass(self, t_s: float) -> float:
        """Motor mass (kg) at time t: casing + propellant not yet burned."""
        if self.total_impulse_Ns <= 0.0:  # a "dummy" motor with no thrust (used in tests)
            return self.total_mass_kg
        burned_fraction = self.impulse_delivered(t_s) / self.total_impulse_Ns
        return self.casing_mass_kg + self.propellant_mass_kg * (1.0 - burned_fraction)


def load_eng(path: str) -> Motor:
    """Parse a .eng file into a Motor."""
    header = None
    points = []
    with open(path) as f:
        for raw in f:
            line = raw.split(";")[0].strip()  # drop comments
            if not line:
                continue
            if header is None:
                header = line.split()
                continue
            t, F = line.split()[:2]
            points.append((float(t), float(F)))

    if header is None or len(header) < 7:
        raise ValueError(f"{path}: missing or short header line")
    if not points:
        raise ValueError(f"{path}: no thrust data")

    times = np.array([p[0] for p in points])
    thrust = np.array([p[1] for p in points])
    if np.any(np.diff(times) <= 0):
        raise ValueError(f"{path}: times must strictly increase")
    # The format assumes thrust = 0 at t = 0; add that point if the file starts later.
    if times[0] > 0.0:
        times = np.insert(times, 0, 0.0)
        thrust = np.insert(thrust, 0, 0.0)

    # Cumulative impulse with the trapezoid rule (exact for straight-line segments).
    segment_impulse = 0.5 * (thrust[1:] + thrust[:-1]) * np.diff(times)
    cum_impulse = np.concatenate([[0.0], np.cumsum(segment_impulse)])

    return Motor(
        name=header[0],
        diameter_m=float(header[1]) / 1000.0,
        length_m=float(header[2]) / 1000.0,
        propellant_mass_kg=float(header[4]),
        total_mass_kg=float(header[5]),
        times_s=times,
        thrust_N=thrust,
        cum_impulse_Ns=cum_impulse,
    )
