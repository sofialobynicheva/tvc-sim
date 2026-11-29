"""Equations of motion: given the rocket's state now, how fast is each part changing?

The integrator (scipy's solve_ivp, called from sim.py) repeatedly asks these functions
"what is d(state)/dt?" and steps the state forward in time.

Milestone 1: vertical flight only (1D). State = [altitude z (m), vertical velocity vz (m/s)].
Newton's second law:  m * a = thrust - weight - drag
    weight = m * g
    drag   = 1/2 * rho * v^2 * Cd * A, always pointing against the velocity
"""
from __future__ import annotations

import numpy as np

from .motor import Motor


def reference_area_m2(cfg: dict) -> float:
    """Frontal area of the body tube (m^2). Drag coefficients are defined against this."""
    d = cfg["rocket"]["diameter_m"]
    return np.pi * d * d / 4.0


def mass_properties(cfg: dict, motor: Motor, t_s: float) -> dict:
    """Total mass (kg) and CG position (m from nose) at time t.

    The rocket is two pieces: the dry airframe and the motor (which gets lighter as it
    burns). The CG of the whole thing is the mass-weighted average of the two CGs.
    """
    m_dry = cfg["rocket"]["dry_mass_kg"]
    x_dry = cfg["rocket"]["dry_cg_from_nose_m"]
    m_mot = motor.mass(t_s)
    x_mot = cfg["motor"]["motor_cg_from_nose_m"]
    m = m_dry + m_mot
    x_cg = (m_dry * x_dry + m_mot * x_mot) / m
    return {"mass_kg": m, "cg_from_nose_m": x_cg}


def drag_force_N(cfg: dict, speed_mps: float) -> float:
    """Magnitude of aerodynamic drag (N) at a given airspeed."""
    rho = cfg["environment"]["air_density_kgpm3"]
    cd = cfg["rocket"]["drag_coefficient"]
    return 0.5 * rho * speed_mps * speed_mps * cd * reference_area_m2(cfg)


def vertical_derivatives(t_s: float, state: np.ndarray, cfg: dict, motor: Motor) -> np.ndarray:
    """d/dt [z, vz] for purely vertical flight. Returns [vz, az]."""
    z, vz = state
    g = cfg["environment"]["gravity_mps2"]
    m = mass_properties(cfg, motor, t_s)["mass_kg"]

    thrust = motor.thrust(t_s)
    drag = drag_force_N(cfg, abs(vz))
    # Drag opposes motion: if moving up (vz > 0) it pushes down, and vice versa.
    force_z = thrust - m * g - np.sign(vz) * drag
    az = force_z / m

    # Sitting on the launch pad: the pad holds the rocket up until thrust beats weight.
    # (Only during the burn: after burnout, reaching the ground means it has landed,
    # and sim.py stops the run there.)
    on_pad = (z <= cfg["environment"]["launch_altitude_m"] and vz <= 0.0
              and force_z <= 0.0 and t_s < motor.burn_time_s)
    if on_pad:
        return np.array([0.0, 0.0])
    return np.array([vz, az])
