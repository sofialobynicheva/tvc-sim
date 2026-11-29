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

from .aero import angle_of_attack, barrowman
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


# ======================================================================================
# Milestone 2: 2D flight in the pitch plane
# ======================================================================================
# World frame: x = horizontal (downrange), z = up.
# Pitch angle theta = tilt of the rocket's nose away from vertical, positive toward +x.
#   body axis (tail -> nose):   b = ( sin(theta), cos(theta) )
#   body "sideways" axis:       n = ( cos(theta), -sin(theta) )   (= +x when vertical)
# State: [x, z, vx, vz, theta, q]   with q = d(theta)/dt, the pitch rate (rad/s).
#
# Rotation (Newton's 2nd law for spinning):  I * dq/dt = torque about the CG.
# A force F applied at a point that sits `a` meters FORWARD of the CG along the body axis
# makes torque  a * F_n  (F_n = sideways part of the force). A sideways push at the nose
# turns the nose that way; a sideways push at the tail turns the nose the other way.
#
# Gimbal sign convention: a POSITIVE gimbal angle tilts the thrust so the nose turns toward
# POSITIVE theta. (The thrust's sideways part is -T*sin(delta) along n, applied at the
# pivot, which is L behind the CG: torque = (-L) * (-T sin delta) = +L T sin delta.)

def pitch_mass_properties(cfg: dict, motor: Motor, t_s: float) -> dict:
    """Mass, CG, and pitch moment of inertia about the CURRENT CG at time t.

    Parallel axis theorem: a piece's inertia about some other point = its own inertia
    + its mass * (distance between the points)^2. The motor is treated as a uniform rod.
    """
    mp = mass_properties(cfg, motor, t_s)
    x_cg = mp["cg_from_nose_m"]
    m_dry = cfg["rocket"]["dry_mass_kg"]
    d_dry = cfg["rocket"]["dry_cg_from_nose_m"] - x_cg
    m_mot = motor.mass(t_s)
    d_mot = cfg["motor"]["motor_cg_from_nose_m"] - x_cg
    inertia = (cfg["rocket"]["pitch_inertia_dry_kgm2"] + m_dry * d_dry ** 2
               + m_mot * motor.length_m ** 2 / 12.0 + m_mot * d_mot ** 2)
    mp["pitch_inertia_kgm2"] = inertia
    return mp


def planar_forces(t_s: float, state: np.ndarray, cfg: dict, motor: Motor,
                  gimbal_rad: float, wind_x_mps: float = 0.0) -> dict:
    """All forces (N, world frame) and the pitching torque (N*m) on the rocket right now.

    gimbal_rad: ACTUAL thrust angle relative to the body axis (servo angle + any misalignment).
    wind_x_mps: horizontal wind speed (moving air), positive toward +x.
    """
    x, z, vx, vz, theta, q = state
    g = cfg["environment"]["gravity_mps2"]
    mp = pitch_mass_properties(cfg, motor, t_s)
    m, x_cg = mp["mass_kg"], mp["cg_from_nose_m"]

    b = np.array([np.sin(theta), np.cos(theta)])
    n = np.array([np.cos(theta), -np.sin(theta)])

    # Thrust: mostly along the body, tilted by the gimbal angle. Acts at the gimbal pivot.
    T = motor.thrust(t_s)
    F_thrust = T * (np.cos(gimbal_rad) * b - np.sin(gimbal_rad) * n)
    a_pivot = x_cg - cfg["tvc"]["gimbal_pivot_from_nose_m"]  # negative: pivot is behind CG
    torque_thrust = a_pivot * np.dot(F_thrust, n)

    # Gravity: acts at the CG, so it makes no torque.
    F_grav = np.array([0.0, -m * g])

    # Aerodynamics. Both forces depend on the rocket's motion THROUGH THE AIR (so wind
    # matters) and both act at the center of pressure (CP, from aero.py / Barrowman).
    #   drag:         opposes the airflow direction
    #   normal force: pushes sideways, perpendicular to the body, against the sideways
    #                 motion; grows with the angle of attack. This is the "lift" that
    #                 makes a finned rocket weathercock.
    v_air = np.array([vx - wind_x_mps, vz])
    speed = np.linalg.norm(v_air)
    bw = barrowman(cfg)
    if speed > 1e-9:
        F_drag = -drag_force_N(cfg, speed) * v_air / speed
        alpha = angle_of_attack(v_air, b, n)
        q_dyn = 0.5 * cfg["environment"]["air_density_kgpm3"] * speed ** 2
        F_normal = -q_dyn * reference_area_m2(cfg) * bw["cn_alpha_per_rad"] * np.sin(alpha) * n
    else:
        F_drag, F_normal, alpha = np.zeros(2), np.zeros(2), 0.0
    a_cp = x_cg - bw["cp_from_nose_m"]  # positive: CP ahead of CG (unstable)
    torque_aero = a_cp * np.dot(F_drag + F_normal, n)

    return {"F_total": F_thrust + F_grav + F_drag + F_normal,
            "torque": torque_thrust + torque_aero,
            "F_thrust": F_thrust, "F_drag": F_drag, "F_normal": F_normal, "alpha_rad": alpha,
            "thrust_N": T, "mass_kg": m,
            "inertia_kgm2": mp["pitch_inertia_kgm2"], "cg_from_nose_m": x_cg}


def planar_derivatives(t_s: float, state: np.ndarray, cfg: dict, motor: Motor,
                       gimbal_rad: float, wind_x_mps: float = 0.0) -> np.ndarray:
    """d/dt [x, z, vx, vz, theta, q]."""
    x, z, vx, vz, theta, q = state
    f = planar_forces(t_s, state, cfg, motor, gimbal_rad, wind_x_mps)

    # On the pad: held still (no rotation either) until thrust lifts it.
    on_pad = (z <= cfg["environment"]["launch_altitude_m"] and vz <= 0.0
              and f["F_total"][1] <= 0.0 and t_s < motor.burn_time_s)
    if on_pad:
        return np.zeros(6)

    ax, az = f["F_total"] / f["mass_kg"]
    dq = f["torque"] / f["inertia_kgm2"]
    return np.array([vx, vz, ax, az, q, dq])


# ======================================================================================
# Milestone 4: disturbances
# ======================================================================================
def wind_x_mps(cfg: dict, t_s: float) -> float:
    """Horizontal wind at time t: steady wind plus one smooth "1 - cosine" gust.

    The 1-cosine shape is the standard gust used in aircraft design: it ramps smoothly
    from 0 up to the peak and back down over the gust duration.
    """
    d = cfg["disturbances"]
    w = d["wind_steady_mps"]
    t0, dur = d["gust_start_s"], d["gust_duration_s"]
    if t0 <= t_s <= t0 + dur and dur > 0:
        w += 0.5 * d["gust_peak_mps"] * (1.0 - np.cos(2.0 * np.pi * (t_s - t0) / dur))
    return w
