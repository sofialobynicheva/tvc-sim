"""Milestone 5: 3D rigid-body equations of motion (pitch + yaw + roll) with quaternions.

FRAMES
  World: x = east (downrange in the 2D sim), y = north, z = up.
  Body:  attached to the rocket. Body z = the long axis, pointing at the NOSE.
         Body x and y are the two sideways axes. With no rotation, body = world.

WHY QUATERNIONS?
  In 2D one angle (theta) describes the attitude. In 3D you need three, and the obvious
  choice (pitch/yaw/roll angles) breaks down when the rocket points straight up, which is
  exactly where a TVC rocket lives ("gimbal lock": two of the angles stop being
  distinguishable). A quaternion q = [w, x, y, z] stores the attitude as a rotation axis
  and angle with no such singularity. It rotates vectors from body to world, and it
  stays a unit vector (we re-normalize to clean up rounding).

STATE (13 numbers)
  r (3)      position, world, m
  v (3)      velocity, world, m/s
  q (4)      attitude quaternion, body -> world
  omega (3)  angular velocity, BODY frame, rad/s (what a gyro strapped to the rocket reads)

EQUATIONS
  dr/dt = v
  dv/dt = (thrust + gravity + drag + normal force) / m
  dq/dt = 1/2 * q (x) [0, omega]                   (quaternion kinematics)
  I domega/dt = torque - omega x (I omega)         (Euler's equations; the second term
                                                    is the gyroscopic coupling between
                                                    axes, zero if the rocket isn't rolling)
  I = diag(I_lateral, I_lateral, I_roll) about the current CG (round rocket).
  As in 2D, the d(I)/dt term from the burning motor is left out.

TWO-AXIS GIMBAL
  gimbal = (delta_x, delta_y): rotations of the thrust line about body x and body y.
  Thrust direction in body:  ( -sin(delta_y),  sin(delta_x),  sqrt(1 - sin^2 - sin^2) )
  Chosen so a POSITIVE delta about an axis makes POSITIVE torque about that same axis.
  delta_y is exactly the 2D sim's gimbal angle (2D theta = rotation about body y).

ROLL ("simply modeled"): roll inertia is included and Euler's equations couple the axes,
  but nothing creates a roll torque (no fin cant, thrust through the axis), so a rocket
  that starts with zero roll rate keeps it. There is no roll control.
"""
from __future__ import annotations

import numpy as np

from .aero import barrowman
from .dynamics import drag_force_N, pitch_mass_properties, reference_area_m2
from .motor import Motor

EZ = np.array([0.0, 0.0, 1.0])


# ---------------------------------------------------------------------------------------
# Quaternion helpers. q = [w, x, y, z], unit length, rotates body -> world.
# ---------------------------------------------------------------------------------------
def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Hamilton product a (x) b: rotation b followed by rotation a."""
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([aw * bw - ax * bx - ay * by - az * bz,
                     aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw])


def quat_from_axis_angle(axis, angle_rad: float) -> np.ndarray:
    axis = np.asarray(axis, dtype=float)
    axis = axis / np.linalg.norm(axis)
    return np.concatenate([[np.cos(angle_rad / 2.0)], np.sin(angle_rad / 2.0) * axis])


def quat_from_rotvec(rv: np.ndarray) -> np.ndarray:
    """Quaternion for a rotation vector (axis * angle). Used to integrate a gyro sample."""
    angle = np.linalg.norm(rv)
    if angle < 1e-12:
        return np.array([1.0, 0.5 * rv[0], 0.5 * rv[1], 0.5 * rv[2]])
    return quat_from_axis_angle(rv / angle, angle)


def quat_to_matrix(q: np.ndarray) -> np.ndarray:
    """3x3 rotation matrix R with v_world = R @ v_body."""
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def tilt_angles_body(q: np.ndarray) -> tuple[float, float]:
    """Tilt of the rocket from vertical, split into rotations about body x and body y (rad).

    Look at "world up" from the rocket's point of view: up_b = R^T ez. For a rocket rotated
    +a about body y, up_b = (-sin a, 0, cos a); rotated +b about body x, up_b = (0, sin b, cos b).
    These are the two errors the two gimbal axes correct. They stay correct whatever the
    roll angle is, because they are measured in the body frame.
    """
    up_b = quat_to_matrix(q).T @ EZ
    about_x = np.arctan2(up_b[1], up_b[2])
    about_y = np.arctan2(-up_b[0], up_b[2])
    return float(about_x), float(about_y)


def total_tilt(q: np.ndarray) -> float:
    """Angle between the rocket's nose and straight up (rad)."""
    nose_w = quat_to_matrix(q) @ EZ
    return float(np.arccos(np.clip(nose_w[2], -1.0, 1.0)))


# ---------------------------------------------------------------------------------------
# Mass properties, wind, forces
# ---------------------------------------------------------------------------------------
def inertia_tensor(cfg: dict, motor: Motor, t_s: float) -> tuple[dict, np.ndarray]:
    """Mass properties and the diagonal inertia (I_lat, I_lat, I_roll) about the CG."""
    mp = pitch_mass_properties(cfg, motor, t_s)
    r_motor = motor.diameter_m / 2.0
    i_roll = cfg["rocket"]["roll_inertia_dry_kgm2"] + 0.5 * motor.mass(t_s) * r_motor ** 2
    i_lat = mp["pitch_inertia_kgm2"]
    return mp, np.array([i_lat, i_lat, i_roll])


def wind_vector_mps(cfg: dict, t_s: float, enabled: bool) -> np.ndarray:
    """Horizontal wind (world). Same speed profile as 2D, blowing toward wind_direction_deg
    (0 = toward +x, 90 = toward +y)."""
    if not enabled:
        return np.zeros(3)
    from .dynamics import wind_x_mps
    speed = wind_x_mps(cfg, t_s)
    psi = np.radians(cfg["disturbances"].get("wind_direction_deg", 0.0))
    return speed * np.array([np.cos(psi), np.sin(psi), 0.0])


def thrust_direction_body(delta_x: float, delta_y: float) -> np.ndarray:
    sx, sy = np.sin(delta_x), np.sin(delta_y)
    return np.array([-sy, sx, np.sqrt(max(0.0, 1.0 - sx * sx - sy * sy))])


def forces_3d(t_s, state, cfg, motor, gimbal_xy, wind_w) -> dict:
    """Total force (world, N) and torque (body, N*m)."""
    v = state[3:6]
    q = state[6:10]
    R = quat_to_matrix(q)
    mp, I = inertia_tensor(cfg, motor, t_s)
    m, x_cg = mp["mass_kg"], mp["cg_from_nose_m"]
    g = cfg["environment"]["gravity_mps2"]

    # Thrust at the gimbal pivot, which sits L behind the CG on the body axis.
    T = motor.thrust(t_s)
    F_thrust_b = T * thrust_direction_body(*gimbal_xy)
    r_pivot_b = np.array([0.0, 0.0, x_cg - cfg["tvc"]["gimbal_pivot_from_nose_m"]])
    torque_b = np.cross(r_pivot_b, F_thrust_b)

    # Aerodynamics in the body frame, both forces at the CP (see aero.py).
    bw = barrowman(cfg)
    v_air_b = R.T @ (v - wind_w)
    speed = np.linalg.norm(v_air_b)
    F_aero_b = np.zeros(3)
    if speed > 1e-9:
        F_aero_b += -drag_force_N(cfg, speed) * v_air_b / speed
        v_lat = v_air_b[:2]
        lat = np.linalg.norm(v_lat)
        if lat > 1e-12:
            sin_alpha = lat / speed  # angle between body axis and airflow
            q_dyn = 0.5 * cfg["environment"]["air_density_kgpm3"] * speed ** 2
            n_mag = q_dyn * reference_area_m2(cfg) * bw["cn_alpha_per_rad"] * sin_alpha
            F_aero_b[:2] += -n_mag * v_lat / lat  # pushes against the sideways motion
    r_cp_b = np.array([0.0, 0.0, x_cg - bw["cp_from_nose_m"]])
    torque_b = torque_b + np.cross(r_cp_b, F_aero_b)

    F_world = R @ (F_thrust_b + F_aero_b) + np.array([0.0, 0.0, -m * g])
    return {"F_world": F_world, "torque_b": torque_b, "mass_kg": m, "I": I, "thrust_N": T}


def derivatives_3d(t_s, state, cfg, motor, gimbal_xy, wind_w) -> np.ndarray:
    """d/dt of the 13-number state."""
    v = state[3:6]
    q = state[6:10]
    w = state[10:13]
    f = forces_3d(t_s, state, cfg, motor, gimbal_xy, wind_w)

    # On the pad: held still until thrust beats weight (same rule as 2D).
    on_pad = (state[2] <= cfg["environment"]["launch_altitude_m"] and v[2] <= 0.0
              and f["F_world"][2] <= 0.0 and t_s < motor.burn_time_s)
    if on_pad:
        return np.zeros(13)

    I = f["I"]
    dw = (f["torque_b"] - np.cross(w, I * w)) / I
    dq = 0.5 * quat_mul(q, np.array([0.0, *w]))
    return np.concatenate([v, f["F_world"] / f["mass_kg"], dq, dw])
