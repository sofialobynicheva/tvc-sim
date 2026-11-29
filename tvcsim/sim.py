"""Run simulations and save their plots.

Usage (from the repo root, with the venv active):
    python -m tvcsim.sim vertical          # Milestone 1: 1D vertical flight
    python -m tvcsim.sim openloop          # Milestone 2: 2D, fixed gimbal angles, no control

Every run makes a new folder output/<timestamp>_<mode>/ holding the plots and a copy of
the exact config used, so any plot can be traced back to its inputs.
"""
from __future__ import annotations

import argparse
import datetime as dt
from pathlib import Path

import numpy as np
import yaml
from scipy.integrate import solve_ivp

from . import plots
from .config import REPO_ROOT, load_config
from .dynamics import planar_derivatives, planar_forces, vertical_derivatives
from .motor import load_eng


def make_output_dir(mode: str, cfg: dict) -> Path:
    """Create output/<timestamp>_<mode>/ and save the config used into it."""
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    out = REPO_ROOT / "output" / f"{stamp}_{mode}"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "config_used.yaml", "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    return out


# --------------------------------------------------------------------------------------
# Milestone 1: vertical flight
# --------------------------------------------------------------------------------------
def run_vertical(cfg: dict, z0_m: float | None = None, vz0_mps: float = 0.0) -> dict:
    """Simulate straight-up flight from ignition until the rocket comes back to the ground.

    z0_m lets tests start the rocket in mid-air (e.g. for the free-fall check).
    """
    motor = load_eng(cfg["motor"]["eng_file"])
    ground = cfg["environment"]["launch_altitude_m"]
    z0 = ground if z0_m is None else z0_m

    def derivs(t, y):
        return vertical_derivatives(t, y, cfg, motor)

    # Stop when the rocket falls back through the ground. The tiny offset keeps the
    # event from firing at t = 0 while the rocket is sitting on the pad.
    def hit_ground(t, y):
        return y[0] - ground + 1e-6
    hit_ground.terminal = True
    hit_ground.direction = -1

    t_end = cfg["sim"]["max_time_s"]
    dt_out = cfg["sim"]["output_dt_s"]
    sol = solve_ivp(derivs, (0.0, t_end), [z0, vz0_mps], method="RK45",
                    max_step=cfg["sim"]["physics_max_step_s"], events=hit_ground,
                    dense_output=True, rtol=1e-8, atol=1e-9)

    t_final = sol.t[-1]
    t = np.append(np.arange(0.0, t_final, dt_out), t_final)
    z, vz = sol.sol(t)
    # Acceleration isn't a state, so recompute it from the equations at each output time.
    az = np.array([derivs(ti, [zi, vi])[1] for ti, zi, vi in zip(t, z, vz)])
    thrust = np.array([motor.thrust(ti) for ti in t])

    i_apo = int(np.argmax(z))
    i_vmax = int(np.argmax(vz))
    summary = {
        "apogee_m": float(z[i_apo] - ground),
        "apogee_time_s": float(t[i_apo]),
        "max_velocity_mps": float(vz[i_vmax]),
        "max_velocity_time_s": float(t[i_vmax]),
        "max_accel_mps2": float(np.max(az)),
        "burnout_time_s": motor.burn_time_s,
        "flight_time_s": float(t_final),
        "total_impulse_Ns": motor.total_impulse_Ns,
    }
    return {"t_s": t, "z_m": z, "vz_mps": vz, "az_mps2": az, "thrust_N": thrust,
            "motor_name": motor.name, "summary": summary}


def main_vertical(cfg: dict) -> Path:
    out = make_output_dir("vertical", cfg)
    res = run_vertical(cfg)
    plots.plot_vertical(res, out)

    # Sanity check: the same flight with no air. Drag can only lower apogee, so the
    # vacuum apogee is an upper bound and should be in the same ballpark.
    vac = run_vertical({**cfg, "environment": {**cfg["environment"], "air_density_kgpm3": 0.0}})
    s = res["summary"]
    lines = [
        f"Motor: {res['motor_name']}  total impulse {s['total_impulse_Ns']:.1f} N*s, "
        f"burn {s['burnout_time_s']:.2f} s",
        f"Apogee:        {s['apogee_m']:.1f} m at {s['apogee_time_s']:.2f} s "
        f"(no-drag apogee {vac['summary']['apogee_m']:.1f} m)",
        f"Max velocity:  {s['max_velocity_mps']:.1f} m/s at {s['max_velocity_time_s']:.2f} s",
        f"Max accel:     {s['max_accel_mps2']:.1f} m/s^2 ({s['max_accel_mps2'] / 9.81:.1f} g)",
        f"Flight time:   {s['flight_time_s']:.1f} s (ballistic, no parachute)",
    ]
    text = "\n".join(lines)
    print(text)
    (out / "summary.txt").write_text(text + "\n")
    print(f"Saved to {out}")
    return out


# --------------------------------------------------------------------------------------
# Milestone 2: 2D pitch plane, open loop (gimbal stuck at a fixed angle)
# --------------------------------------------------------------------------------------
STATE_NAMES = ["x_m", "z_m", "vx_mps", "vz_mps", "theta_rad", "q_radps"]


def _planar_outputs(t, Y, cfg, motor, gimbal_of_t, wind_of_t) -> dict:
    """Turn integrated states into a results dict with named arrays (and a few extras)."""
    res = {"t_s": t}
    for i, name in enumerate(STATE_NAMES):
        res[name] = Y[i]
    res["theta_deg"] = np.degrees(Y[4])
    res["q_degps"] = np.degrees(Y[5])
    res["thrust_N"] = np.array([motor.thrust(ti) for ti in t])
    res["torque_Nm"] = np.array([
        planar_forces(ti, Y[:, k], cfg, motor, gimbal_of_t(ti), wind_of_t(ti))["torque"]
        for k, ti in enumerate(t)])
    res["motor_name"] = motor.name
    res["burnout_time_s"] = motor.burn_time_s
    return res


def run_open_loop(cfg: dict, gimbal_deg: float, state0=None, t_end_s: float | None = None) -> dict:
    """2D flight with the gimbal frozen at `gimbal_deg`. No controller.

    state0 = [x, z, vx, vz, theta, q] (defaults to sitting vertical on the pad).
    """
    motor = load_eng(cfg["motor"]["eng_file"])
    ground = cfg["environment"]["launch_altitude_m"]
    if state0 is None:
        state0 = [0.0, ground, 0.0, 0.0, 0.0, 0.0]
    gimbal_rad = np.radians(gimbal_deg)

    def derivs(t, y):
        return planar_derivatives(t, y, cfg, motor, gimbal_rad, 0.0)

    def hit_ground(t, y):
        return y[1] - ground + 1e-6
    hit_ground.terminal = True
    hit_ground.direction = -1

    t_end = t_end_s if t_end_s is not None else cfg["sim"]["max_time_s"]
    sol = solve_ivp(derivs, (0.0, t_end), state0, method="RK45",
                    max_step=cfg["sim"]["physics_max_step_s"], events=hit_ground,
                    dense_output=True, rtol=1e-8, atol=1e-9)
    t = np.append(np.arange(0.0, sol.t[-1], cfg["sim"]["output_dt_s"]), sol.t[-1])
    res = _planar_outputs(t, sol.sol(t), cfg, motor, lambda _t: gimbal_rad, lambda _t: 0.0)
    res["gimbal_deg"] = gimbal_deg
    return res


def main_openloop(cfg: dict, angles_deg=(0.0, 0.25, 0.5, 1.0, 2.0)) -> Path:
    out = make_output_dir("openloop", cfg)
    runs = [run_open_loop(cfg, a) for a in angles_deg]
    plots.plot_open_loop(runs, out)
    lines = ["Open loop: gimbal frozen at a fixed angle for the whole flight."]
    for r in runs:
        burn = r["t_s"] <= r["burnout_time_s"]
        lines.append(
            f"  gimbal {r['gimbal_deg']:5.2f} deg: tilt at burnout {r['theta_deg'][burn][-1]:8.1f} deg, "
            f"apogee {np.max(r['z_m']):6.1f} m, lands {r['x_m'][-1]:7.1f} m downrange "
            f"after {r['t_s'][-1]:.1f} s")
    text = "\n".join(lines)
    print(text)
    (out / "summary.txt").write_text(text + "\n")
    print(f"Saved to {out}")
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description="TVC rocket simulator")
    parser.add_argument("mode", choices=["vertical", "openloop"], help="which simulation to run")
    parser.add_argument("--config", default=None, help="path to rocket.yaml")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    if args.mode == "vertical":
        main_vertical(cfg)
    elif args.mode == "openloop":
        main_openloop(cfg)


if __name__ == "__main__":
    main()
