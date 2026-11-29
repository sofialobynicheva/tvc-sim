"""Run simulations and save their plots.

Usage (from the repo root, with the venv active):
    python -m tvcsim.sim vertical          # Milestone 1: 1D vertical flight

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
from .dynamics import vertical_derivatives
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


def main(argv=None):
    parser = argparse.ArgumentParser(description="TVC rocket simulator")
    parser.add_argument("mode", choices=["vertical"], help="which simulation to run")
    parser.add_argument("--config", default=None, help="path to rocket.yaml")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    if args.mode == "vertical":
        main_vertical(cfg)


if __name__ == "__main__":
    main()
