"""Run simulations and save their plots.

Usage (from the repo root, with the venv active):
    python -m tvcsim.sim vertical          # Milestone 1: 1D vertical flight
    python -m tvcsim.sim openloop          # Milestone 2: 2D, fixed gimbal angles, no control
    python -m tvcsim.sim tvc               # Milestone 3: 2D with PID + servo model
    python -m tvcsim.sim disturbed         # Milestone 4: same, on a windy, noisy "bad day"
    (gain sweep + Monte Carlo: python -m tvcsim.sweep)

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
from .aero import stability_report
from .actuator import Servo
from .controller import PID
from .sensors import Imu
from .config import REPO_ROOT, load_config
from .dynamics import planar_derivatives, planar_forces, vertical_derivatives, wind_x_mps
from .motor import load_eng


def make_output_dir(mode: str, cfg: dict) -> Path:
    """Create output/<timestamp>_<mode>/ and save the config used into it."""
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    out = REPO_ROOT / "output" / f"{stamp}_{mode}"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "config_used.yaml", "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    # Every run prints and saves the stability margin (see aero.py for what it means).
    report = stability_report(cfg, load_eng(cfg["motor"]["eng_file"]))
    print(report)
    (out / "stability.txt").write_text(report + "\n")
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


# --------------------------------------------------------------------------------------
# Milestone 3: closed loop (TVC on)
# --------------------------------------------------------------------------------------
def run_closed_loop(cfg: dict, theta0_deg: float = 0.0, stop_after_burnout_s: float | None = None,
                    disturbances: bool = False) -> dict:
    """2D flight with the TVC controller flying the rocket.

    Like real flight software, the controller runs at its own fixed rate
    (controller.control_rate_hz), separate from the physics. Between control ticks the
    integrator steps the physics with the gimbal moving as the servo model says.

    One loop iteration:
      1. (on a control tick) read the IMU estimate -> PID -> send command to the servo
      2. deliver any servo commands whose delay has run out
      3. integrate the physics up to the next tick or command arrival, whichever is first
      4. feed the IMU every gyro sample inside that stretch of time

    theta0_deg: tilt the rocket starts with on the pad (e.g. a crooked launch stand).
    stop_after_burnout_s: end the run this long after burnout (used by the gain sweep,
      which only cares about the powered flight). None = run until it hits the ground.
    The controller is switched off at burnout (gimbal centered): without thrust the
    gimbal can't do anything. Real flight software detects burnout with the accelerometer.
    disturbances: if True, apply everything in the config's `disturbances:` section
      (wind + gust, thrust misalignment) and the gyro noise and bias. If False, the
      day is perfect (Milestone 3).
    """
    motor = load_eng(cfg["motor"]["eng_file"])
    ground = cfg["environment"]["launch_altitude_m"]
    theta0 = np.radians(theta0_deg)
    y = np.array([0.0, ground, 0.0, 0.0, theta0, 0.0])

    servo = Servo(cfg)
    pid = PID(cfg)
    if disturbances:
        dist = cfg["disturbances"]
        misalign_rad = np.radians(dist["thrust_misalignment_deg"])
        wind = lambda tt: wind_x_mps(cfg, tt)  # noqa: E731
        rng = np.random.default_rng(dist["random_seed"])
    else:
        misalign_rad, wind, rng = 0.0, (lambda tt: 0.0), None
    imu = Imu(cfg, theta0_rad=theta0, noisy=disturbances, rng=rng)

    def thrust_angle(tt):
        """Where the thrust really points: servo angle + any misalignment of the motor."""
        return servo.angle_at(tt) + misalign_rad

    dt_ctrl = 1.0 / cfg["controller"]["control_rate_hz"]
    max_step = cfg["sim"]["physics_max_step_s"]
    t_end = cfg["sim"]["max_time_s"]
    if stop_after_burnout_s is not None:
        t_end = min(t_end, motor.burn_time_s + stop_after_burnout_s)

    def hit_ground(t, yy):
        return yy[1] - ground + 1e-6
    hit_ground.terminal = True
    hit_ground.direction = -1

    log = {k: [] for k in ["t_s", "state", "theta_est_deg", "gyro_degps", "cmd_deg", "servo_deg"]}
    t = 0.0
    k_tick = 0  # control tick counter: tick k happens at t = k * dt_ctrl
    cmd_deg = 0.0
    landed = False
    while t < t_end - 1e-12 and not landed:
        # 1. Control tick: estimate -> PID -> command (sent now, arrives after the delay)
        if abs(t - k_tick * dt_ctrl) < 1e-9:
            theta_est_deg = np.degrees(imu.theta_est_rad)
            gyro_degps = np.degrees(imu.last_gyro_radps)
            if t < motor.burn_time_s:
                cmd_deg = pid.update(theta_est_deg, gyro_degps, dt_ctrl)
            else:
                cmd_deg = 0.0
            servo.command(t, np.radians(cmd_deg))
            log["t_s"].append(t)
            log["state"].append(y.copy())
            log["theta_est_deg"].append(theta_est_deg)
            log["gyro_degps"].append(gyro_degps)
            log["cmd_deg"].append(cmd_deg)
            log["servo_deg"].append(np.degrees(servo.angle_at(t)))
            k_tick += 1

        # 2. Commands that have finished their trip through the delay start the servo moving.
        servo.deliver_arrived(t)

        # 3. Physics up to the next interesting moment.
        t_next = min(k_tick * dt_ctrl, servo.next_arrival_s(), t_end)
        sol = solve_ivp(lambda tt, yy: planar_derivatives(tt, yy, cfg, motor, thrust_angle(tt), wind(tt)),
                        (t, t_next), y, method="RK45", max_step=max_step, events=hit_ground,
                        dense_output=True, rtol=1e-8, atol=1e-9)
        # 4. IMU samples inside this stretch.
        imu.process(sol.t[-1], lambda tt: sol.sol(tt)[5])
        y = sol.y[:, -1]
        landed = sol.status == 1
        t = sol.t[-1] if landed else t_next

    # Final sample so the record ends where the flight ends.
    log["t_s"].append(t)
    log["state"].append(y.copy())
    log["theta_est_deg"].append(np.degrees(imu.theta_est_rad))
    log["gyro_degps"].append(np.degrees(imu.last_gyro_radps))
    log["cmd_deg"].append(cmd_deg)
    log["servo_deg"].append(np.degrees(servo.angle_at(t)))

    tt = np.array(log["t_s"])
    Y = np.array(log["state"]).T
    res = _planar_outputs(tt, Y, cfg, motor, lambda _t: 0.0, wind)
    del res["torque_Nm"]  # (computed with a zero gimbal there; not meaningful here)
    res["wind_mps"] = np.array([wind(ti) for ti in tt])
    res["misalignment_deg"] = float(np.degrees(misalign_rad))
    for k in ["theta_est_deg", "gyro_degps", "cmd_deg", "servo_deg"]:
        res[k] = np.array(log[k])
    res["max_gimbal_deg"] = cfg["tvc"]["max_gimbal_deg"]
    res["theta0_deg"] = theta0_deg
    res["landed"] = landed
    return res


def flight_metrics(res: dict, settle_band_deg: float = 1.0) -> dict:
    """Numbers that summarize how well the controller did during the powered flight."""
    t = res["t_s"]
    burn = t <= res["burnout_time_s"]
    theta = np.abs(res["theta_deg"][burn])
    # Settling is judged on the controller's OWN estimate: that is what it is trying to
    # hold at zero. (The true tilt also includes gyro-bias drift, which no gain can fix.)
    est = np.abs(res["theta_est_deg"][burn])
    outside = np.nonzero(est > settle_band_deg)[0]
    settle = float(t[burn][outside[-1]]) if len(outside) else 0.0
    servo = np.abs(res["servo_deg"][burn])
    return {
        "max_tilt_deg": float(np.max(theta)),
        "tilt_at_burnout_deg": float(res["theta_deg"][burn][-1]),
        # last time the estimated tilt was outside the band (0 = never left it)
        "settling_time_s": settle,
        # fraction of the burn the gimbal spent pinned against its limit
        "saturation_fraction": float(np.mean(servo >= res["max_gimbal_deg"] - 1e-6)),
        "rms_gimbal_deg": float(np.sqrt(np.mean(res["servo_deg"][burn] ** 2))),
        "drift_at_burnout_m": float(res["x_m"][burn][-1]),
        "apogee_m": float(np.max(res["z_m"])),
    }


def main_tvc(cfg: dict) -> Path:
    out = make_output_dir("tvc", cfg)
    nominal = run_closed_loop(cfg, theta0_deg=0.0)
    tilted = run_closed_loop(cfg, theta0_deg=3.0)
    open_tilted = run_open_loop(cfg, 0.0, state0=[0, cfg["environment"]["launch_altitude_m"],
                                                  0, 0, np.radians(3.0), 0])
    plots.plot_closed_loop([nominal, tilted], open_tilted, out)
    c = cfg["controller"]
    lines = [f"Gains: kp={c['kp']} ki={c['ki']} kd={c['kd']}  "
             f"(control {c['control_rate_hz']:g} Hz, IMU {cfg['sensors']['imu_rate_hz']:g} Hz)"]
    for name, r in [("starts vertical", nominal), ("starts tilted 3 deg", tilted)]:
        m = flight_metrics(r)
        lines.append(f"  {name:20s}: max tilt {m['max_tilt_deg']:.2f} deg, settles (<1 deg) by "
                     f"{m['settling_time_s']:.2f} s, saturated {100 * m['saturation_fraction']:.0f}% "
                     f"of burn, apogee {m['apogee_m']:.0f} m, drift at burnout {m['drift_at_burnout_m']:.1f} m")
    lines.append(f"  open loop, tilted 3 deg: apogee {np.max(open_tilted['z_m']):.0f} m, "
                 f"lands {open_tilted['x_m'][-1]:.0f} m downrange")
    text = "\n".join(lines)
    print(text)
    (out / "summary.txt").write_text(text + "\n")
    print(f"Saved to {out}")
    return out


def main_disturbed(cfg: dict) -> Path:
    out = make_output_dir("disturbed", cfg)
    perfect = run_closed_loop(cfg, disturbances=False)
    bad = run_closed_loop(cfg, disturbances=True)
    plots.plot_disturbed(perfect, bad, out)
    c, d = cfg["controller"], cfg["disturbances"]
    m = flight_metrics(bad)
    text = "\n".join([
        f"Gains: kp={c['kp']} ki={c['ki']} kd={c['kd']}",
        f"Bad day: misalignment {d['thrust_misalignment_deg']} deg, wind {d['wind_steady_mps']} m/s "
        f"+ {d['gust_peak_mps']} m/s gust at {d['gust_start_s']} s, gyro noise "
        f"{cfg['sensors']['gyro_noise_std_degps']} deg/s, bias {cfg['sensors']['gyro_bias_degps']} deg/s",
        f"  max true tilt {m['max_tilt_deg']:.2f} deg, tilt at burnout {m['tilt_at_burnout_deg']:.2f} deg, "
        f"IMU error at burnout {bad['theta_est_deg'][bad['t_s'] <= bad['burnout_time_s']][-1] - m['tilt_at_burnout_deg']:.2f} deg",
        f"  gimbal saturated {100 * m['saturation_fraction']:.0f}% of burn, RMS gimbal {m['rms_gimbal_deg']:.2f} deg",
        f"  apogee {np.max(bad['z_m']):.0f} m (perfect day {np.max(perfect['z_m']):.0f} m), "
        f"lands {bad['x_m'][-1]:.1f} m downrange",
    ])
    print(text)
    (out / "summary.txt").write_text(text + "\n")
    print(f"Saved to {out}")
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description="TVC rocket simulator")
    parser.add_argument("mode", choices=["vertical", "openloop", "tvc", "disturbed"], help="which simulation to run")
    parser.add_argument("--config", default=None, help="path to rocket.yaml")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    if args.mode == "vertical":
        main_vertical(cfg)
    elif args.mode == "openloop":
        main_openloop(cfg)
    elif args.mode == "tvc":
        main_tvc(cfg)
    elif args.mode == "disturbed":
        main_disturbed(cfg)


if __name__ == "__main__":
    main()
