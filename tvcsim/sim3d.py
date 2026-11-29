"""Milestone 5: 3D closed-loop flight, plots and animation.

Usage (from the repo root):
    python -m tvcsim.sim3d                       # tilted start + 3D bad day, plots + GIF
    python -m tvcsim.sim3d --gains 1.0,5.0,0.3   # same with other PID gains
    python -m tvcsim.sim3d --no-animation        # skip the GIF (faster)

Same loop as the 2D sim (sim.run_closed_loop): IMU at 500 Hz, control at 100 Hz, servo
delay/rate/deadband, physics integrated in between. In 3D there are two gimbal axes, so
there are two servos and two PID loops, one per body axis:
    gimbal about body x  <-  PID on the tilt about body x  (rate: gyro x)
    gimbal about body y  <-  PID on the tilt about body y  (rate: gyro y)
Treating the axes separately is standard for TVC model rockets: when the rocket is near
vertical and not rolling, the two axes barely interact.
"""
from __future__ import annotations

import argparse

import numpy as np
from scipy.integrate import solve_ivp

from . import plots
from .actuator import Servo
from .config import deep_merge, load_config
from .controller import PID
from .dynamics3d import (derivatives_3d, quat_from_axis_angle, quat_mul, tilt_angles_body,
                         total_tilt, wind_vector_mps)
from .motor import load_eng
from .sensors import Imu3D
from .sim import make_output_dir


def run_3d(cfg: dict, tilt0_deg=(0.0, 0.0), disturbances: bool = False,
           stop_after_burnout_s: float | None = None) -> dict:
    """3D flight with TVC. tilt0_deg = starting tilt (about body x, about body y) on the pad."""
    motor = load_eng(cfg["motor"]["eng_file"])
    ground = cfg["environment"]["launch_altitude_m"]
    q0 = quat_mul(quat_from_axis_angle([0, 1, 0], np.radians(tilt0_deg[1])),
                  quat_from_axis_angle([1, 0, 0], np.radians(tilt0_deg[0])))
    y = np.concatenate([[0.0, 0.0, ground], np.zeros(3), q0, np.zeros(3)])

    servo_x, servo_y = Servo(cfg), Servo(cfg)
    pid_x, pid_y = PID(cfg), PID(cfg)
    if disturbances:
        d = cfg["disturbances"]
        mis = np.radians(d["thrust_misalignment_deg"])
        psi = np.radians(d.get("thrust_misalignment_direction_deg", 0.0))
        mis_xy = (mis * np.sin(psi), mis * np.cos(psi))  # direction 0 = same as the 2D sim
        rng = np.random.default_rng(d["random_seed"])
    else:
        mis_xy, rng = (0.0, 0.0), None
    imu = Imu3D(cfg, q0, noisy=disturbances, rng=rng)

    dt_ctrl = 1.0 / cfg["controller"]["control_rate_hz"]
    t_end = cfg["sim"]["max_time_s"]
    if stop_after_burnout_s is not None:
        t_end = min(t_end, motor.burn_time_s + stop_after_burnout_s)

    def gimbal(tt):
        return (servo_x.angle_at(tt) + mis_xy[0], servo_y.angle_at(tt) + mis_xy[1])

    def rhs(tt, yy):
        return derivatives_3d(tt, yy, cfg, motor, gimbal(tt), wind_vector_mps(cfg, tt, disturbances))

    def hit_ground(tt, yy):
        return yy[2] - ground + 1e-6
    hit_ground.terminal = True
    hit_ground.direction = -1

    keys = ["t_s", "state", "est_tilt_x", "est_tilt_y", "cmd_x", "cmd_y", "servo_x", "servo_y"]
    log = {k: [] for k in keys}

    def record(t, y, cx, cy):
        ex, ey = tilt_angles_body(imu.q_est)
        log["t_s"].append(t)
        log["state"].append(y.copy())
        log["est_tilt_x"].append(np.degrees(ex))
        log["est_tilt_y"].append(np.degrees(ey))
        log["cmd_x"].append(cx)
        log["cmd_y"].append(cy)
        log["servo_x"].append(np.degrees(servo_x.angle_at(t)))
        log["servo_y"].append(np.degrees(servo_y.angle_at(t)))

    t, k_tick, landed = 0.0, 0, False
    cmd_x = cmd_y = 0.0
    while t < t_end - 1e-12 and not landed:
        if abs(t - k_tick * dt_ctrl) < 1e-9:  # control tick
            ex, ey = (np.degrees(a) for a in tilt_angles_body(imu.q_est))
            gx, gy, _ = np.degrees(imu.last_gyro)
            if t < motor.burn_time_s:
                cmd_x = pid_x.update(ex, gx, dt_ctrl)
                cmd_y = pid_y.update(ey, gy, dt_ctrl)
            else:
                cmd_x = cmd_y = 0.0
            servo_x.command(t, np.radians(cmd_x))
            servo_y.command(t, np.radians(cmd_y))
            record(t, y, cmd_x, cmd_y)
            k_tick += 1
        servo_x.deliver_arrived(t)
        servo_y.deliver_arrived(t)
        t_next = min(k_tick * dt_ctrl, servo_x.next_arrival_s(), servo_y.next_arrival_s(), t_end)
        sol = solve_ivp(rhs, (t, t_next), y, method="RK45", max_step=cfg["sim"]["physics_max_step_s"],
                        events=hit_ground, dense_output=True, rtol=1e-8, atol=1e-9)
        imu.process(sol.t[-1], lambda tt: sol.sol(tt)[10:13])
        y = sol.y[:, -1].copy()
        y[6:10] /= np.linalg.norm(y[6:10])  # keep the quaternion unit length
        landed = sol.status == 1
        t = sol.t[-1] if landed else t_next
    record(t, y, cmd_x, cmd_y)

    Y = np.array(log["state"])
    res = {k: np.array(v) for k, v in log.items() if k != "state"}
    res.update({"x_m": Y[:, 0], "y_m": Y[:, 1], "z_m": Y[:, 2], "v": Y[:, 3:6], "q": Y[:, 6:10],
                "omega_degps": np.degrees(Y[:, 10:13])})
    tilts = np.array([tilt_angles_body(q) for q in Y[:, 6:10]])
    res["tilt_x_deg"] = np.degrees(tilts[:, 0])
    res["tilt_y_deg"] = np.degrees(tilts[:, 1])
    res["tilt_total_deg"] = np.degrees([total_tilt(q) for q in Y[:, 6:10]])
    res["thrust_N"] = np.array([motor.thrust(ti) for ti in res["t_s"]])
    res["wind"] = np.array([wind_vector_mps(cfg, ti, disturbances) for ti in res["t_s"]])
    res.update({"burnout_time_s": motor.burn_time_s, "max_gimbal_deg": cfg["tvc"]["max_gimbal_deg"],
                "tilt0_deg": tilt0_deg, "disturbances": disturbances, "landed": landed})
    return res


def metrics_3d(res: dict) -> dict:
    burn = res["t_s"] <= res["burnout_time_s"]
    lim = res["max_gimbal_deg"] - 1e-6
    sat = (np.abs(res["servo_x"][burn]) >= lim) | (np.abs(res["servo_y"][burn]) >= lim)
    return {"max_tilt_deg": float(np.max(res["tilt_total_deg"][burn])),
            "tilt_at_burnout_deg": float(res["tilt_total_deg"][burn][-1]),
            "saturation_fraction": float(np.mean(sat)),
            "apogee_m": float(np.max(res["z_m"])),
            "landing_xy_m": (float(res["x_m"][-1]), float(res["y_m"][-1]))}


def main(argv=None):
    parser = argparse.ArgumentParser(description="3D TVC flight")
    parser.add_argument("--config", default=None)
    parser.add_argument("--gains", default=None, metavar="KP,KI,KD")
    parser.add_argument("--no-animation", action="store_true")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    if args.gains:
        kp, ki, kd = (float(v) for v in args.gains.split(","))
        cfg = deep_merge(cfg, {"controller": {"kp": kp, "ki": ki, "kd": kd}})
    out = make_output_dir("3d", cfg)

    tilted = run_3d(cfg, tilt0_deg=(2.0, 3.0))
    bad = run_3d(cfg, disturbances=True)
    plots.plot_3d_attitude([tilted, bad], ["perfect day, starts tilted (2°, 3°)", "3D bad day"], out)
    plots.plot_3d_trajectory([tilted, bad], ["perfect day, starts tilted", "3D bad day"], out)
    if not args.no_animation:
        print("Rendering animation (about a minute)...")
        plots.animate_3d(bad, out, title="3D bad day")

    c, d = cfg["controller"], cfg["disturbances"]
    lines = [f"Gains kp={c['kp']} ki={c['ki']} kd={c['kd']} (both axes)",
             f"3D bad day: wind {d['wind_steady_mps']} m/s + {d['gust_peak_mps']} m/s gust toward "
             f"{d.get('wind_direction_deg', 0)} deg, misalignment {d['thrust_misalignment_deg']} deg "
             f"toward {d.get('thrust_misalignment_direction_deg', 0)} deg, noisy gyro (calibrated)"]
    for name, r in [("starts tilted (2, 3) deg", tilted), ("3D bad day", bad)]:
        m = metrics_3d(r)
        lines.append(f"  {name:26s}: max tilt {m['max_tilt_deg']:.2f} deg, tilt at burnout "
                     f"{m['tilt_at_burnout_deg']:.2f} deg, saturated {100 * m['saturation_fraction']:.0f}%, "
                     f"apogee {m['apogee_m']:.0f} m, lands at ({m['landing_xy_m'][0]:.1f}, "
                     f"{m['landing_xy_m'][1]:.1f}) m")
    text = "\n".join(lines)
    print(text)
    (out / "summary.txt").write_text(text + "\n")
    print(f"Saved to {out}")
    return out


if __name__ == "__main__":
    main()
