"""Plotting. Every function takes a results dict from sim.py and saves PNGs into a folder."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files, no window needed
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def _save(fig, out_dir: Path, name: str) -> Path:
    path = Path(out_dir) / name
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def plot_vertical(res: dict, out_dir: Path) -> list[Path]:
    """Milestone 1: thrust, altitude, velocity, acceleration vs time."""
    t = res["t_s"]
    fig, axes = plt.subplots(4, 1, figsize=(8, 10), sharex=True)
    axes[0].plot(t, res["thrust_N"], color="tab:red")
    axes[0].set_ylabel("Thrust (N)")
    axes[1].plot(t, res["z_m"])
    axes[1].set_ylabel("Altitude (m)")
    axes[2].plot(t, res["vz_mps"])
    axes[2].set_ylabel("Vertical velocity (m/s)")
    axes[3].plot(t, res["az_mps2"])
    axes[3].set_ylabel("Vertical accel (m/s²)")
    axes[3].set_xlabel("Time since ignition (s)")

    s = res["summary"]
    axes[1].plot(s["apogee_time_s"], s["apogee_m"], "ko")
    axes[1].annotate(f"apogee {s['apogee_m']:.0f} m @ {s['apogee_time_s']:.1f} s",
                     (s["apogee_time_s"], s["apogee_m"]), textcoords="offset points",
                     xytext=(8, -12))
    axes[2].plot(s["max_velocity_time_s"], s["max_velocity_mps"], "ko")
    axes[2].annotate(f"max {s['max_velocity_mps']:.1f} m/s",
                     (s["max_velocity_time_s"], s["max_velocity_mps"]),
                     textcoords="offset points", xytext=(8, -4))
    for ax in axes:
        ax.axvline(s["burnout_time_s"], color="gray", ls="--", lw=0.8)
        ax.grid(alpha=0.3)
    axes[0].set_title(f"1D vertical flight: {res['motor_name']} (dashed line = burnout)")
    return [_save(fig, out_dir, "m1_vertical_flight.png")]


def plot_open_loop(runs: list, out_dir: Path) -> list[Path]:
    """Milestone 2: pitch angle, pitch rate, and trajectory for several frozen gimbal angles."""
    fig, axes = plt.subplots(2, 1, figsize=(8, 7), sharex=True)
    for r in runs:
        label = f"gimbal {r['gimbal_deg']:g}°"
        axes[0].plot(r["t_s"], r["theta_deg"], label=label)
        axes[1].plot(r["t_s"], r["q_degps"], label=label)
    axes[0].set_ylabel("Pitch angle θ (deg from vertical)")
    axes[1].set_ylabel("Pitch rate q (deg/s)")
    axes[1].set_xlabel("Time since ignition (s)")
    axes[0].axhline(90, color="gray", ls=":", lw=0.8)
    axes[0].text(0.05, 92, "horizontal", color="gray", fontsize=8)
    for ax in axes:
        ax.axvline(runs[0]["burnout_time_s"], color="gray", ls="--", lw=0.8)
        ax.grid(alpha=0.3)
    axes[0].legend()
    axes[0].set_title("Open loop (no control): a tiny fixed gimbal angle tips the rocket over")
    p1 = _save(fig, out_dir, "m2_openloop_attitude.png")

    fig, ax = plt.subplots(figsize=(8, 7))
    for r in runs:
        ax.plot(r["x_m"], r["z_m"], label=f"gimbal {r['gimbal_deg']:g}°")
        burn = r["t_s"] <= r["burnout_time_s"]
        ax.plot(r["x_m"][burn][-1], r["z_m"][burn][-1], "k.", ms=6)
    ax.set_xlabel("Downrange x (m)")
    ax.set_ylabel("Altitude z (m)")
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(alpha=0.3)
    ax.legend()
    ax.set_title("Trajectories (black dot = burnout)")
    p2 = _save(fig, out_dir, "m2_openloop_trajectory.png")
    return [p1, p2]


def plot_closed_loop(runs: list, open_loop: dict | None, out_dir: Path) -> list[Path]:
    """Milestone 3: pitch angle, gimbal command vs actual, and trajectory with TVC on."""
    t_burn = runs[0]["burnout_time_s"]
    t_max = t_burn + 0.5
    colors = ["tab:blue", "tab:orange", "tab:green", "tab:purple"]

    fig, axes = plt.subplots(3, 1, figsize=(9, 10), sharex=True)
    for r, col in zip(runs, colors):
        lab = f"start tilt {r['theta0_deg']:g}°"
        axes[0].plot(r["t_s"], r["theta_deg"], color=col, label=f"{lab}: true")
        axes[0].plot(r["t_s"], r["theta_est_deg"], color=col, ls=":", label=f"{lab}: IMU estimate")
        axes[1].step(r["t_s"], r["cmd_deg"], where="post", color=col, alpha=0.5, lw=1,
                     label=f"{lab}: command")
        axes[1].plot(r["t_s"], r["servo_deg"], color=col, lw=1.8, label=f"{lab}: actual servo")
        axes[2].plot(r["t_s"], r["q_degps"], color=col, label=lab)
    if open_loop is not None:
        ol = open_loop["t_s"] <= t_max
        axes[0].plot(open_loop["t_s"][ol], open_loop["theta_deg"][ol], color="gray", ls="--",
                     label="open loop, start tilt 3° (for comparison)")
    lim = runs[0]["max_gimbal_deg"]
    for v in (lim, -lim):
        axes[1].axhline(v, color="red", ls=":", lw=0.8)
    axes[1].text(0.02, lim * 0.85, "gimbal limit", color="red", fontsize=8)
    axes[0].set_ylabel("Pitch angle θ (deg)")
    axes[0].set_ylim(-4, 12)
    axes[1].set_ylabel("Gimbal angle (deg)")
    axes[2].set_ylabel("Pitch rate q (deg/s)")
    axes[2].set_xlabel("Time since ignition (s)")
    for ax in axes:
        ax.axvline(t_burn, color="gray", ls="--", lw=0.8)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, loc="upper right")
    axes[0].set_xlim(0, t_max)
    axes[0].set_title("TVC on: PID holds the rocket vertical (dashed vertical line = burnout)")
    p1 = _save(fig, out_dir, "m3_tvc_attitude.png")

    fig, ax = plt.subplots(figsize=(8, 7))
    for r, col in zip(runs, colors):
        ax.plot(r["x_m"], r["z_m"], color=col, label=f"TVC on, start tilt {r['theta0_deg']:g}°")
    if open_loop is not None:
        ax.plot(open_loop["x_m"], open_loop["z_m"], color="gray", ls="--",
                label="TVC off, start tilt 3°")
    ax.set_xlabel("Downrange x (m)")
    ax.set_ylabel("Altitude z (m)")
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(alpha=0.3)
    ax.legend()
    ax.set_title("Trajectory with and without TVC")
    p2 = _save(fig, out_dir, "m3_tvc_trajectory.png")
    return [p1, p2]
