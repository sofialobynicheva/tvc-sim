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
