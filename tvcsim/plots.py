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
