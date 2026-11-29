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


def _fit_ylim(ax, *arrays, pad=0.15):
    lo = min(np.min(a) for a in arrays)
    hi = max(np.max(a) for a in arrays)
    span = max(hi - lo, 1e-3)
    ax.set_ylim(lo - pad * span, hi + pad * span)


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


def plot_disturbed(perfect: dict, bad: dict, out_dir: Path) -> list[Path]:
    """Milestone 4: one flight on a perfect day vs the nominal bad day, same gains."""
    t_burn = bad["burnout_time_s"]
    fig, axes = plt.subplots(4, 1, figsize=(9, 12), sharex=True)
    axes[0].plot(bad["t_s"], bad["wind_mps"], color="tab:cyan")
    axes[0].set_ylabel("Wind (m/s)")
    axes[0].set_title(f"Bad day: wind + gust, {bad['misalignment_deg']:g}° thrust misalignment, "
                      "noisy biased gyro")
    axes[1].plot(perfect["t_s"], perfect["theta_deg"], color="gray", label="perfect day")
    axes[1].plot(bad["t_s"], bad["theta_deg"], color="tab:blue", label="bad day: TRUE tilt")
    axes[1].plot(bad["t_s"], bad["theta_est_deg"], color="tab:orange", ls="--",
                 label="bad day: what the IMU thinks")
    axes[1].set_ylabel("Pitch angle θ (deg)")
    axes[2].step(bad["t_s"], bad["cmd_deg"], where="post", color="tab:blue", alpha=0.4,
                 lw=1, label="command")
    axes[2].plot(bad["t_s"], bad["servo_deg"], color="tab:blue", label="actual servo")
    axes[2].axhline(-bad["misalignment_deg"], color="tab:red", ls=":", lw=1,
                    label="angle that cancels the misalignment")
    axes[2].set_ylabel("Gimbal (deg)")
    axes[3].plot(bad["t_s"], bad["gyro_degps"], color="tab:orange", lw=0.6, label="gyro reading")
    axes[3].plot(bad["t_s"], bad["q_degps"], color="tab:blue", label="true pitch rate")
    axes[3].set_ylabel("Pitch rate (deg/s)")
    axes[3].set_xlabel("Time since ignition (s)")
    for ax in axes:
        ax.axvline(t_burn, color="gray", ls="--", lw=0.8)
        ax.grid(alpha=0.3)
    for ax in axes[1:]:
        ax.legend(fontsize=8, loc="upper right")
    t_max = t_burn + 0.5
    axes[0].set_xlim(0, t_max)
    # Scale the y axes to the window shown (after burnout the uncontrolled coast can tumble).
    win = bad["t_s"] <= t_max
    _fit_ylim(axes[1], bad["theta_deg"][win], bad["theta_est_deg"][win], perfect["theta_deg"][perfect["t_s"] <= t_max])
    _fit_ylim(axes[3], bad["gyro_degps"][win], bad["q_degps"][win])
    p1 = _save(fig, out_dir, "m4_disturbed_flight.png")

    fig, ax = plt.subplots(figsize=(8, 7))
    ax.plot(perfect["x_m"], perfect["z_m"], color="gray", label="perfect day")
    ax.plot(bad["x_m"], bad["z_m"], color="tab:blue", label="bad day")
    ax.set_xlabel("Downrange x (m)")
    ax.set_ylabel("Altitude z (m)")
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(alpha=0.3)
    ax.legend()
    ax.set_title("Trajectory, TVC on")
    p2 = _save(fig, out_dir, "m4_disturbed_trajectory.png")
    return [p1, p2]


def plot_sweep_heatmaps(sweep: list, tuning: dict, out_dir: Path, recommended: dict | None = None) -> list[Path]:
    """Milestone 4: one figure per metric (score, max tilt, saturation); each figure has one
    Kp x Kd panel per Ki. Cyan box = best on the grid; white star = Monte Carlo pick."""
    kps, kds, kis = tuning["kp_grid"], tuning["kd_grid"], tuning["ki_grid"]
    lookup = {(m["kp"], m["ki"], m["kd"]): m for m in sweep}
    best = min((m for m in sweep if m["feasible"]), key=lambda m: m["score"])
    metrics = [("score", "Score (lower = better)", "viridis_r", 10.0, "m4_sweep_score.png"),
               ("max_tilt_deg", "Max tilt (deg)", "magma_r", 5.0, "m4_sweep_max_tilt.png"),
               ("saturation_fraction", "Gimbal saturated (% of burn)", "Reds", 0.5,
                "m4_sweep_saturation.png")]
    ncols = min(5, len(kis))
    nrows = int(np.ceil(len(kis) / ncols))
    paths = []
    for key, title, cmap, vmax, fname in metrics:
        fig, axes = plt.subplots(nrows, ncols, figsize=(3.6 * ncols + 1.2, 3.5 * nrows), squeeze=False,
                                 layout="constrained")
        for idx, ki in enumerate(kis):
            ax = axes[idx // ncols][idx % ncols]
            Z = np.array([[lookup[(kp, ki, kd)][key] for kp in kps] for kd in kds])
            im = ax.imshow(np.minimum(Z, vmax), origin="lower", cmap=cmap, vmin=0, vmax=vmax,
                           aspect="auto")
            for i, kd in enumerate(kds):
                for j, kp in enumerate(kps):
                    m = lookup[(kp, ki, kd)]
                    v = m[key]
                    txt = f"{100 * v:.0f}" if key == "saturation_fraction" else (
                        f"{v:.1f}" if v < 100 else ">99")
                    dark = min(v, vmax) > 0.6 * vmax
                    ax.text(j, i, txt, ha="center", va="center", fontsize=6,
                            color="red" if not m["feasible"] else ("white" if dark else "black"))
                    if m is best:
                        ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False,
                                                   ec="cyan", lw=2.5))
                    if recommended and (kp, ki, kd) == (recommended["kp"], recommended["ki"],
                                                        recommended["kd"]):
                        ax.plot(j + 0.3, i + 0.25, marker="*", color="white", mec="black", ms=10)
            ax.set_xticks(range(len(kps)), [f"{k:g}" for k in kps], fontsize=7)
            ax.set_yticks(range(len(kds)), [f"{k:g}" for k in kds], fontsize=7)
            ax.set_xlabel("Kp", fontsize=8)
            ax.set_ylabel("Kd", fontsize=8)
            ax.set_title(f"Ki = {ki:g}", fontsize=9)
        for idx in range(len(kis), nrows * ncols):
            axes[idx // ncols][idx % ncols].axis("off")
        fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.7,
                     label=f"{title} (color capped at {vmax:g}" +
                     (")" if key != "saturation_fraction" else " = 50%)"))
        fig.suptitle(f"{title}: nominal bad day, worse of nominal / slow servo.  "
                     "Red numbers = rejected (saturates).  Cyan box = best on grid.  "
                     "★ = recommended after Monte Carlo", fontsize=10)
        path = Path(out_dir) / fname
        fig.savefig(path, dpi=110)
        plt.close(fig)
        paths.append(path)
    return paths


def plot_monte_carlo(stats: list, mc: dict, gains_key, out_dir: Path) -> list[Path]:
    """Milestone 4: distribution of max tilt per candidate, and every flight of the winner."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    labels, data = [], []
    for s in stats:
        runs = mc[gains_key(s)]
        data.append([r["max_tilt_deg"] for r in runs])
        tag = "\n(current)" if s["is_baseline"] else ""
        labels.append(f"kp {s['kp']:g}\nki {s['ki']:g}\nkd {s['kd']:g}{tag}")
    axes[0].boxplot(data, whis=(5, 95))
    axes[0].set_xticks(range(1, len(labels) + 1), labels, fontsize=8)
    axes[0].set_ylabel("Max tilt during burn (deg)")
    axes[0].set_title("Monte Carlo: max tilt per candidate (whiskers 5-95%)\n"
                      "left = recommended (fewest saturated flights, then best 95th-pct score)")
    axes[0].grid(alpha=0.3, axis="y")

    best_runs = mc[gains_key(stats[0])]
    for r in best_runs:
        tr = r["trace"]
        axes[1].plot(tr["t_s"], tr["theta_deg"], color="tab:blue", alpha=0.25, lw=0.8)
    if not stats[0]["is_baseline"]:
        base = next(s for s in stats if s["is_baseline"])
        for r in mc[gains_key(base)]:
            tr = r["trace"]
            axes[1].plot(tr["t_s"], tr["theta_deg"], color="tab:gray", alpha=0.15, lw=0.6)
        axes[1].plot([], [], color="tab:gray", label="current config gains")
    axes[1].plot([], [], color="tab:blue", label="recommended gains")
    axes[1].set_xlabel("Time since ignition (s)")
    axes[1].set_ylabel("True pitch angle θ (deg)")
    axes[1].set_title(f"All {len(best_runs)} random bad days, powered flight")
    axes[1].grid(alpha=0.3)
    axes[1].legend()
    return [_save(fig, out_dir, "m4_monte_carlo.png")]


def plot_calibration_study(results: dict, out_dir: Path) -> list[Path]:
    """Pad calibration: max tilt distribution per case, and true-tilt traces off vs on."""
    names = list(results)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].boxplot([[r["max_tilt_deg"] for r in results[n]] for n in names], whis=(5, 95))
    axes[0].set_xticks(range(1, len(names) + 1), [n.replace(" (", "\n(") for n in names], fontsize=8)
    axes[0].set_ylabel("Max true tilt during burn (deg)")
    axes[0].set_title("Same random bad days, three gyro setups (whiskers 5-95%)")
    axes[0].grid(alpha=0.3, axis="y")
    for name, col in zip(names[:2], ["tab:red", "tab:blue"]):
        for r in results[name]:
            tr = r["trace"]
            axes[1].plot(tr["t_s"], tr["theta_deg"], color=col, alpha=0.2, lw=0.8)
        axes[1].plot([], [], color=col, label=name)
    axes[1].set_xlabel("Time since ignition (s)")
    axes[1].set_ylabel("True pitch angle θ (deg)")
    axes[1].set_title("True tilt on every bad day: gyro bias drift vs calibrated")
    axes[1].grid(alpha=0.3)
    axes[1].legend()
    return [_save(fig, out_dir, "calibration_study.png")]
