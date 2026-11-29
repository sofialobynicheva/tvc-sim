"""Gain tuning: grid sweep over PID gains, then Monte Carlo on the best few.

Usage (from the repo root):
    python -m tvcsim.sweep            # full sweep + Monte Carlo (about a minute on a laptop)
    python -m tvcsim.sweep --quick    # tiny grid, 10 Monte Carlo runs (smoke test)
    python -m tvcsim.sweep --calibration-study   # how much pad gyro calibration helps

Step 1, grid sweep: for every Kp x Kd x Ki combination in `tuning:`, fly the nominal
  "bad day" (config `disturbances:`: misaligned motor, wind + gust, noisy and biased gyro)
  twice: once with the servo as configured, and once with a SLOW servo (delay and speed at
  the worst end of the Monte Carlo ranges). Score each flight (lower = better):
      score = max tilt (deg) + w_settle * settling time (s)
              + w_saturation * fraction of burn with gimbal pinned at its limit
              + w_effort * RMS gimbal angle (deg)
  Each gain set keeps the WORSE of its two flights. Gains that saturate the gimbal too
  often are rejected. (Without the slow-servo flight, the sweep favored aggressive gains
  that oscillate as soon as the servo is a bit laggier than the guess.)
Step 2, Monte Carlo: one bad day is not enough. A gain set can be lucky with that exact
  wind and noise. So the best few candidates (plus the gains currently in the config, as a
  baseline) each fly N random bad days. Each day also randomizes the servo's delay and speed,
  because those are uncertain. Every candidate sees the SAME N days, which makes the
  comparison fair.
Step 3, recommend: rank by how many of the N flights pinned the gimbal (fewer is better),
  then by the 95th-percentile score, i.e. whose bad days are least bad. Robustness beats
  the best average.
"""
from __future__ import annotations

import argparse
import csv
import itertools
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import yaml

from . import plots
from .config import deep_merge, load_config
from .sim import flight_metrics, make_output_dir, run_closed_loop


def score(m: dict, tuning: dict) -> float:
    return (m["max_tilt_deg"] + tuning["w_settle"] * m["settling_time_s"]
            + tuning["w_saturation"] * m["saturation_fraction"]
            + tuning["w_effort"] * m["rms_gimbal_deg"])


def fly(cfg: dict, gains: dict, keep_trace: bool = False) -> dict:
    """One disturbed powered flight with the given gains -> metrics (+ optional traces).

    Top-level function so worker processes can run it in parallel.
    """
    c = deep_merge(cfg, {"controller": gains})
    res = run_closed_loop(c, stop_after_burnout_s=0.2, disturbances=True)
    m = flight_metrics(res, settle_band_deg=cfg["tuning"]["settle_band_deg"])
    m["score"] = score(m, cfg["tuning"])
    m.update(gains)
    burn = res["t_s"] <= res["burnout_time_s"]
    m["imu_error_at_burnout_deg"] = float(res["theta_est_deg"][burn][-1] - res["theta_deg"][burn][-1])
    if keep_trace:
        m["trace"] = {k: res[k] for k in ("t_s", "theta_deg", "theta_est_deg", "servo_deg")}
    return m


def _fly_star(args):
    return fly(*args)


def run_many(jobs: list, workers: int | None) -> list:
    """Run (cfg, gains, keep_trace) jobs in parallel; results come back in job order."""
    with ProcessPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(_fly_star, jobs, chunksize=4))


def random_bad_days(cfg: dict, n: int, seed: int = 12345) -> list:
    """N random disturbance sets (config overrides) drawn from the `tuning:` ranges."""
    t = cfg["tuning"]
    rng = np.random.default_rng(seed)
    days = []
    for i in range(n):
        days.append({
            "disturbances": {
                "thrust_misalignment_deg": float(rng.uniform(-1, 1) * t["mc_misalignment_max_deg"]),
                "wind_steady_mps": float(rng.uniform(-1, 1) * t["mc_wind_steady_max_mps"]),
                "gust_peak_mps": float(rng.choice([-1, 1]) * rng.uniform(0, 1) * t["mc_gust_peak_max_mps"]),
                "gust_start_s": float(rng.uniform(*t["mc_gust_start_range_s"])),
                "random_seed": int(1000 + i),
            },
            "sensors": {"gyro_bias_degps": float(rng.uniform(-1, 1) * t["mc_gyro_bias_max_degps"])},
            "tvc": {
                "servo_delay_s": float(cfg["tvc"]["servo_delay_s"] * rng.uniform(*t["mc_servo_delay_scale"])),
                "servo_rate_limit_degps": float(cfg["tvc"]["servo_rate_limit_degps"]
                                                * rng.uniform(*t["mc_servo_rate_scale"])),
            },
        })
    return days


def gains_key(g: dict) -> tuple:
    return (round(g["kp"], 6), round(g["ki"], 6), round(g["kd"], 6))


def calibration_study(cfg: dict, workers: int | None, gains: dict | None = None) -> Path:
    """Fly the same random bad days three ways and compare the true tilt:
    no pad calibration, with pad calibration, and a perfect gyro (the floor)."""
    gains = gains or {k: cfg["controller"][k] for k in ("kp", "ki", "kd")}
    days = random_bad_days(cfg, cfg["tuning"]["monte_carlo_runs"])
    cases = {
        "no calibration": {"sensors": {"pad_calibration_s": 0.0}},
        f"pad calibration ({cfg['sensors']['pad_calibration_s']:g} s)":
            {"sensors": {"pad_calibration_s": max(cfg["sensors"]["pad_calibration_s"], 0.5)}},
        "perfect gyro (floor)": {"sensors": {"gyro_noise_std_degps": 0.0, "gyro_bias_degps": 0.0,
                                             "gyro_bias_instability_degps": 0.0,
                                             "pad_calibration_s": 0.0}},
    }
    out = make_output_dir("calibration", cfg)
    print(f"Calibration study: {len(cases)} cases x {len(days)} random bad days, gains {gains}")
    results = {}
    for name, over in cases.items():
        # Case settings go on top of each day, so they win over the day's random bias.
        jobs = [(deep_merge(deep_merge(cfg, day), over), gains, True) for day in days]
        results[name] = run_many(jobs, workers)
    plots.plot_calibration_study(results, out)

    lines = [f"Gains kp={gains['kp']} ki={gains['ki']} kd={gains['kd']}, {len(days)} random bad days "
             f"(gyro bias up to +/-{cfg['tuning']['mc_gyro_bias_max_degps']} deg/s, bias shift after "
             f"calibration {cfg['sensors']['gyro_bias_instability_degps']} deg/s 1-sigma)",
             "                               median   p95    worst   max tilt (deg)  |  p95 |IMU error| at burnout"]
    for name, runs in results.items():
        tilt = np.array([r["max_tilt_deg"] for r in runs])
        err = np.abs([r["imu_error_at_burnout_deg"] for r in runs])
        lines.append(f"  {name:28s} {np.median(tilt):6.2f} {np.percentile(tilt, 95):6.2f} "
                     f"{tilt.max():7.2f}                   |  {np.percentile(err, 95):5.2f}")
    text = "\n".join(lines)
    print(text)
    (out / "summary.txt").write_text(text + "\n")
    print(f"Saved to {out}")
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description="PID gain sweep + Monte Carlo")
    parser.add_argument("--config", default=None)
    parser.add_argument("--quick", action="store_true", help="tiny grid, 10 MC runs")
    parser.add_argument("--workers", type=int, default=None, help="parallel processes")
    parser.add_argument("--calibration-study", action="store_true",
                        help="compare no / pad / perfect gyro calibration instead of sweeping")
    parser.add_argument("--gains", default=None, metavar="KP,KI,KD",
                        help="gains for --calibration-study (default: the config's)")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    if args.calibration_study:
        gains = None
        if args.gains:
            kp, ki, kd = (float(v) for v in args.gains.split(","))
            gains = {"kp": kp, "ki": ki, "kd": kd}
        return calibration_study(cfg, args.workers, gains)
    tun = cfg["tuning"]
    if args.quick:
        cfg = deep_merge(cfg, {"tuning": {"kp_grid": [0.5, 1.2], "kd_grid": [0.1, 0.25],
                                          "ki_grid": [0.0, 0.3], "monte_carlo_runs": 10,
                                          "shortlist": 2}})
        tun = cfg["tuning"]
    out = make_output_dir("sweep", cfg)

    # ---- Step 1: grid sweep on the nominal bad day ----------------------------------
    grid = [{"kp": kp, "ki": ki, "kd": kd}
            for kp, ki, kd in itertools.product(tun["kp_grid"], tun["ki_grid"], tun["kd_grid"])]
    slow = deep_merge(cfg, {"tvc": {
        "servo_delay_s": cfg["tvc"]["servo_delay_s"] * max(tun["mc_servo_delay_scale"]),
        "servo_rate_limit_degps": cfg["tvc"]["servo_rate_limit_degps"] * min(tun["mc_servo_rate_scale"]),
    }})
    print(f"Grid sweep: {len(grid)} gain sets x (nominal servo, slow servo) on the nominal bad day...")
    nominal_runs = run_many([(cfg, g, False) for g in grid], args.workers)
    slow_runs = run_many([(slow, g, False) for g in grid], args.workers)
    sweep = [a if a["score"] >= b["score"] else b for a, b in zip(nominal_runs, slow_runs)]
    for m, a, b in zip(sweep, nominal_runs, slow_runs):
        m["score_nominal_servo"], m["score_slow_servo"] = a["score"], b["score"]
        m["saturation_fraction"] = max(a["saturation_fraction"], b["saturation_fraction"])
    for m in sweep:
        m["feasible"] = m["saturation_fraction"] <= tun["max_saturation_fraction"]

    fields = ["kp", "ki", "kd", "score", "score_nominal_servo", "score_slow_servo", "feasible", "max_tilt_deg", "settling_time_s",
              "saturation_fraction", "rms_gimbal_deg", "tilt_at_burnout_deg", "drift_at_burnout_m"]
    with open(out / "sweep_results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for m in sorted(sweep, key=lambda m: m["score"]):
            w.writerow(m)

    feasible = sorted([m for m in sweep if m["feasible"]], key=lambda m: m["score"])
    if not feasible:
        raise SystemExit("No gain set met the saturation limit; widen the grid or relax it.")
    shortlist = [{"kp": m["kp"], "ki": m["ki"], "kd": m["kd"]} for m in feasible[:tun["shortlist"]]]
    baseline = {k: cfg["controller"][k] for k in ("kp", "ki", "kd")}
    candidates = list(shortlist)
    if gains_key(baseline) not in {gains_key(g) for g in candidates}:
        candidates.append(baseline)

    # ---- Step 2: Monte Carlo ----------------------------------------------------------
    days = random_bad_days(cfg, tun["monte_carlo_runs"])
    print(f"Monte Carlo: {len(candidates)} candidates x {len(days)} random bad days...")
    jobs = [(deep_merge(cfg, day), g, True) for g in candidates for day in days]
    flat = run_many(jobs, args.workers)
    mc = {gains_key(g): flat[i * len(days):(i + 1) * len(days)] for i, g in enumerate(candidates)}

    # ---- Step 3: pick the most robust ------------------------------------------------
    stats = []
    for g in candidates:
        runs = mc[gains_key(g)]
        sc = np.array([r["score"] for r in runs])
        tilt = np.array([r["max_tilt_deg"] for r in runs])
        sat = np.array([r["saturation_fraction"] for r in runs])
        stats.append({
            **g,
            "is_baseline": gains_key(g) == gains_key(baseline),
            "p95_score": float(np.percentile(sc, 95)),
            "mean_score": float(np.mean(sc)),
            "p95_max_tilt_deg": float(np.percentile(tilt, 95)),
            "worst_max_tilt_deg": float(np.max(tilt)),
            "mean_saturation_pct": float(100 * np.mean(sat)),
            "runs_over_saturation_limit": int(np.sum(sat > tun["max_saturation_fraction"])),
        })
    # Rank: fewest flights that pin the gimbal first, then best 95th-percentile score.
    stats.sort(key=lambda s: (s["runs_over_saturation_limit"], s["p95_score"]))
    best = stats[0]
    rec = {k: best[k] for k in ("kp", "ki", "kd")}

    with open(out / "recommended_gains.yaml", "w") as f:
        yaml.safe_dump({"controller": rec,
                        "monte_carlo": {k: v for k, v in best.items() if k not in rec},
                        "note": "Tuned for PLACEHOLDER rocket numbers: do not copy into config/rocket.yaml yet. "
                                "Fill in the real numbers, re-run the sweep, then use its result."},
                       f, sort_keys=False)

    plots.plot_sweep_heatmaps(sweep, tun, out, recommended=rec)
    plots.plot_monte_carlo(stats, mc, gains_key, out)

    lines = ["Top 5 of the grid sweep (nominal bad day, worse of nominal/slow servo):",
             "    kp    ki    kd   score  max tilt  settle  sat%  rms gimbal"]
    for m in feasible[:5]:
        lines.append(f"  {m['kp']:4.2f}  {m['ki']:4.2f}  {m['kd']:4.2f}  {m['score']:6.2f}  "
                     f"{m['max_tilt_deg']:6.2f}°  {m['settling_time_s']:5.2f}s  "
                     f"{100 * m['saturation_fraction']:4.1f}  {m['rms_gimbal_deg']:5.2f}°")
    lines += ["", f"Monte Carlo ({len(days)} random bad days each), ranked by saturated flights, "
              "then 95th-percentile score:",
              "    kp    ki    kd   saturated runs  p95 score  p95 max tilt  worst tilt  mean sat%"]
    for s in stats:
        tag = "  <- current config" if s["is_baseline"] else ""
        lines.append(f"  {s['kp']:4.2f}  {s['ki']:4.2f}  {s['kd']:4.2f}  "
                     f"{s['runs_over_saturation_limit']:6d}/{len(days):<6d}  {s['p95_score']:8.2f}  "
                     f"{s['p95_max_tilt_deg']:10.2f}°  {s['worst_max_tilt_deg']:9.2f}°  "
                     f"{s['mean_saturation_pct']:8.1f}{tag}")
    lines += ["", f"RECOMMENDED: kp={rec['kp']}  ki={rec['ki']}  kd={rec['kd']}"]
    text = "\n".join(lines)
    print(text)
    (out / "summary.txt").write_text(text + "\n")
    print(f"Saved to {out}")
    return out


if __name__ == "__main__":
    main()
