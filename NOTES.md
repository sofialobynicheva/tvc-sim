# Build notes and decisions

These are the choices I made while building milestones 1-4 unattended. Each one is something
you may want to change. Placeholder numbers are marked `TODO` in `config/rocket.yaml`.

## General
- **Python 3.9** (the macOS system python) in `.venv/`. Setup: `python3 -m venv .venv && .venv/bin/pip install -r requirements.txt`.
- **Code layout:** the plan's modules live in the `tvcsim/` package. Run things with `python -m tvcsim.<module>` from the repo root.
- **Plots:** every run writes to `output/<timestamp>_<mode>/` (gitignored, as the plan says) with `config_used.yaml`. Because you asked me to commit the plots, I also copy one snapshot per milestone into `docs/plots/mN/`, which *is* committed so you can look at it on GitHub.
- **Secrets:** `.env` is gitignored. `tools/notify_discord.sh "msg" img.png ...` posts to the webhook in `.env`. It's a helper for this unattended build, not part of the sim.
- **Units:** SI everywhere. Angles in the YAML are in degrees (key names end in `_deg`) because that's how servo specs are written. The code converts them to radians.
- **Positions along the rocket** are measured from the nose tip toward the tail (the same convention as OpenRocket and the Fusion CG readout, if you put your origin at the nose).

## Milestone 1: basics
- **Placeholder motor:** I did *not* download a real motor file. `motors/PLACEHOLDER_F15.eng` is a hand-made curve shaped roughly like a 29 mm F-class motor (51 N·s, 3.45 s burn, 60 g propellant). It is clearly labeled as fake. Replace it with your real `.eng` from thrustcurve.org.
- **Placeholder rocket:** 0.60 kg dry, 0.80 m long, 76 mm diameter, dry CG 0.45 m from the nose, Cd 0.5. Together with the motor, liftoff mass is about 0.70 kg, so the thrust-to-weight ratio is about 2 on average and about 3.7 at peak.
- **Propellant burn model:** propellant mass decreases in proportion to the impulse delivered so far (the standard OpenRocket/RockSim assumption).
- **Air density** is constant at 1.225 kg/m³. At a few hundred meters it changes by under 3%.
- **Launch pad:** while the thrust is below the weight, the pad holds the rocket still. With no launch rail, the rocket just sits there until the thrust exceeds its weight.
- **No parachute:** the 1D flight runs from ignition until the rocket hits the ground, so the descent is ballistic. Recovery isn't in the plan.
- **Sanity check result (placeholder numbers):** apogee is 141 m (175 m without drag), max velocity is 38.5 m/s at burnout, and peak acceleration is 2.7 g. That's reasonable for an F motor on a 0.7 kg rocket.

## Milestone 2: 2D pitch plane
- **Coordinates:** x is downrange, z is up. θ is the tilt from vertical, positive toward +x. q = dθ/dt.
- **Gimbal sign:** a *positive* gimbal angle turns the nose toward *positive* θ. The controller in M3 uses the same convention.
- **Placeholder mass properties:** dry pitch inertia 0.035 kg·m² (about what a uniform 0.8 m, 0.6 kg tube gives), gimbal pivot 0.70 m from the nose. That puts it about 0.21 m behind the liftoff CG. The total inertia includes the motor, treated as a uniform rod and added with the parallel axis theorem, so the inertia and CG both change as the propellant burns.
- **Aerodynamics: superseded by "Better aero" below.** Originally: the plan lists only drag, so drag is the only aero force. It acts opposite the rocket's velocity *through the air* and is applied at the **center of pressure** (`rocket.cp_from_nose_m`), so it makes a torque whenever the rocket flies at an angle of attack. I put the placeholder CP *ahead* of the CG (0.35 m), as for a finless TVC rocket, which makes it slightly aerodynamically unstable. A real body also produces a *normal (lift) force* that is usually larger than this drag-at-an-angle effect. I left that out because it isn't in the plan. Adding a `CNα` term would be a small change if you want it.
- **Also not modeled:** jet damping (a small stabilizing effect from the exhaust carrying away angular momentum), aerodynamic pitch damping, and wind. Wind arrives in M4; the code path for it already exists.
- **Launch pad:** the rocket is held still (rotation included) until the thrust exceeds its weight. There's no launch rail.
- **Open-loop result:** with the gimbal at 0° it flies straight up and matches the 1D sim exactly. Even 0.25° frozen for the whole burn makes it tumble, so it lands 85 m downrange after reaching only 47 m. That's the "why TVC" plot.

## Milestone 3: TVC control
- **Loop structure (like real flight software):** the IMU runs at 500 Hz and the controller at 100 Hz. The physics integrator (scipy `solve_ivp`, RK45, max step 2 ms) runs between those events. Each servo command reaches the servo `servo_delay_s` after it's sent.
- **Servo model:** commands are clipped to ±max angle and arrive after a pure time delay. The servo then moves in a straight line at its rate limit and stops at the target. If a new command is within the deadband of the servo's *current* position, the servo ignores it. Because the straight-line motion is exact, the integrator can see the gimbal angle at any instant without needing a "servo time constant" (the plan didn't specify one).
- **Placeholder servo numbers:** ±5°, 300 °/s at the gimbal, 20 ms delay, 0.1° deadband. If your servo drives the gimbal through a linkage, enter the rate and deadband *at the gimbal*.
- **Attitude estimate:** gyro-only dead reckoning (integrating pitch rate). The estimate starts at the true pad tilt, as if the flight computer had leveled itself with its accelerometer before launch. There's no accelerometer model, since the plan didn't ask for one.
- **PID details:** the D term uses the gyro rate directly ("derivative on measurement"). Anti-windup clamps the integral at ±5 deg·s and stops it from growing while the command is saturated. Gains are dimensionless: degrees of gimbal per degree of tilt.
- **Controller turns off at burnout** and centers the gimbal, since there's no thrust to steer with. On real hardware you'd detect burnout with the accelerometer.
- **Starting gains (kp=0.8, ki=0.3, kd=0.15)** come from a hand calculation. Control authority is L·T/I ≈ 0.21 m × 15 N / 0.042 kg·m² ≈ 75 rad/s² per radian of gimbal. A ~8 rad/s natural frequency with damping 0.7 then gives kp ≈ ω²/75 ≈ 0.85 and kd ≈ 2ζω/75 ≈ 0.15 s. Milestone 4 refines them.
- **Extra test case (my addition):** "starts vertical, stays vertical" is a flat line if nothing disturbs the rocket. So I also run a case where it starts on a stand tilted 3°, which shows the controller actually correcting. I added no new physics for it, only an initial condition.
- **What you'll see:** a small limit cycle (±0.1° gimbal, ±0.5 °/s) after the rocket settles. That comes from the servo deadband, and real TVC rockets show it too.
- **Open-loop comparison:** with the 3° tilt and the gimbal centered, the rocket turns *away* from its velocity (CP ahead of CG) and lands 34 m on the *other* side. That's the aero instability at work, and it's another reason to fill in a real CP.

## Milestone 4: disturbances and tuning
- **Disturbances** (config `disturbances:` and `sensors:`; only used by `disturbed` runs and the sweep, so `tvc` stays the perfect-day Milestone 3 run):
  - *Wind:* horizontal, the same at every altitude: a steady wind plus one smooth "1 − cosine" gust (the standard gust shape in aircraft design). Placeholder: 2 m/s steady + a 3 m/s gust at t = 1.0 s lasting 0.5 s. Wind only matters through drag at the CP (see the M2 aero note), so it's probably *under*-modeled.
  - *Thrust misalignment:* a fixed angle added to the actual thrust direction (0.5°). The controller can't see it directly.
  - *Gyro:* white noise (0.1 °/s per sample) plus a constant bias (0.2 °/s). There is a fixed seed, so runs repeat exactly.
- **What disturbances teach (placeholder numbers):** the misalignment and the gust are easy for the controller. The **gyro bias is what limits accuracy**. Integrated, it becomes an angle error that grows steadily (0.2 °/s × 3.4 s ≈ 0.7°). The controller holds its *estimate* at zero, so the real rocket leans by that amount, and no choice of gains can fix it. In the Monte Carlo the 95th-percentile max tilt is about 1.75–1.85° for *every* candidate, almost all of it from bias. The fixes are better on-pad gyro calibration, or fusing the accelerometer or another sensor (not in the plan).
- **Settling time** is measured on the controller's *estimate*: the last time it was outside ±0.5° during the burn. The true tilt also contains bias drift that the gains can't affect.
- **Sweep score** (weights in `tuning:`): `max tilt + 1.0×settling time + 10×saturation fraction + 0.5×RMS gimbal`. Gain sets that pin the gimbal for more than 5% of the burn are rejected. These weights are judgment calls. Changing them changes which gains win.
- **Robustness to the servo (an important change I made along the way):** my first sweep scored only the nominal bad day and recommended kp=1.8, ki=0, kd=0.4. I checked that pick with a 40 ms servo delay (instead of the 20 ms placeholder) and it **oscillated, with the gimbal saturated 16% of the burn** (58% at 60 ms). Because the servo numbers are guesses, I changed two things:
  1. Each grid point also flies a **slow-servo case** (delay ×2.5, speed ×0.5) and keeps the worse score.
  2. Monte Carlo also randomizes servo delay (×1–2.5) and speed (×0.5–1). Candidates are ranked first by how many of the 50 flights saturate, then by the 95th-percentile score.

  Randomizing servo parameters goes slightly beyond "disturbances" in the plan, but I think it's the honest way to recommend gains while the hardware numbers are placeholders. The heatmaps show the reason: **Kd = 0.4 saturates the gimbal 30–50% of the time with a slow servo, at every Kp.**
- **Monte Carlo ranges:** misalignment ±1°, steady wind ±4 m/s, gust 0–5 m/s in either direction starting between 0.3 and 3.0 s, gyro bias ±0.5 °/s, servo delay and speed as above. 50 flights per candidate. Every candidate flies the same 50 days, so the comparison is fair.
- **Superseded by part 3 below (re-sweep after better aero + calibration).** Original M4 result: **recommended kp=1.2, ki=2.0, kd=0.25** (`docs/plots/m4/recommended_gains.yaml`). None of its 50 Monte Carlo flights saturated, its 95th-percentile score was 2.15, and its worst tilt was 1.82°. Caveats:
  - Ki = 2.0 is the **top of the grid**. Raising Ki from 1.0 to 2.0 only improved the p95 score from 2.55 to 2.15, which is small. I did not extend the grid further. A large integral mostly speeds up cancelling the misalignment, which the settling term rewards.
  - The top ~5 candidates are close to each other. Treat the answer as "kp ≈ 1–1.2, ki ≈ 1–2, kd ≈ 0.15–0.25" rather than a precise point.
  - I **did not change** the gains in `config/rocket.yaml` (still 0.8 / 0.3 / 0.15), so you can compare. Copy the recommendation in once you've looked at it, and **re-run the sweep after entering real rocket numbers**, because the answer depends on them.
- **Not modeled:** variation in rocket mass, inertia, CG or thrust between flights (Monte Carlo covers only disturbances and the servo), accelerometer, roll, and wind changing with altitude.
- **Coast phase:** after burnout the gimbal does nothing. With the CP ahead of the CG, the placeholder rocket starts tumbling during the coast (visible in the last 0.5 s of the disturbed plot). Real numbers, especially a real CP, will change this.
- **Speed:** a powered-flight run takes about 0.35 s. The full sweep runs 240 grid flights plus 350 Monte Carlo flights in about 25 s using all CPU cores (`--workers N` to limit).

## After M4, part 1: better aero (Barrowman CP + normal force)
- **New module `tvcsim/aero.py`.** The CP is now *computed* from the nose, body and fin geometry in `rocket.yaml -> aero:` (all TODO placeholders), instead of being typed in. `aero.cp_override_from_nose_m` still lets you force a value, for example from OpenRocket.
- **Normal ("lift") force added:** `N = q·A·CNα·sin(α)`, perpendicular to the body, applied at the CP alongside drag. I used `sin(α)` instead of `α` so the force stays bounded if the rocket tumbles. Past ~15° it's only a rough guess anyway.
- **Barrowman scope:** nose + fins only (classic Barrowman gives a straight body tube zero lift). It leaves out body lift (the Galejs correction), transitions/boattails and aerodynamic damping. Drag still acts along the airflow and the normal force is added on top. Compared with a proper axial/normal split this slightly double-counts at large angles; I judged that fine for small angles.
- **Placeholder shape:** 0.15 m ogive nose and **4 small fins** (root 80 mm, tip 40 mm, span 35 mm, sweep 40 mm, front edge 0.70 m from the nose). That gives CNα = 4.34/rad (nose 2.0 + fins 2.34) and CP = 0.428 m from the nose. Hand check: the fins give (1 + 0.038/0.073) × 16 × (0.035/0.076)² / (1 + √(1 + (2 × 0.0403/0.12)²)) = 2.34 at x = 0.733 m.
- **Stability margin** is printed on every run and saved as `stability.txt` in each run folder: **−0.85 calibers at liftoff and −0.54 at burnout** (unstable without TVC). The margin rises during the burn because the CG moves forward as propellant burns. I picked fins this small on purpose so the placeholder behaves like a typical TVC rocket. Set `fins.count: 0` for a finless one (margin ≈ −5.5 calibers).
- **Stability margin, in plain language:** margin = (CP − CG) / diameter. The CP is where the sideways air push acts; the CG is the balance point. If the push acts *behind* the balance point (positive margin), it straightens the rocket out like the feathers on a dart. If it acts *in front* (negative margin), any small angle grows and the rocket wants to flip. Model rockets without TVC aim for +1 to +2 calibers. A TVC rocket can fly at a negative margin, but the gimbal then has to fight the air as well as the disturbances. How hard depends on speed squared, so it's hardest right before burnout.
- **Effect on results:** wind now matters much more. The nominal bad-day max tilt with the starting gains went from **0.52° to 1.23°**, and the gimbal swings to −1.8° during the gust. Without control, the 3°-tilted rocket now reaches only 64 m (it reached 136 m with drag-only aero). The M2/M3/M4-disturbed plot snapshots were regenerated.

## After M4, part 2: pad gyro calibration
- **What it does** (`sensors.pad_calibration_s`, default 2 s; 0 turns it off): before launch the rocket is still, so every gyro reading is pure bias + noise. The flight computer averages 1000 readings (2 s at 500 Hz) and subtracts that average from every in-flight reading. Noise in the estimate shrinks like σ/√N, so 0.1 °/s of noise averages down to about 0.003 °/s.
- **What it can't remove:** the bias *shifting* between calibration and flight (temperature, launch vibration, motor heat). I added `sensors.gyro_bias_instability_degps` (placeholder 0.02 °/s, 1σ). Each flight draws a random shift of that size, which calibration can't see. Without this term calibration would look unrealistically perfect. Check your IMU's datasheet ("bias stability" or "turn-on to turn-on bias"), and re-measure on your real board if you can.
- **Calibration is now on by default**, because real flight software does it, so all `disturbed` runs and sweeps include it.
- **Result** (`python -m tvcsim.sweep --calibration-study`; starting gains 0.8/0.3/0.15, the same 50 random bad days with gyro bias up to ±0.5 °/s):

  | gyro setup | median max tilt | p95 max tilt | worst | p95 IMU error at burnout |
  |---|---|---|---|---|
  | no calibration | 1.32° | **2.62°** | 2.71° | 1.60° |
  | pad calibration (2 s) | 1.00° | **2.01°** | 2.25° | 0.13° |
  | perfect gyro (floor) | 1.03° | 1.99° | 2.26° | 0.01° |

  Calibration removes about **0.6° from the 95th-percentile tilt (−23%)** and about **92% of the attitude-estimate error**. That brings the controller essentially to the perfect-gyro floor. The 1.8° worst case you remembered came from the old drag-only aero. With the new normal force the same no-calibration case measures 2.62°, so the fair comparison is 2.62° → 2.01°.
- **What's left is wind, gusts and misalignment**, which the gains *can* affect. That makes the part 3 re-sweep more meaningful than the old one, where bias dominated.

## After M4, part 3: wider gain sweep
- **Grid widened** (Ki was on the edge at 2.0): Kp 0.3–2.5 (8 values), Kd 0.05–0.4 (7 values), **Ki 0–24** (10 values). That's 560 gain sets, each flown with the nominal and the slow servo. Monte Carlo went from 50 to **100** days per candidate, and the shortlist from 6 to **12**.
- **Why the shortlist grew:** on the first widened run (Ki up to 8) the answer landed on the edge again, at Ki = 8. I probed Ki = 5…32 directly with 100 Monte Carlo days each. The optimum is around **Ki ≈ 3–5**: it gets worse from 8 upward and **goes unstable at Ki ≈ 24–32** (63 of 100 flights saturate at kp 1.5, ki 32). The grid had picked the edge because its scores come from a single scenario and are noisy; the settling term jumps whenever the tilt crosses the 0.5° band. A longer shortlist lets Monte Carlo, not that noise, make the decision.
- **New recommendation: kp = 1.0, ki = 5.0, kd = 0.3** (`docs/plots/m4/recommended_gains.yaml`). All three are **inside** the grid. On 100 random bad days: 0 saturated flights, **p95 max tilt 0.86°**, worst 1.21°. The starting gains (0.8/0.3/0.15) score p95 2.09°, worst 2.54° on the same days. The next three candidates (1.0/3/0.3, 0.8/5/0.3, 0.8/3/0.3) are within about 0.1°, so the robust region is **kp 0.8–1.0, ki 3–5, kd 0.3**.
- **Why such a large Ki?** With pad calibration removing the bias drift, the remaining errors are slow pushes: misalignment, steady wind, and the normal force from the wind. Only the integral term cancels slow pushes, and the burn lasts just 3.4 s, so it has to work fast. Ki/Kp = 5 means it removes a steady error in roughly 0.2 s. The cost is a smaller stability margin, which you can see in the saturation map: as Ki rises, Kd has to rise too, and the safe region shrinks until it disappears around Ki = 24.
- **Kd = 0.4 is still rejected everywhere** (slow servo → oscillation), so the best Kd (0.3) is right next to a cliff. Measuring your real servo delay is the most valuable next step for tuning.
- **Calibration with the new gains** (`--calibration-study --gains 1.0,5.0,0.3`, 100 days): no calibration p95 1.72° / worst 2.87° → with calibration **p95 0.86° / worst 1.21°** (perfect gyro 0.84° / 1.30°). With better gains, calibration **halves** the tail, because bias drift becomes the biggest error left once the gains handle the rest.
- **Heatmaps are now three figures** (`m4_sweep_score.png`, `m4_sweep_max_tilt.png`, `m4_sweep_saturation.png`) with one Kp×Kd panel per Ki. The cyan box marks the best single-scenario grid point and the ★ marks the Monte Carlo pick.
- `config/rocket.yaml` gains are **still 0.8 / 0.3 / 0.15**, as you asked. The recommendation lives only in `recommended_gains.yaml`.
- Full sweep time: ~3.5 min on 11 cores (1120 grid flights + 1300 Monte Carlo flights).

## Milestone 5: 3D
- **New files:** `tvcsim/dynamics3d.py` (quaternions, 3D forces, Euler's equations) and `tvcsim/sim3d.py` (the loop, plots, animation), plus `Imu3D` in `sensors.py`. The 2D code is untouched, and the sweep and Monte Carlo are still 2D.
- **Frames:** world x = east (the 2D sim's downrange), y = north, z = up. Body z = the long axis pointing at the nose. **A quaternion stores the attitude** instead of angles, because pitch/yaw/roll angles hit gimbal lock exactly when the rocket points straight up.
- **Rotation:** Euler's equations `I·ω̇ = τ − ω × (I·ω)` with `I = diag(I_lat, I_lat, I_roll)`. Roll inertia is the dry value plus the motor treated as a solid cylinder. As in 2D, the dI/dt term from the burning motor is left out.
- **Roll ("simply modeled"):** roll inertia and gyroscopic coupling are included, but nothing creates a roll torque (no fin cant, thrust through the axis), so roll rate stays 0. There's no roll control.
- **Two-axis gimbal:** angles about body x and body y. Thrust direction in the body frame is `(−sin δy, sin δx, √(1 − sin²δx − sin²δy))`. The limits are square (each axis ±5° independently, like two separate servos). δy is exactly the 2D gimbal angle.
- **Controller:** two independent PIDs, one per body axis, each fed the tilt about its own axis measured in the body frame, so it stays correct at any roll angle. They use the same gains. Two independent loops are standard for model TVC near vertical with no roll.
- **3D gyro:** each axis has its own noise; the bias has the configured size with a random sign per axis. There's pad calibration plus a post-calibration shift, and the attitude estimate integrates the quaternion at 500 Hz.
- **New 3D-only config:** `disturbances.wind_direction_deg` (45°, blowing toward the north-east) and `thrust_misalignment_direction_deg` (30°). The 2D sim ignores both.
- **Validation:** confined to the x-z plane (tilt only about y, wind toward +x, misalignment about y, no gyro errors), the 3D sim matches the 2D sim to **< 0.0001°**, both from a tilted start and on a disturbed day. Torque-free tumbling conserves world-frame angular momentum to 1e-8. These are tests in `tests/test_m5_3d.py`.
- **Results (placeholder rocket):**

  | run | starting gains 0.8 / 0.3 / 0.15 | recommended 1.0 / 5.0 / 0.3 |
  |---|---|---|
  | starts tilted (2°, 3°), perfect day | back under 0.5° by ~0.45 s, tilt at burnout 0.07° | tilt at burnout 0.10° |
  | 3D bad day (wind to NE, misalignment 30°) | max tilt **1.33°** | max tilt **0.37°** |
- **Landing points aren't meaningful yet:** after burnout the placeholder rocket is aerodynamically unstable (margin −0.54) and starts tumbling, so where it comes down depends on how it tumbles. In reality a parachute would deploy around apogee. Recovery isn't in the plan.
- **Animation** (`m5_animation.gif`, ~0.9 MB): the rocket is drawn 15× longer than it is, its tilt is exaggerated 5×, and the red line shows the thrust direction (also exaggerated). Without the exaggeration a 0.8 m rocket at 1° tilt on a 140 m flight looks like a dot. The flight path itself is to scale. It runs from ignition to 1 s past apogee.
- **Speed:** a 3D flight to the ground takes ~1.5 s, and the GIF takes ~10 s to render.

## How to run
```
.venv/bin/python -m pytest                    # all tests (~35 s)
.venv/bin/python -m tvcsim.sim vertical       # M1
.venv/bin/python -m tvcsim.sim openloop       # M2
.venv/bin/python -m tvcsim.sim tvc            # M3
.venv/bin/python -m tvcsim.sim disturbed      # M4: one bad-day flight
.venv/bin/python -m tvcsim.sweep              # M4: gain sweep + Monte Carlo (--quick for a smoke test)
.venv/bin/python -m tvcsim.sweep --calibration-study [--gains 1.0,5.0,0.3]   # pad calibration: off / on / perfect
.venv/bin/python -m tvcsim.sim3d [--gains 1.0,5.0,0.3] [--no-animation]       # M5: 3D plots + GIF
```
