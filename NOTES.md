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
- **Aerodynamics (a simplification you should know about):** the plan lists only drag, so drag is the only aero force. It acts opposite the rocket's velocity *through the air* and is applied at the **center of pressure** (`rocket.cp_from_nose_m`), so it makes a torque whenever the rocket flies at an angle of attack. I put the placeholder CP *ahead* of the CG (0.35 m), as for a finless TVC rocket, which makes it slightly aerodynamically unstable. A real body also produces a *normal (lift) force* that is usually larger than this drag-at-an-angle effect. I left that out because it isn't in the plan. Adding a `CNα` term would be a small change if you want it.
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
