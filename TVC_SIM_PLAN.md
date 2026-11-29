# TVC Rocket Flight Simulator: plan

A Python simulator for my thrust vector controlled (TVC) model rocket. It lets me tune the control system (PID gains, servo limits) in software before flying real hardware. This file is the source of truth. Build it one milestone at a time.

## Why
- Tune TVC gains safely in sim instead of crashing rockets.
- Understand how the servo speed and gimbal limits, sensor noise, wind, and thrust misalignment affect stability.
- Portfolio and transfer-application project: real engineering workflow (model → simulate → tune → validate).

## Rocket config
All rocket numbers live in `config/rocket.yaml`. Nothing is hardcoded. Fill these from my Fusion CAD (Inspect → Properties gives mass, center of gravity, and moments of inertia) and the motor's data sheet:
- dry mass, length, diameter
- center of gravity (CG) and where the thrust acts (gimbal pivot location)
- moments of inertia (pitch/yaw, roll)
- motor: load the thrust curve from a standard `.eng` file (from thrustcurve.org); include propellant mass so mass and CG change as it burns
- drag coefficient (estimate is fine; make it easy to change)
- TVC mount: max gimbal angle (e.g. ±5°), servo rate limit (deg/s), servo delay, deadband
- sensors: IMU rate, gyro noise and bias, control loop rate

Ship `rocket.yaml` with clearly marked TODO placeholder values so it runs before I fill in real numbers.

## Milestones (finish one, stop, show me plots, let me test)
1. **Basics:** project structure, config loader, `.eng` thrust curve loader, 1D vertical flight (altitude, velocity, acceleration vs time). Sanity check: apogee and max velocity are reasonable for the motor.
2. **2D pitch plane:** rigid body with position, velocity, pitch angle, and pitch rate. Forces: thrust (at a gimbal angle), gravity, drag. Open-loop test: a fixed small gimbal angle should make it tip over (shows why TVC is needed).
3. **TVC control:** PID on pitch angle → gimbal command → servo model (rate limit, max angle, delay, deadband). Plots: pitch angle, gimbal command vs actual, trajectory. Starts vertical and stays vertical.
4. **Disturbances + tuning:** wind gusts, thrust misalignment, IMU noise/bias. A gain sweep tool (grid over Kp/Kd/Ki → max tilt, settling, actuator saturation) and Monte Carlo runs. Output a recommended set of gains.
5. **3D:** pitch + yaw with quaternions, two gimbal axes, roll ignored or simply modeled. 3D trajectory plot and a simple animation.
6. **Report:** README with the method, plots, and chosen gains, written so I can put it on my portfolio website. Note what would change when porting the controller to the real flight computer.

## Tech
- Python 3, numpy, scipy (integrator), matplotlib, pyyaml. Use a venv.
- Small, readable modules: `config.py`, `motor.py`, `dynamics.py`, `controller.py`, `actuator.py`, `sensors.py`, `sim.py`, `plots.py`, `sweep.py`.
- Fixed control-loop rate separate from the physics integrator step (like real flight software).
- Every run saves its plots to `output/` (gitignored) with the config used.
- Tests for the basics: thrust curve integrates to the motor's total impulse, free fall matches g, and no thrust means no change in rotation.

## Rules
- I want to understand this. Explain the physics and each file in plain language as you build, and keep code simple and commented.
- Units are SI everywhere, labeled in variable names or comments.
- Don't add features beyond this plan without asking.
- Stop after each milestone and tell me exactly how to run it and what the plots should look like.
