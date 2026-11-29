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
