"""Aerodynamics: Barrowman center of pressure, normal (lift) force, and stability margin.

WHAT IS THE NORMAL FORCE?
When the rocket flies at an angle to the airflow (the "angle of attack", alpha), the air
pushes on it SIDEWAYS, perpendicular to the body. For small angles that push is
    N = q * A * CN_alpha * alpha          (q = 1/2 rho v^2, A = frontal area)
CN_alpha ("normal force slope", per radian) says how strongly each part of the rocket
reacts. Each part pushes at its own location; the CENTER OF PRESSURE (CP) is the single
point where the total push effectively acts.

BARROWMAN METHOD (James Barrowman, 1967; what OpenRocket and RockSim are based on)
gives CN_alpha and the CP location for each part from geometry alone:
  * nose cone: CN_alpha = 2, acting at a fixed fraction of the nose length
                (cone 2/3, ogive 0.466, parabolic 1/2)
  * body tube: 0 (a straight tube makes ~no lift at small angles in this method)
  * fins:      a formula using chord, span, sweep and fin count, plus a bonus for the
               body sitting between the fins ("fin-body interference")
CP = (sum of CN_alpha_i * X_i) / (sum of CN_alpha_i).

STABILITY MARGIN, in plain language
  margin (calibers) = (CP position - CG position) / body diameter
Think of a dart or a weathervane. If the CP is BEHIND the CG (positive margin), the
sideways air push acts behind the balance point, so when the nose swings off course the
air shoves the tail back in line: the rocket points itself into the wind by itself.
1-2 calibers is the classic "stable" range for a finned rocket.
If the CP is AHEAD of the CG (negative margin), the push acts in front of the balance
point, so any small angle gets BIGGER: the rocket wants to flip around. Many TVC rockets
are built like that on purpose (small or no fins) and rely on the gimbal to stay upright.
The CG moves forward as propellant burns, so the margin changes during flight.

Limitations (standard Barrowman): small angles of attack, subsonic, no body-lift
correction, no transitions/boattails, no aerodynamic damping. We use sin(alpha) instead of
alpha so the force stays bounded if the rocket tumbles; past ~15 deg it is only a rough guess.
"""
from __future__ import annotations

import numpy as np

NOSE_CP_FRACTION = {"cone": 2.0 / 3.0, "ogive": 0.466, "parabolic": 0.5}


def nose_component(cfg: dict) -> tuple[float, float]:
    """(CN_alpha, CP position from nose in m) of the nose cone."""
    nose = cfg["aero"]["nose"]
    shape = nose["shape"]
    if shape not in NOSE_CP_FRACTION:
        raise ValueError(f"nose shape must be one of {list(NOSE_CP_FRACTION)}, got {shape!r}")
    return 2.0, NOSE_CP_FRACTION[shape] * nose["length_m"]


def fin_component(cfg: dict) -> tuple[float, float]:
    """(CN_alpha, CP position from nose in m) of the whole fin set (Barrowman)."""
    f = cfg["aero"]["fins"]
    n = f["count"]
    if n == 0:
        return 0.0, 0.0
    d = cfg["rocket"]["diameter_m"]
    R = d / 2.0
    a = f["root_chord_m"]      # chord where the fin meets the body
    b = f["tip_chord_m"]       # chord at the outer edge
    s = f["span_m"]            # how far one fin sticks out from the body
    m = f["sweep_m"]           # axial distance from root leading edge to tip leading edge
    x_root_le = f["root_leading_edge_from_nose_m"]

    # Length of the line joining the middles of the root and tip chords.
    l_mid = np.sqrt(s ** 2 + (m + b / 2.0 - a / 2.0) ** 2)
    interference = 1.0 + R / (s + R)
    cn = interference * (4.0 * n * (s / d) ** 2) / (1.0 + np.sqrt(1.0 + (2.0 * l_mid / (a + b)) ** 2))
    x = x_root_le + m * (a + 2.0 * b) / (3.0 * (a + b)) + ((a + b) - a * b / (a + b)) / 6.0
    return float(cn), float(x)


def barrowman(cfg: dict) -> dict:
    """Total CN_alpha (per rad) and CP location (m from nose), plus the parts."""
    cn_n, x_n = nose_component(cfg)
    cn_f, x_f = fin_component(cfg)
    cn = cn_n + cn_f
    x_cp = (cn_n * x_n + cn_f * x_f) / cn
    override = cfg["aero"].get("cp_override_from_nose_m")
    if override is not None:  # e.g. a CP you trust more, from OpenRocket or a wind tunnel
        x_cp = float(override)
    return {"cn_alpha_per_rad": cn, "cp_from_nose_m": x_cp,
            "nose": {"cn_alpha": cn_n, "x_m": x_n}, "fins": {"cn_alpha": cn_f, "x_m": x_f}}


def stability_margin_cal(cfg: dict, cg_from_nose_m: float) -> float:
    """(CP - CG) / diameter. Positive = stable (CP behind CG), negative = unstable."""
    return (barrowman(cfg)["cp_from_nose_m"] - cg_from_nose_m) / cfg["rocket"]["diameter_m"]


def stability_report(cfg: dict, motor) -> str:
    """One-paragraph stability printout used by every run."""
    from .dynamics import mass_properties  # local import avoids a circular import

    bw = barrowman(cfg)
    cg0 = mass_properties(cfg, motor, 0.0)["cg_from_nose_m"]
    cg1 = mass_properties(cfg, motor, motor.burn_time_s)["cg_from_nose_m"]
    m0, m1 = stability_margin_cal(cfg, cg0), stability_margin_cal(cfg, cg1)

    def word(m):
        if m < 0:
            return "UNSTABLE without TVC (CP ahead of CG)"
        if m < 1:
            return "marginally stable"
        return "stable"
    return (f"Stability (Barrowman): CP {bw['cp_from_nose_m']:.3f} m from nose, "
            f"CN_alpha {bw['cn_alpha_per_rad']:.2f}/rad\n"
            f"  liftoff:  CG {cg0:.3f} m -> margin {m0:+.2f} calibers ({word(m0)})\n"
            f"  burnout:  CG {cg1:.3f} m -> margin {m1:+.2f} calibers ({word(m1)})")


def angle_of_attack(v_air: np.ndarray, b: np.ndarray, n: np.ndarray) -> float:
    """Angle between the body axis and the airflow (rad), positive when the rocket is moving
    toward +n relative to the air (air hits it from the +n side)."""
    return float(np.arctan2(np.dot(v_air, n), np.dot(v_air, b)))
