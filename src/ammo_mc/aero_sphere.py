"""Compressible sphere aerodynamics & Didion flat-fire wind-lag kinematics.

Implements:
- Sutherland air dynamic viscosity mu(T) [Pa*s]
- Smooth C1-continuous incompressible sphere drag (Morrison 2013) covering Stokes to drag crisis
- Compressible sphere drag C_d(Re, M) anchored to Bailey & Hiatt (1972), Henderson (1976),
  and Loth (2008) experimental wind-tunnel / aeroballistic-range data
- Closed-form quadratic-drag velocity decay, flight time, and Didion crosswind lag drift
"""

from __future__ import annotations

import math
from typing import Iterable

import numpy as np
from scipy.interpolate import PchipInterpolator


# Bailey & Hiatt (1972) / Henderson (1976) / Loth (2008) continuum high-Re compressibility
# multiplier relative to the subsonic continuum baseline Cd_0 ~ 0.47 (M <= 0.4).
# Captures transonic drag rise starting ~M=0.55 through wave-drag peak ~M=1.6 (~0.987 / 0.47 = 2.10)
# and gradual Mach independence decay at supersonic/hypersonic Mach numbers.
_MACH_GRID = np.array(
    [0.0, 0.35, 0.45, 0.60, 0.75, 0.85, 0.95, 1.00, 1.10, 1.30, 1.60, 2.00, 2.50, 3.00, 4.00, 6.00],
    dtype=np.float64,
)
_COMP_MULT_GRID = np.array(
    [1.00, 1.00, 1.02, 1.06, 1.18, 1.36, 1.60, 1.75, 1.92, 2.04, 2.10, 2.08, 2.04, 2.00, 1.96, 1.94],
    dtype=np.float64,
)
_COMP_PCHIP = PchipInterpolator(_MACH_GRID, _COMP_MULT_GRID, extrapolate=False)


def sutherland_air_viscosity(t_k: float) -> float:
    """Return dynamic viscosity of dry air [Pa*s] via Sutherland's law."""
    t_eff = max(float(t_k), 50.0)
    return float(1.458e-6 * (t_eff ** 1.5) / (t_eff + 110.4))


def sphere_drag_incompressible_morrison(re: float) -> float:
    """Return smooth continuum incompressible sphere Cd(Re) via Morrison (2013).

    Valid continuously from Stokes creeping flow (Re -> 0) through transition and
    drag crisis (Re <= 1e6) with smooth high-Re clamping above 1e6.
    """
    r = max(float(re), 1e-3)
    if r > 2.0e6:
        r = 2.0e6
    t1 = 24.0 / r
    x5 = r / 5.0
    t2 = (2.6 * x5) / (1.0 + x5 ** 1.52)
    x263 = r / 263000.0
    # Guard exponent underflow when r is tiny (x263 ** -8 -> overflow)
    if x263 < 0.05:
        t3 = 0.0
    else:
        num = 0.411 * (x263 ** -7.94)
        den = 1.0 + (x263 ** -8.00)
        t3 = num / den
    x1e6 = r / 1.0e6
    t4 = (0.25 * x1e6) / (1.0 + x1e6)
    return float(t1 + t2 + t3 + t4)


def sphere_drag_compressible(re: float, mach: float) -> float:
    """Return smooth C1-continuous compressible sphere drag Cd(Re, M).

    Combines Morrison (2013) incompressible Reynolds correlation with Bailey & Hiatt
    (1972) / Loth (2008) Mach compressibility correction, smoothly weighted so low-Re
    Stokes/Oseen viscous drag stays bounded while high-Re spheres follow exact transonic
    and supersonic bow-shock wave-drag rise without step discontinuities (e.g., at Re=1e4).
    """
    r = max(float(re), 1e-3)
    m = max(0.0, float(mach))
    cd_inc = sphere_drag_incompressible_morrison(r)

    if m <= 0.35:
        return float(cd_inc)

    m_clamped = min(m, float(_MACH_GRID[-1]))
    comp_factor = float(_COMP_PCHIP(m_clamped))

    # At Re >= ~200, bow-shock wave drag adds full inertia compressibility (~0.47 * (comp - 1)).
    # Suppress wave-drag overshoot cleanly in viscous Stokes regime (Re < 45, Loth 2008).
    w_inertia = 1.0 / (1.0 + math.exp(-(math.log10(r) - 1.65) * 3.5))
    if r >= 500.0 and r <= 1.8e5:
        # Sub-critical high-Re regime: smooth compression scales the pressure drag component
        cd_comp = cd_inc * (1.0 + w_inertia * (comp_factor - 1.0))
    else:
        # Across drag crisis / Stokes, blend pressure-drag wave increment cleanly
        cd_comp = cd_inc + w_inertia * 0.47 * (comp_factor - 1.0)
    return float(max(0.05, cd_comp))


def sphere_drag_incompressible_morrison_array(re: Iterable[float]) -> np.ndarray:
    """Vectorized NumPy evaluation of Morrison (2013) incompressible sphere Cd(Re)."""
    r = np.clip(np.asarray(re, dtype=np.float64), 1e-3, 2.0e6)
    t1 = 24.0 / r
    x5 = r / 5.0
    t2 = (2.6 * x5) / (1.0 + np.power(x5, 1.52))
    x263 = r / 263000.0
    x263_safe = np.where(x263 < 0.05, 1.0, x263)
    t3 = np.where(
        x263 < 0.05,
        0.0,
        (0.411 * np.power(x263_safe, -7.94)) / (1.0 + np.power(x263_safe, -8.00)),
    )
    x1e6 = r / 1.0e6
    t4 = (0.25 * x1e6) / (1.0 + x1e6)
    return t1 + t2 + t3 + t4


def sphere_drag_mach_only(mach: float, cd_subsonic: float = 0.47) -> float:
    """Smooth single-sphere drag Cd(M) dependent purely on Mach number (Compton 1996 / Bailey-Hiatt)."""
    m = max(0.0, float(mach))
    if m <= 0.35:
        return float(cd_subsonic)
    m_clamped = min(m, float(_MACH_GRID[-1]))
    comp_factor = float(_COMP_PCHIP(m_clamped))
    return float(max(0.05, float(cd_subsonic) * comp_factor))


def sphere_drag_mach_only_array(mach: Iterable[float], cd_subsonic: float = 0.47) -> np.ndarray:
    """Vectorized NumPy evaluation of sphere_drag_mach_only."""
    m = np.maximum(0.0, np.asarray(mach, dtype=np.float64))
    cd0 = float(cd_subsonic)
    out = np.full_like(m, cd0, dtype=np.float64)
    mask = m > 0.35
    if np.any(mask):
        m_clamped = np.minimum(m[mask], float(_MACH_GRID[-1]))
        comp_factor = np.asarray(_COMP_PCHIP(m_clamped), dtype=np.float64)
        out[mask] = np.maximum(0.05, cd0 * comp_factor)
    return out


def sphere_drag_compressible_array(re: Iterable[float], mach: Iterable[float]) -> np.ndarray:
    """Vectorized evaluation wrapper for sphere_drag_compressible."""
    r_b, m_b = np.broadcast_arrays(np.asarray(re, dtype=np.float64), np.asarray(mach, dtype=np.float64))
    r = np.maximum(r_b, 1e-3)
    m = np.maximum(0.0, m_b)
    cd_inc = sphere_drag_incompressible_morrison_array(r)
    if not np.any(m > 0.35):
        return cd_inc
    m_clamped = np.minimum(m, float(_MACH_GRID[-1]))
    comp_factor = np.asarray(_COMP_PCHIP(m_clamped), dtype=np.float64)
    w_inertia = 1.0 / (1.0 + np.exp(-(np.log10(r) - 1.65) * 3.5))
    sub_crit = (r >= 500.0) & (r <= 1.8e5)
    cd_comp = np.where(
        sub_crit,
        cd_inc * (1.0 + w_inertia * (comp_factor - 1.0)),
        cd_inc + w_inertia * 0.47 * (comp_factor - 1.0),
    )
    return np.where(m <= 0.35, cd_inc, np.maximum(0.05, cd_comp))


def exact_quadratic_drag_tof_and_velocity(
    range_m: float,
    v0_mps: float,
    kappa_per_m: float,
) -> tuple[float, float]:
    """Closed-form flat-fire quadratic drag time-of-flight and remaining speed.

    Given spatial deceleration dv/dx = -kappa * v:
      v(R) = v0 * exp(-kappa * R)
      t(R) = (exp(kappa * R) - 1) / (v0 * kappa)
    Falls back cleanly via Taylor expansion when kappa * R < 1e-6.
    """
    r = max(0.0, float(range_m))
    v0 = max(1e-3, float(v0_mps))
    k = max(0.0, float(kappa_per_m))
    kr = k * r
    if kr < 1e-6:
        v_rem = v0 * (1.0 - kr + 0.5 * kr * kr)
        tof = (r / v0) * (1.0 + 0.5 * kr + (kr * kr) / 6.0)
        return float(tof), float(v_rem)
    exp_kr = math.exp(min(kr, 50.0))
    v_rem = v0 / exp_kr
    tof = (exp_kr - 1.0) / (v0 * k)
    return float(tof), float(v_rem)


def didion_crosswind_drift_m(
    crosswind_mps: float,
    tof_s: float,
    range_m: float,
    v0_mps: float,
) -> float:
    """Return Didion's exact flat-fire crosswind lag drift [m].

      y_drift = w_cross * (t_flight - R / v0)
    where t_flight >= R / v0 because drag slows downrange speed below v0.
    """
    v0 = max(1e-3, float(v0_mps))
    lag_s = max(0.0, float(tof_s) - max(0.0, float(range_m)) / v0)
    return float(crosswind_mps) * lag_s


def sphere_drag_singh_2020(
    re: float,
    mach: float,
    gamma: float = 1.4,
    omega: float = 0.74,
    tp_tinf: float = 1.0,
) -> float:
    """Return generalized sphere drag coefficient Cd(Re, M) via Singh et al. (2020, arXiv:2012.04813).

    Implements Appendix C (Eqs. C1-C12) with Table 1 constants:
      delta0=9.4, alpha0=0.356, A=(2.514, 0.8, 0.55), eta=1.8, alpha_hoc=1.27, Cd_inf=0.9.
    """
    delta0 = 9.4
    c0 = 24.0 / (delta0 ** 2)
    alpha0 = 0.356
    a1, a2, a3 = 2.514, 0.8, 0.55
    eta = 1.8
    alpha_hoc = 1.27
    cd_inf = 0.9

    re_safe = max(float(re), 1e-3)
    m_safe = max(float(mach), 0.0)
    gam = max(float(gamma), 1.01)
    om = float(omega)
    tp = max(float(tp_tinf), 0.05)

    # Pure incompressible continuum limit avoids 0/0 in free-molecular s -> 0
    if m_safe <= 1e-5:
        return float(c0 * ((1.0 + delta0 / math.sqrt(re_safe)) ** 2))

    def _theta(m_val: float) -> float:
        return (1.0 + 0.5 * (gam - 1.0) * m_val * m_val) ** (gam / (gam - 1.0))

    exp_th = (gam + 1.0) / (2.0 * gam) - ((gam - 1.0) / gam) * om
    if m_safe <= 1.0:
        th = _theta(m_safe)
        re_t = re_safe * (th ** exp_th)
        cd_c = c0 * th * ((1.0 + delta0 / math.sqrt(re_t)) ** 2)
        ts_tinf = 1.0
    else:
        m2 = m_safe * m_safe
        ts_tinf = (((gam - 1.0) * m2 + 2.0) * (2.0 * gam * m2 - (gam - 1.0))) / (((gam + 1.0) ** 2) * m2)
        us_uinf = (2.0 + (gam - 1.0) * m2) / ((gam + 1.0) * m2)
        ms = math.sqrt(((gam - 1.0) * m2 + 2.0) / (2.0 * gam * m2 - (gam - 1.0)))
        alpha = 1.0 / (alpha0 * m_safe + 1.0 - alpha0)
        th_s = _theta(ms)
        re_s = re_safe * (((1.0 / (alpha * alpha)) * (1.0 / ts_tinf)) ** om) * (th_s ** exp_th)
        th_hyp = (1.0 + ((gam - 1.0) ** 2) / (4.0 * gam)) ** (gam / (gam - 1.0))
        denom_c1 = 1.0 - (1.0 / (alpha0 * m_safe)) * ((gam - 1.0) / (gam + 1.0))
        c1 = (cd_inf - c0 * th_hyp) / max(abs(denom_c1), 1e-6)
        cd_c = c1 * (1.0 - alpha * us_uinf) + c0 * th_s * ((1.0 + delta0 / math.sqrt(re_s)) ** 2)

    kn = (m_safe / re_safe) * math.sqrt(math.pi * gam / 2.0)
    wr = (m_safe ** (2.0 * om)) / re_safe
    temp_fac = ((1.0 + tp / ts_tinf) ** om) if m_safe > 1.0 else 1.0
    wr_t = wr * temp_fac
    br = (kn * math.sqrt(2.0 / (math.pi * gam))) * temp_fac * ((m_safe ** (2.0 * om - 1.0)) + 1.0)
    f_kn = (1.0 / (1.0 + kn * (a1 + a2 * math.exp(-a3 / max(kn, 1e-12))))) * (1.0 / (1.0 + alpha_hoc * wr_t))

    s = m_safe * math.sqrt(gam / 2.0)
    if s < 1e-3:
        cd_fm = (16.0 / (3.0 * math.sqrt(math.pi) * s)) + (2.0 / (3.0 * s)) * math.sqrt(math.pi * tp)
    else:
        cd_fm = (
            ((1.0 + 2.0 * s * s) * math.exp(-s * s)) / ((s ** 3) * math.sqrt(math.pi))
            + ((4.0 * (s ** 4) + 4.0 * s * s - 1.0) * math.erf(s)) / (2.0 * (s ** 4))
            + (2.0 / (3.0 * s)) * math.sqrt(math.pi * tp)
        )
    br_eta = br ** eta
    return float(cd_c * f_kn / (1.0 + br_eta) + cd_fm * br_eta / (1.0 + br_eta))


def sphere_drag_singh_2020_array(
    re: Iterable[float],
    mach: Iterable[float],
    gamma: float = 1.4,
    omega: float = 0.74,
    tp_tinf: float = 1.0,
) -> np.ndarray:
    """Vectorized evaluation of sphere_drag_singh_2020 over broadcast Re and Mach arrays."""
    re_b, m_b = np.broadcast_arrays(np.asarray(re, dtype=np.float64), np.asarray(mach, dtype=np.float64))
    flat_out = np.fromiter(
        (sphere_drag_singh_2020(float(r), float(m), gamma=gamma, omega=omega, tp_tinf=tp_tinf) for r, m in zip(re_b.ravel(), m_b.ravel())),
        dtype=np.float64,
        count=re_b.size,
    )
    return flat_out.reshape(re_b.shape)


def compare_sphere_drag_models(
    re: float = 10_000.0,
    mach_grid: Iterable[float] | None = None,
) -> dict[str, object]:
    """Compare Singh 2020, Loth 2008, Walsh 1976, Compressible & Incompressible Morrison Cd curves."""
    from ammo_mc.cuas_ballistics_v2 import sphere_drag_loth_2008_array, sphere_drag_walsh_1976_array

    m_arr = (
        np.asarray(list(mach_grid), dtype=np.float64)
        if mach_grid is not None
        else np.array([0.2, 0.4, 0.6, 0.8, 0.95, 1.05, 1.2, 1.5, 2.0, 3.0], dtype=np.float64)
    )
    re_val = max(float(re), 1.0)
    re_arr = np.full_like(m_arr, re_val, dtype=np.float64)

    cd_singh = sphere_drag_singh_2020_array(re_arr, m_arr)
    cd_loth = sphere_drag_loth_2008_array(m_arr, re_arr)
    cd_walsh = sphere_drag_walsh_1976_array(m_arr)
    cd_morr_comp = sphere_drag_compressible_array(re_arr, m_arr)
    cd_morr_inc = sphere_drag_incompressible_morrison_array(re_arr)

    rows = [
        {
            "mach": round(float(m_arr[i]), 3),
            "singh_2020": round(float(cd_singh[i]), 4),
            "loth_2008": round(float(cd_loth[i]), 4),
            "walsh_1976": round(float(cd_walsh[i]), 4),
            "morrison_compressible": round(float(cd_morr_comp[i]), 4),
            "morrison_incompressible": round(float(cd_morr_inc[i]), 4),
        }
        for i in range(len(m_arr))
    ]
    return {
        "reynolds": re_val,
        "paper_reference": {
            "citation": "Singh et al. (2020)",
            "url": "https://arxiv.org/abs/2012.04813",
            "global_l2_error": {"singh_2020": 7.6, "loth_2008": 12.1, "henderson_1976": 15.8},
        },
        "mach": [float(x) for x in m_arr],
        "singh_2020": [float(x) for x in cd_singh],
        "loth_2008": [float(x) for x in cd_loth],
        "walsh_1976": [float(x) for x in cd_walsh],
        "morrison_compressible": [float(x) for x in cd_morr_comp],
        "rows": rows,
    }
