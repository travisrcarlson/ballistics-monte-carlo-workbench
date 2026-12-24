"""Expanded Governed Scientific Equations Library (`EA-01`..`VV-08`) & Interactive Sandbox.

Implements 44 additional provenance-tracked, `@register_formula`-decorated functions across
five engineering domains (expanding the Knowledge Base from 96 -> 140 formulas), plus an
interactive parameter-evaluation and 1D sweep engine (`evaluate_sandbox_equation`,
`sweep_sandbox_equation`, `get_equation_catalog`).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from ammo_mc.data import get_kb
from ammo_mc.formulas_registry import FORMULA_REGISTRY, ProvenanceTracker, register_formula


# =============================================================================
# 1. COMPRESSIBLE AERO & SHOCK PHYSICS (EA-01 .. EA-09)
# =============================================================================


@register_formula("EA-01")
def ea_01_sutherland_viscosity(temp_k: float = 288.15) -> float:
    """Sutherland dynamic air viscosity law mu(T) [Pa*s] (`S116`)."""
    from ammo_mc.aero_sphere import sutherland_air_viscosity

    return float(sutherland_air_viscosity(temp_k))


@register_formula("EA-02")
def ea_02_cipm2007_air_density(
    temp_c: float = 15.0,
    pressure_pa: float = 101325.0,
    rh_frac: float = 0.50,
) -> dict[str, float]:
    """CIPM-2007 moist air density & speed of sound (`S90`)."""
    from ammo_mc.cuas_ballistics_v2 import cipm_2007_air_density

    return dict(cipm_2007_air_density(temp_c=temp_c, pressure_pa=pressure_pa, rh_fraction=rh_frac))


@register_formula("EA-03")
def ea_03_morrison_sphere_drag(re: float = 1.0e4) -> float:
    """Morrison (2013) C1-smooth incompressible sphere drag Cd(Re) (`S72`)."""
    from ammo_mc.aero_sphere import sphere_drag_incompressible_morrison

    return float(sphere_drag_incompressible_morrison(re))


@register_formula("EA-04")
def ea_04_singh_universal_sphere_drag(
    re: float = 5.0e4,
    mach: float = 1.25,
    gamma: float = 1.4,
) -> float:
    """Singh et al. (2022) universal compressible-rarefied sphere drag Cd(Re, M) (`S105`)."""
    from ammo_mc.aero_sphere import sphere_drag_singh_2020

    return float(sphere_drag_singh_2020(re=re, mach=mach, gamma=gamma))


@register_formula("EA-05")
def ea_05_log_law_wind_profile(
    altitude_m: float = 25.0,
    wind_ref_mps: float = 8.0,
    z_ref_m: float = 10.0,
    z0_m: float = 0.03,
) -> float:
    """Prandtl-von Karman neutral boundary-layer logarithmic wind shear u(z) (`S113`)."""
    from ammo_mc.cuas_ballistics_v2 import surface_layer_wind_log_law

    return float(surface_layer_wind_log_law(u_ref_mps=wind_ref_mps, z_m=altitude_m, z_ref_m=z_ref_m, z0_m=z0_m))


@register_formula("EA-06")
def ea_06_didion_crosswind_drift(
    crosswind_mps: float = 5.0,
    tof_s: float = 0.14,
    range_m: float = 40.0,
    v0_mps: float = 400.0,
) -> float:
    """Didion closed-form flat-fire crosswind lag drift y = w*(t - R/v0) [m] (`S27; S43`)."""
    from ammo_mc.aero_sphere import didion_crosswind_drift_m

    return float(didion_crosswind_drift_m(crosswind_mps=crosswind_mps, tof_s=tof_s, range_m=range_m, v0_mps=v0_mps))


@register_formula("EA-07")
def ea_07_mach_cone_angle(mach: float = 2.0) -> dict[str, float]:
    """Supersonic Mach cone half-angle mu = arcsin(1/M) and cone slope (`S27; S105`)."""
    m = float(mach)
    if m < 1.0:
        return {"mach": m, "is_supersonic": False, "mach_angle_deg": 90.0, "mach_angle_rad": math.pi / 2.0, "sin_mu": 1.0}
    sin_mu = 1.0 / m
    mu_rad = math.asin(sin_mu)
    return {
        "mach": m,
        "is_supersonic": True,
        "mach_angle_deg": float(math.degrees(mu_rad)),
        "mach_angle_rad": float(mu_rad),
        "sin_mu": float(sin_mu),
    }


@register_formula("EA-08")
def ea_08_normal_shock_jump(mach: float = 2.0, gamma: float = 1.4) -> dict[str, float]:
    """Rankine-Hugoniot 1D normal shock pressure, density, temperature & M2 ratios (`S11; S27`)."""
    m = max(1.0, float(mach))
    g = max(1.01, float(gamma))
    m2 = m * m
    p_ratio = 1.0 + (2.0 * g / (g + 1.0)) * (m2 - 1.0)
    rho_ratio = ((g + 1.0) * m2) / (2.0 + (g - 1.0) * m2)
    t_ratio = p_ratio / rho_ratio
    m_downstream_sq = (1.0 + 0.5 * (g - 1.0) * m2) / max(g * m2 - 0.5 * (g - 1.0), 1e-12)
    return {
        "mach_upstream": m,
        "p2_p1": float(p_ratio),
        "rho2_rho1": float(rho_ratio),
        "T2_T1": float(t_ratio),
        "mach_downstream": float(math.sqrt(max(m_downstream_sq, 0.0))),
    }


@register_formula("EA-09")
def ea_09_mach_stem_triple_point(
    hob_m: float = 10.0,
    ground_range_m: float = 20.0,
    w_tnt_kg: float = 4.0,
) -> dict[str, float]:
    """UFC 3-340-02 airburst Mach-stem reflection transition and triple-point elevation (`S11; S01`)."""
    h = max(0.1, float(hob_m))
    r = max(0.0, float(ground_range_m))
    w = max(0.01, float(w_tnt_kg))
    z_hob = h / (w ** (1.0 / 3.0))
    # Critical regular-to-Mach incidence transition (~39 deg -> tan ~ 0.81) shifted slightly with scaled HOB
    tan_alpha = 0.78 + 0.06 * min(z_hob, 3.0)
    r_trans = h * tan_alpha
    if r <= r_trans:
        h_tp = 0.0
        regime = "regular_reflection"
    else:
        c_m = 0.28 / (1.0 + 0.05 * z_hob)
        h_tp = c_m * ((r - r_trans) ** 1.15)
        regime = "mach_stem"
    return {
        "hob_m": h,
        "ground_range_m": r,
        "r_transition_m": float(r_trans),
        "triple_point_height_m": float(h_tp),
        "scaled_hob": float(z_hob),
        "regime": regime,
    }


@register_formula("EA-10")
def ea_10_oblique_shock_theta_beta_m(
    mach: float = 2.5,
    wedge_deg: float = 12.0,
    gamma: float = 1.4,
) -> dict[str, Any]:
    """2D steady inviscid oblique shock theta-beta-M relation (weak shock solution, `S27; S105`)."""
    from scipy.optimize import brentq, minimize_scalar

    m1 = max(1.01, float(mach))
    theta_rad = math.radians(max(0.0, min(60.0, float(wedge_deg))))
    g = max(1.01, float(gamma))
    m1_sq = m1 * m1
    mu_rad = math.asin(1.0 / m1)

    def _tan_theta(beta_r: float) -> float:
        sb = math.sin(beta_r)
        num = 2.0 * (1.0 / math.tan(beta_r)) * (m1_sq * sb * sb - 1.0)
        den = m1_sq * (g + math.cos(2.0 * beta_r)) + 2.0
        return num / max(den, 1e-12)

    if theta_rad <= 1e-7:
        return {
            "mach_upstream": m1,
            "wedge_deg": 0.0,
            "attached": True,
            "theta_max_deg": float(math.degrees(math.atan(max(_tan_theta(b) for b in np.linspace(mu_rad + 1e-4, math.pi / 2 - 1e-4, 60))))),
            "beta_deg": float(math.degrees(mu_rad)),
            "p2_p1": 1.0,
            "rho2_rho1": 1.0,
            "T2_T1": 1.0,
            "mach_downstream": m1,
        }

    opt = minimize_scalar(
        lambda b: -_tan_theta(b),
        bounds=(mu_rad + 1e-5, math.pi / 2.0 - 1e-5),
        method="bounded",
    )
    beta_max_rad = float(opt.x)
    theta_max_rad = math.atan(max(0.0, -float(opt.fun)))

    if theta_rad > theta_max_rad:
        # Detached bow shock fallback: normal shock jump on centerline
        ns = ea_08_normal_shock_jump(m1, gamma=g)
        return {
            "mach_upstream": m1,
            "wedge_deg": float(wedge_deg),
            "attached": False,
            "theta_max_deg": float(math.degrees(theta_max_rad)),
            "beta_deg": 90.0,
            "p2_p1": float(ns["p2_p1"]),
            "rho2_rho1": float(ns["rho2_rho1"]),
            "T2_T1": float(ns["T2_T1"]),
            "mach_downstream": float(ns["mach_downstream"]),
        }

    target_tan = math.tan(theta_rad)
    beta_rad = float(
        brentq(
            lambda b: _tan_theta(b) - target_tan,
            mu_rad + 1e-7,
            beta_max_rad,
            xtol=1e-9,
        )
    )
    mn1 = m1 * math.sin(beta_rad)
    ns = ea_08_normal_shock_jump(max(1.0, mn1), gamma=g)
    m2 = float(ns["mach_downstream"]) / max(math.sin(beta_rad - theta_rad), 1e-6)
    return {
        "mach_upstream": m1,
        "wedge_deg": float(wedge_deg),
        "attached": True,
        "theta_max_deg": float(math.degrees(theta_max_rad)),
        "beta_deg": float(math.degrees(beta_rad)),
        "p2_p1": float(ns["p2_p1"]),
        "rho2_rho1": float(ns["rho2_rho1"]),
        "T2_T1": float(ns["T2_T1"]),
        "mach_downstream": float(m2),
    }


@register_formula("EA-11")
def ea_11_prandtl_meyer_expansion(
    mach: float = 2.0,
    turn_deg: float = 10.0,
    gamma: float = 1.4,
) -> dict[str, Any]:
    """2D isentropic Prandtl-Meyer supersonic expansion fan nu(M) (`S15; S27`)."""
    from scipy.optimize import brentq

    m1 = max(1.0, float(mach))
    d_turn = max(0.0, float(turn_deg))
    g = max(1.01, float(gamma))
    k_fac = math.sqrt((g + 1.0) / (g - 1.0))
    inv_k2 = (g - 1.0) / (g + 1.0)

    def _nu_deg(m_val: float) -> float:
        x = math.sqrt(max(0.0, m_val * m_val - 1.0))
        return math.degrees(k_fac * math.atan(math.sqrt(inv_k2) * x) - math.atan(x))

    nu1 = _nu_deg(m1)
    nu_max = 90.0 * (k_fac - 1.0)
    nu2_target = min(nu_max - 0.1, nu1 + d_turn)

    if d_turn <= 1e-9:
        m2 = m1
    else:
        m2 = float(brentq(lambda m: _nu_deg(m) - nu2_target, m1, 50.0, xtol=1e-8))

    def _p0_over_p(m_val: float) -> float:
        return (1.0 + 0.5 * (g - 1.0) * m_val * m_val) ** (g / (g - 1.0))

    p2_p1 = _p0_over_p(m1) / _p0_over_p(m2)
    t2_t1 = (1.0 + 0.5 * (g - 1.0) * m1 * m1) / (1.0 + 0.5 * (g - 1.0) * m2 * m2)
    return {
        "mach_upstream": m1,
        "turn_deg": d_turn,
        "nu1_deg": float(nu1),
        "nu2_deg": float(nu2_target),
        "mach_downstream": float(m2),
        "p2_p1": float(p2_p1),
        "T2_T1": float(t2_t1),
        "mu1_deg": float(math.degrees(math.asin(1.0 / m1))),
        "mu2_deg": float(math.degrees(math.asin(1.0 / m2))),
    }


# =============================================================================
# 2. C-UAS BALLISTICS & ARMOR / CONCRETE TERMINAL EFFECTS (CU-01 .. CU-11)
# =============================================================================


@register_formula("CU-01")
def cu_01_optimal_pattern_radius(
    n_pellets: float = 27.0,
    a_target_m2: float = 0.025,
    sigma_aim_m: float = 0.25,
) -> dict[str, Any]:
    """Optimal circular-normal shotgun pattern radius maximizing single-shot Pk (`S43; S94; S107`)."""
    from ammo_mc.cuas_rigor import optimal_pattern_radius_closed_form

    return dict(
        optimal_pattern_radius_closed_form(
            n_pellets=n_pellets,
            vulnerable_area_m2=a_target_m2,
            sigma_a_m=sigma_aim_m,
        )
    )


@register_formula("CU-02")
def cu_02_negative_binomial_hit_prob(
    mu_hits: float = 2.0,
    kappa_clump: float = 4.0,
) -> float:
    """Negative-binomial overdispersed shot-cloud hit probability (`S43; S81`)."""
    mu = max(0.0, float(mu_hits))
    kap = max(1e-3, float(kappa_clump))
    if mu == 0.0:
        return 0.0
    return float(1.0 - (kap / (kap + mu)) ** kap)


@register_formula("CU-03")
def cu_03_recht_ipson_residual_velocity(
    v_strike_mps: float = 300.0,
    v50_normal_mps: float = 120.0,
    obliquity_deg: float = 30.0,
    a_plug: float = 1.0,
) -> dict[str, Any]:
    """Recht-Ipson (1963) oblique perforation limit V50(theta) & residual speed V_r (`S75; S83`)."""
    vs = max(0.0, float(v_strike_mps))
    v50_0 = max(1.0, float(v50_normal_mps))
    theta = max(0.0, min(85.0, float(obliquity_deg)))
    cos_t = max(0.10, math.cos(math.radians(theta)))
    # Oblique effective limit scales as V50_0 / cos(theta)^0.85
    v_bl = v50_0 / (cos_t ** 0.85)
    a_fac = max(0.1, min(1.0, float(a_plug)))
    if vs <= v_bl:
        v_r = 0.0
        perforates = False
    else:
        v_r = a_fac * math.sqrt(vs * vs - v_bl * v_bl)
        perforates = True
    return {
        "v_strike_mps": vs,
        "v50_oblique_mps": float(v_bl),
        "v_residual_mps": float(v_r),
        "perforates": perforates,
        "ricochet": not perforates and theta >= 55.0,
    }


@register_formula("CU-04")
def cu_04_wen_frp_ballistic_limit(
    projectile_mass_kg: float = 0.003,
    diameter_m: float = 0.005,
    thickness_m: float = 0.003,
    rho_t_kg_m3: float = 1550.0,
    sigma_e_pa: float = 260.0e6,
) -> dict[str, Any]:
    """Wen (2000) FRP / CFRP composite laminate ballistic limit velocity V_bl (`S92; S106`)."""
    from ammo_mc.cuas_ballistics_v2 import wen_2000_frp_ballistic_limit

    return dict(
        wen_2000_frp_ballistic_limit(
            pellet_mass_kg=projectile_mass_kg,
            pellet_diam_m=diameter_m,
            thickness_m=thickness_m,
            rho_target_kg_m3=rho_t_kg_m3,
            sigma_e_pa=sigma_e_pa,
        )
    )


@register_formula("CU-05")
def cu_05_faa_shear_plugging_v50(
    mass_kg: float = 0.003,
    diameter_m: float = 0.005,
    thickness_m: float = 0.002,
    material: str = "2024-T351 Al",
    obliquity_deg: float = 0.0,
) -> dict[str, Any]:
    """FAA shear-plugging metallic airframe ballistic limit velocity V50 (`S93`)."""
    from ammo_mc.cuas_ballistics_v2 import faa_shear_plugging_v50

    return dict(
        faa_shear_plugging_v50(
            pellet_mass_kg=mass_kg,
            pellet_diam_m=diameter_m,
            thickness_m=thickness_m,
            material=material,
            obliquity_deg=obliquity_deg,
        )
    )


@register_formula("CU-06")
def cu_06_saami_recoil_impulse(
    shot_mass_g: float = 35.4,
    powder_mass_g: float = 2.164,
    v0_mps: float = 388.62,
    gun_mass_kg: float = 3.18,
) -> dict[str, float]:
    """SAAMI momentum-balance shotgun free-recoil impulse & energy (`S91; S26`)."""
    from ammo_mc.cuas_ballistics_v2 import compute_saami_recoil_impulse

    return dict(
        compute_saami_recoil_impulse(
            shot_mass_g=shot_mass_g,
            propellant_mass_g=powder_mass_g,
            v0_mps=v0_mps,
            gun_mass_kg=gun_mass_kg,
        )
    )


@register_formula("CU-07")
def cu_07_rotor_blade_strike_prob(
    radial_frac: float = 0.60,
    n_blades: int = 3,
    mean_chord_m: float = 0.022,
    rotor_radius_m: float = 0.12,
    rpm: float = 12000.0,
    pellet_velocity_mps: float = 250.0,
) -> float:
    """Swept rotor-disk solidity & blade-strike probability (`S49; S107`)."""
    from ammo_mc.small_arms_pkg.geometry import compute_rotor_blade_strike_probability

    return float(
        compute_rotor_blade_strike_probability(
            radial_frac=radial_frac,
            n_blades=n_blades,
            mean_chord_m=mean_chord_m,
            rotor_radius_m=rotor_radius_m,
            rpm=rpm,
            pellet_velocity_mps=pellet_velocity_mps,
        )
    )


@register_formula("CU-08")
def cu_08_forrestal_concrete_penetration(
    mass_kg: float = 43.2,
    diameter_m: float = 0.155,
    velocity_mps: float = 450.0,
    crh_psi: float = 3.0,
    fc_mpa: float = 35.0,
) -> dict[str, Any]:
    """Forrestal-Frew (1994/1998) rigid ogive-nose concrete penetration depth (`S73; S111; S118`)."""
    from ammo_mc.terminal_concrete import forrestal_frew_concrete_penetration

    return dict(
        forrestal_frew_concrete_penetration(
            mass_kg=mass_kg,
            diameter_m=diameter_m,
            velocity_mps=velocity_mps,
            crh_psi=crh_psi,
            fc_mpa=fc_mpa,
        )
    )


@register_formula("CU-09")
def cu_09_ndrc_concrete_limits(
    mass_kg: float = 43.2,
    diameter_m: float = 0.155,
    velocity_mps: float = 450.0,
    fc_mpa: float = 35.0,
    nose_factor_n: float = 1.0,
) -> dict[str, Any]:
    """Modified NDRC concrete depth, perforation & back-face scabbing limits (`S11; S111; S119`)."""
    from ammo_mc.terminal_concrete import ndrc_concrete_perforation_and_scabbing

    return dict(
        ndrc_concrete_perforation_and_scabbing(
            mass_kg=mass_kg,
            diameter_m=diameter_m,
            velocity_mps=velocity_mps,
            fc_mpa=fc_mpa,
            nose_factor_n=nose_factor_n,
        )
    )


@register_formula("CU-10")
def cu_10_tate_alekseevskii_interface(
    v_mps: float = 1650.0,
    rho_p: float = 17600.0,
    rho_t: float = 7850.0,
    y_p_pa: float = 1.1e9,
    r_t_pa: float = 4.2e9,
) -> dict[str, float]:
    """Tate-Alekseevskii (1967) 1D eroding long-rod interface speed u and threshold (`S74; S120; S57`)."""
    v = max(0.0, float(v_mps))
    rp = max(100.0, float(rho_p))
    rt = max(100.0, float(rho_t))
    yp = max(0.0, float(y_p_pa))
    rt_str = max(0.0, float(r_t_pa))

    # Threshold velocity where penetration begins (u -> 0)
    if rt_str > yp:
        v_crit = math.sqrt(2.0 * (rt_str - yp) / rp)
    else:
        v_crit = 0.0

    if v <= v_crit:
        return {"v_mps": v, "u_interface_mps": 0.0, "v_erosion_mps": v, "v_crit_mps": float(v_crit), "eroding": False}

    # Solve 0.5*rp*(v - u)^2 + yp = 0.5*rt*u^2 + rt_str
    # (rp - rt)*u^2 - 2*rp*v*u + (rp*v^2 + 2*(yp - rt_str)) = 0
    a_q = rp - rt
    b_q = -2.0 * rp * v
    c_q = rp * v * v + 2.0 * (yp - rt_str)
    if abs(a_q) < 1e-6:
        u = -c_q / b_q
    else:
        disc = max(0.0, b_q * b_q - 4.0 * a_q * c_q)
        sqrt_d = math.sqrt(disc)
        u1 = (-b_q - sqrt_d) / (2.0 * a_q)
        u2 = (-b_q + sqrt_d) / (2.0 * a_q)
        # Physical root satisfies 0 <= u <= v
        cands = [cand for cand in (u1, u2) if 0.0 <= cand <= v]
        u = min(cands) if cands else max(0.0, min(v, u1))

    return {
        "v_mps": v,
        "u_interface_mps": float(u),
        "v_erosion_mps": float(v - u),
        "v_crit_mps": float(v_crit),
        "eroding": bool(u > 0.0),
    }


@register_formula("CU-11")
def cu_11_era_flyer_velocity(
    c_exp_kg_m2: float = 4.5,
    m_plate_kg_m2: float = 18.0,
    gurney_vel_mps: float = 2400.0,
    configuration: str = "asymmetric_tamped",
) -> float:
    """Explosive Reactive Armor (ERA) Gurney flyer-plate velocity (`S05; S58`)."""
    from ammo_mc.advanced_armor import calculate_era_flyer_velocity

    cfg = "symmetric" if str(configuration).strip().lower() == "symmetric" else "asymmetric_tamped"
    return float(
        calculate_era_flyer_velocity(
            c_exp_kg_m2=c_exp_kg_m2,
            m_plate_kg_m2=m_plate_kg_m2,
            gurney_vel_mps=gurney_vel_mps,
            configuration=cfg,
        )
    )


# =============================================================================
# 3. SENSORS, RADAR, OPTICS & EW (SE-01 .. SE-08)
# =============================================================================


@register_formula("SE-01")
def se_01_radar_range_equation(
    pt_w: float = 250.0,
    gain_dbi: float = 26.0,
    freq_ghz: float = 15.0,
    rcs_m2: float = 0.015,
    snr_min_db: float = 13.0,
    noise_figure_db: float = 4.5,
    bandwidth_hz: float = 1.0e6,
    loss_db: float = 3.0,
) -> float:
    """Monostatic radar detection range R_max [m] (`S51; S104`)."""
    k_b = 1.380649e-23
    t0 = 290.0
    pt = max(1e-3, float(pt_w))
    g_lin = 10.0 ** (float(gain_dbi) / 10.0)
    lam = 299_792_458.0 / max(1e6, float(freq_ghz) * 1e9)
    rcs = max(1e-6, float(rcs_m2))
    snr_min = 10.0 ** (float(snr_min_db) / 10.0)
    f_n = 10.0 ** (float(noise_figure_db) / 10.0)
    l_s = 10.0 ** (float(loss_db) / 10.0)
    bn = max(1.0, float(bandwidth_hz))
    num = pt * (g_lin ** 2) * (lam ** 2) * rcs
    den = ((4.0 * math.pi) ** 3) * k_b * t0 * bn * f_n * snr_min * l_s
    return float((num / max(den, 1e-30)) ** 0.25)


@register_formula("SE-02")
def se_02_projectile_rcs_po(
    calibre_m: float = 0.155,
    length_m: float = 0.85,
    aspect_angle_deg: float = 25.0,
    frequency_ghz: float = 3.2,
) -> float:
    """Physical optics ogive-cylinder & UAV aspect RCS [m^2] (`S51; S102`)."""
    from ammo_mc.radar import calculate_projectile_rcs

    return float(
        calculate_projectile_rcs(
            calibre_m=calibre_m,
            length_m=length_m,
            aspect_angle_deg=aspect_angle_deg,
            frequency_ghz=frequency_ghz,
        )
    )


@register_formula("SE-03")
def se_03_rotor_micro_doppler(
    n_blades: int = 3,
    rotor_radius_m: float = 0.12,
    rpm: float = 12000.0,
    radar_freq_ghz: float = 15.0,
    aspect_deg: float = 0.0,
    n_rotors: int = 4,
) -> dict[str, float]:
    """Rotor blade-pass micro-Doppler flash bandwidth & coherent SNR range multiplier (`S46; S47; S108`)."""
    from ammo_mc.small_arms_pkg.geometry import compute_rotor_micro_doppler_signature

    return dict(
        compute_rotor_micro_doppler_signature(
            n_blades=n_blades,
            rotor_radius_m=rotor_radius_m,
            rpm=rpm,
            radar_freq_ghz=radar_freq_ghz,
            aspect_deg=aspect_deg,
            n_rotors=n_rotors,
        )
    )


@register_formula("SE-04")
def se_04_friis_path_loss_db(range_m: float = 1000.0, freq_ghz: float = 2.4) -> float:
    """Friis free-space RF transmission path loss FSPL [dB] (`S56; S117`)."""
    r = max(0.1, float(range_m))
    lam = 299_792_458.0 / max(1e6, float(freq_ghz) * 1e9)
    return float(20.0 * math.log10((4.0 * math.pi * r) / lam))


@register_formula("SE-05")
def se_05_ew_jamming_to_signal_db(
    pj_w: float = 500.0,
    gj_dbi: float = 10.0,
    r_jam_m: float = 1500.0,
    ps_w: float = 2.0,
    gs_dbi: float = 3.0,
    r_sig_m: float = 3000.0,
) -> float:
    """Standoff electronic warfare Jamming-to-Signal (J/S) ratio [dB] (`S56; S117`)."""
    pj = max(1e-6, float(pj_w))
    ps = max(1e-6, float(ps_w))
    gj = 10.0 ** (float(gj_dbi) / 10.0)
    gs = 10.0 ** (float(gs_dbi) / 10.0)
    rj = max(1.0, float(r_jam_m))
    rs = max(1.0, float(r_sig_m))
    js_lin = (pj * gj / (ps * gs)) * ((rs / rj) ** 2)
    return float(10.0 * math.log10(max(js_lin, 1e-12)))


@register_formula("SE-06")
def se_06_beer_lambert_transmission(gamma_per_km: float = 0.25, range_km: float = 2.0) -> float:
    """Beer-Lambert atmospheric aerosol/smoke optical transmittance tau (`S56; S103`)."""
    return float(math.exp(-max(0.0, float(gamma_per_km)) * max(0.0, float(range_km))))


@register_formula("SE-07")
def se_07_acoustic_spl_db(
    lw_db: float = 155.0,
    range_m: float = 50.0,
    alpha_db_per_m: float = 0.005,
) -> float:
    """Acoustic spherical spreading & ISO 9613 atmospheric absorption SPL [dB] (`S112; S01`)."""
    r = max(0.5, float(range_m))
    spread = 20.0 * math.log10(r) + 10.0 * math.log10(4.0 * math.pi)
    return float(float(lw_db) - spread - max(0.0, float(alpha_db_per_m)) * r)


@register_formula("SE-08")
def se_08_urban_canyon_reflection(
    corridor_width_m: float = 16.0,
    muzzle_peak_1m_db: float = 165.0,
    firing_elevation_deg: float = 35.0,
) -> dict[str, Any]:
    """Urban canyon reverberant facade reflection gain & backstop arrest summary (`S112; S99`)."""
    from ammo_mc.cuas_safety_envelope import evaluate_urban_canyon_facades

    # Evaluate using representative synthetic fallout fan so scalar reflection gain is returned immediately
    xs = np.linspace(40.0, 220.0, 20)
    ys = np.zeros_like(xs)
    return dict(
        evaluate_urban_canyon_facades(
            firing_azimuth_deg=0.0,
            firing_elevation_deg=firing_elevation_deg,
            muzzle_peak_1m_db=muzzle_peak_1m_db,
            fallout_x_m=xs,
            fallout_y_m=ys,
            corridor_width_m=corridor_width_m,
        )
    )


@register_formula("SE-09")
def se_09_acoustic_ray_refraction(
    range_m: float = 250.0,
    source_height_m: float = 2.0,
    temp_grad_c_per_100m: float = -0.65,
    wind_grad_mps_per_100m: float = 0.0,
    temp_c: float = 15.0,
) -> dict[str, Any]:
    """Atmospheric thermal & wind-gradient acoustic ray refraction (`S112; S113`)."""
    from ammo_mc.cuas_safety_envelope import evaluate_acoustic_ray_refraction

    return dict(
        evaluate_acoustic_ray_refraction(
            range_m=range_m,
            source_height_m=source_height_m,
            temp_grad_c_per_100m=temp_grad_c_per_100m,
            wind_grad_mps_per_100m=wind_grad_mps_per_100m,
            temp_c=temp_c,
        )
    )


# =============================================================================
# 4. FIRE CONTROL, DOCTRINE & SURVEILLANCE (FC-01 .. FC-08)
# =============================================================================


@register_formula("FC-01")
def fc_01_proportional_navigation(
    range_m: float = 1200.0,
    closing_velocity_mps: float = 450.0,
    los_rate_rad_s: float = 0.04,
    n_prime: float = 3.5,
    a_target_perp_mps2: float = 15.0,
) -> dict[str, float]:
    """True & Augmented Proportional Navigation lateral acceleration command [m/s^2] (`S54`)."""
    from ammo_mc.guidance import proportional_navigation_acceleration

    r_val = max(10.0, float(range_m))
    vc = max(1.0, float(closing_velocity_mps))
    r_tgt = np.array([r_val, 0.0, 0.0], dtype=np.float64)
    r_msl = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    v_msl = np.array([vc, 0.0, 0.0], dtype=np.float64)
    # Orthogonal relative velocity creates exact requested LOS rate: omega = v_perp / R
    v_tgt = np.array([0.0, float(los_rate_rad_s) * r_val, 0.0], dtype=np.float64)
    a_tgt = np.array([0.0, float(a_target_perp_mps2), 0.0], dtype=np.float64)
    a_tpn, tel = proportional_navigation_acceleration(r_tgt, v_tgt, r_msl, v_msl, N_prime=n_prime, law="TPN")
    a_apn, _ = proportional_navigation_acceleration(r_tgt, v_tgt, r_msl, v_msl, N_prime=n_prime, a_target=a_tgt, law="APN")
    return {
        "a_tpn_mps2": float(np.linalg.norm(a_tpn)),
        "a_apn_mps2": float(np.linalg.norm(a_apn)),
        "closing_velocity_mps": float(tel["closing_velocity_mps"]),
        "los_rate_rad_s": float(tel["los_rate_rad_s"]),
    }


@register_formula("FC-02")
def fc_02_singer_maneuver_correlation(
    dt_s: float = 0.05,
    tau_maneuver_s: float = 2.0,
    sigma_accel_mps2: float = 12.0,
) -> dict[str, float]:
    """Singer (1970) correlated target acceleration transition factor & process variance (`S44; S45`)."""
    dt = max(1e-4, float(dt_s))
    tau = max(0.05, float(tau_maneuver_s))
    sig = max(0.0, float(sigma_accel_mps2))
    phi = math.exp(-dt / tau)
    q_disc = (sig * sig) * (1.0 - phi * phi)
    return {
        "phi_k": float(phi),
        "q_discrete_mps4": float(q_disc),
        "sigma_innovation_mps2": float(math.sqrt(max(0.0, q_disc))),
    }


@register_formula("FC-03")
def fc_03_wilkening_sls_salvo(
    p1: float = 0.45,
    n1_shots: int = 2,
    p2: float = 0.45,
    n2_shots: int = 2,
) -> float:
    """Wilkening (2000) two-wave Shoot-Look-Shoot (SLS) cumulative kill probability (`S96; S94`)."""
    from ammo_mc.cuas_rigor import wilkening_ns

    _ = wilkening_ns(2, max(0.01, min(0.99, float(p1))))
    surv = ((1.0 - max(0.0, min(1.0, float(p1)))) ** max(0, int(n1_shots))) * (
        (1.0 - max(0.0, min(1.0, float(p2)))) ** max(0, int(n2_shots))
    )
    return float(1.0 - surv)


@register_formula("FC-04")
def fc_04_washburn_salvo_bounds(
    lambda0: float = 1.6,
    sigma_p_m: float = 0.45,
    sigma_aim_m: float = 0.30,
    n_shots: int = 4,
) -> dict[str, float]:
    """Washburn (2002) shared-error lower & independent-error upper salvo Pk brackets (`S94; S95`)."""
    from ammo_mc.cuas_rigor import pk_salvo_brackets

    return dict(pk_salvo_brackets(lambda0=lambda0, sigma_m=sigma_p_m, sigma_a_m=sigma_aim_m, n_shots=n_shots))


@register_formula("FC-05")
def fc_05_gittins_priority_index(
    target_value: float = 100.0,
    p_kill_shot: float = 0.45,
    discount_factor: float = 0.90,
    p_alive: float = 1.0,
    shot_cost: float = 0.0,
) -> float:
    """Glazebrook-Washburn (2004) SLS Gittins multi-target priority index (`S94; S110`)."""
    from ammo_mc.cuas_rigor import gittins_sls_index

    q_miss = 1.0 - max(0.0, min(1.0, float(p_kill_shot)))
    return float(
        gittins_sls_index(
            delta=discount_factor,
            q=q_miss,
            v=target_value,
            p=p_alive,
            c=shot_cost,
        )
    )


@register_formula("FC-06")
def fc_06_usable_engagement_window(
    drone_speed_mps: float = 25.0,
    drone_altitude_m: float = 15.0,
    warhead_blast_radius_m: float = 8.0,
    n_barrels: int = 4,
) -> dict[str, Any]:
    """Closing-target usable engagement window [R_min_safe, R_max] with wreck carry-on (`S99; S101`)."""
    from ammo_mc.cuas_rigor import evaluate_closing_engagement_window

    return dict(
        evaluate_closing_engagement_window(
            drone_speed_mps=drone_speed_mps,
            drone_altitude_m=drone_altitude_m,
            warhead_blast_radius_m=warhead_blast_radius_m,
            n_barrels=n_barrels,
            step_m=10.0,
        )
    )


@register_formula("FC-07")
def fc_07_arrhenius_stabilizer_rate(
    temp_c: float = 40.0,
    ea_j_mol: float = 95000.0,
    a_per_year: float = 1.8e15,
    humidity_factor: float = 1.0,
    initial_pct: float = 1.45,
    critical_pct: float = 0.20,
) -> dict[str, float]:
    """Arrhenius propellant stabilizer depletion rate & critical service life (`S61`)."""
    from ammo_mc.surveillance import calculate_arrhenius_rate

    rate_yr = calculate_arrhenius_rate(
        temp_C=temp_c,
        ea_J_mol=ea_j_mol,
        a_per_year=a_per_year,
        humidity_factor=humidity_factor,
    )
    margin = max(0.0, float(initial_pct) - float(critical_pct))
    years_to_crit = margin / max(rate_yr, 1e-12)
    return {
        "k_per_year": float(rate_yr),
        "years_to_critical": float(years_to_crit),
        "temp_c": float(temp_c),
    }


@register_formula("FC-08")
def fc_08_frank_kamenetskii_delta(
    q_j_kg: float = 3.5e6,
    rho_kg_m3: float = 1600.0,
    a_pre_s: float = 1.0e14,
    radius_m: float = 0.04,
    ea_j_mol: float = 135000.0,
    lambda_w_mk: float = 0.22,
    t_amb_c: float = 71.0,
    delta_crit: float = 2.00,
) -> dict[str, Any]:
    """Frank-Kamenetskii conduction-controlled thermal runaway parameter delta (`S61; S79`)."""
    r_gas = 8.314462618
    t_k = max(150.0, float(t_amb_c) + 273.15)
    num = float(q_j_kg) * float(rho_kg_m3) * float(a_pre_s) * (float(radius_m) ** 2) * float(ea_j_mol)
    den = max(1e-6, float(lambda_w_mk) * r_gas * (t_k ** 2))
    delta = (num / den) * math.exp(-float(ea_j_mol) / (r_gas * t_k))
    return {
        "delta_fk": float(delta),
        "delta_crit": float(delta_crit),
        "runaway_risk": bool(delta > float(delta_crit)),
        "safety_margin_ratio": float(float(delta_crit) / max(delta, 1e-18)),
    }


# =============================================================================
# 5. STATISTICAL V&V, SENSITIVITY & SURROGATES (VV-01 .. VV-08)
# =============================================================================


@register_formula("VV-01")
def vv_01_asme_vv20_validation(
    sim_val: float = 42.5,
    exp_val: float = 40.0,
    u_num: float = 0.4,
    u_input: float = 1.8,
    u_data: float = 1.5,
    k_factor: float = 2.0,
) -> dict[str, Any]:
    """ASME V&V 20 validation comparison error E = S - D & uncertainty ratio (`S84; S85`)."""
    err = float(sim_val) - float(exp_val)
    u_val = math.sqrt(float(u_num) ** 2 + float(u_input) ** 2 + float(u_data) ** 2)
    ratio = abs(err) / max(u_val, 1e-12)
    return {
        "comparison_error": float(err),
        "u_val": float(u_val),
        "validation_ratio": float(ratio),
        "validated": bool(ratio <= float(k_factor)),
    }


@register_formula("VV-02")
def vv_02_ferson_oberkampf_avm(
    sim_samples: list[float] | np.ndarray,
    exp_samples: list[float] | np.ndarray,
) -> float:
    """Ferson & Oberkampf (2008) exact 1-Wasserstein Area Validation Metric (`S85; S114`)."""
    s = np.sort(np.asarray(sim_samples, dtype=np.float64).ravel())
    e = np.sort(np.asarray(exp_samples, dtype=np.float64).ravel())
    if s.size == 0 or e.size == 0:
        raise ValueError("Both sim_samples and exp_samples must be non-empty.")
    grid = np.sort(np.unique(np.concatenate([s, e])))
    if grid.size < 2:
        return 0.0
    cdf_s = np.searchsorted(s, grid[:-1], side="right") / float(s.size)
    cdf_e = np.searchsorted(e, grid[:-1], side="right") / float(e.size)
    widths = np.diff(grid)
    return float(np.sum(np.abs(cdf_s - cdf_e) * widths))


@register_formula("VV-03")
def vv_03_wald_sprt(
    passes: int = 18,
    total: int = 20,
    p0: float = 0.70,
    p1: float = 0.90,
    alpha: float = 0.05,
    beta: float = 0.10,
) -> dict[str, Any]:
    """Wald (1945) Bernoulli Sequential Probability Ratio Test boundaries & LLR (`S86`)."""
    n = max(1, int(total))
    d = max(0, min(n, int(passes)))
    p0_c = max(1e-4, min(0.9999, float(p0)))
    p1_c = max(1e-4, min(0.9999, float(p1)))
    al = max(1e-6, min(0.49, float(alpha)))
    be = max(1e-6, min(0.49, float(beta)))
    llr = d * math.log(p1_c / p0_c) + (n - d) * math.log((1.0 - p1_c) / (1.0 - p0_c))
    upper_a = math.log((1.0 - be) / al)
    lower_b = math.log(be / (1.0 - al))
    if llr >= upper_a:
        decision = "ACCEPT_H1"
    elif llr <= lower_b:
        decision = "REJECT_H0"
    else:
        decision = "CONTINUE_SAMPLING"
    return {
        "llr": float(llr),
        "upper_log_A": float(upper_a),
        "lower_log_B": float(lower_b),
        "A_odds": float(math.exp(upper_a)),
        "B_odds": float(math.exp(lower_b)),
        "decision": decision,
    }


@register_formula("VV-04")
def vv_04_clopper_pearson_ci(
    successes: int = 16,
    trials: int = 20,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Clopper-Pearson (1934) exact binomial confidence interval (`S87; S100`)."""
    from ammo_mc.cuas_rigor import compute_clopper_pearson_ci

    lo, hi = compute_clopper_pearson_ci(k=successes, n=trials, alpha=alpha)
    return float(lo), float(hi)


@register_formula("VV-05")
def vv_05_agresti_coull_ci(
    successes: int = 16,
    trials: int = 20,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Agresti-Coull (1998) adjusted binomial confidence interval (`S100`)."""
    from ammo_mc.cuas_rigor import compute_agresti_coull_ci

    lo, hi = compute_agresti_coull_ci(k=successes, n=trials, alpha=alpha)
    return float(lo), float(hi)


@register_formula("VV-06")
def vv_06_morris_elementary_effects(ee_values: list[float] | np.ndarray) -> dict[str, float]:
    """Morris (1991) elementary effects screening statistics mu*, mu, sigma (`S109; S64`)."""
    arr = np.asarray(ee_values, dtype=np.float64).ravel()
    if arr.size == 0:
        raise ValueError("ee_values must be non-empty.")
    return {
        "mu_star": float(np.mean(np.abs(arr))),
        "mu_signed": float(np.mean(arr)),
        "sigma": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
        "n_trajectories": int(arr.size),
    }


@register_formula("VV-07")
def vv_07_jansen_sobol_total_index(
    y_a: list[float] | np.ndarray,
    y_ab_i: list[float] | np.ndarray,
) -> float:
    """Saltelli / Jansen (2010) non-negative Sobol total-effect sensitivity index S_Ti (`S77; S64`)."""
    ya = np.asarray(y_a, dtype=np.float64).ravel()
    yabi = np.asarray(y_ab_i, dtype=np.float64).ravel()
    if ya.size != yabi.size or ya.size < 2:
        raise ValueError("y_a and y_ab_i must have matching lengths >= 2.")
    var_y = float(np.var(np.concatenate([ya, yabi]), ddof=1))
    if var_y <= 1e-18:
        return 0.0
    num = float(np.mean((ya - yabi) ** 2)) * 0.5
    return float(max(0.0, min(1.0, num / var_y)))


@register_formula("VV-08")
def vv_08_matern52_kernel(
    r_dist: float = 0.5,
    length_scale: float = 1.0,
    sigma_f: float = 1.0,
) -> float:
    """Matern-5/2 isotropic Gaussian Process covariance kernel k(r) (`S115`)."""
    r = abs(float(r_dist))
    ell = max(1e-6, float(length_scale))
    sf2 = float(sigma_f) ** 2
    z = math.sqrt(5.0) * (r / ell)
    return float(sf2 * (1.0 + z + (z * z) / 3.0) * math.exp(-z))


# =============================================================================
# 5b. v2.7 OPERATIONAL DRONE DEFENSE EQUATIONS (CU-12..CU-14, SE-10..SE-11)
# =============================================================================


@register_formula("CU-12")
def cu_12_dead_drone_carry_range(
    intercept_alt_m: float = 22.0,
    approach_speed_mps: float = 32.0,
    dive_angle_deg: float = 20.0,
    mass_kg: float = 2.1,
    drag_area_m2: float = 0.042,
    warhead_tnt_kg: float = 0.35,
) -> dict[str, float]:
    """Post-kill dead-drone tumbling ballistic carry and R_min,safe (`S10; S15`)."""
    from ammo_mc.cuas_drone_ops import evaluate_dead_drone_carry

    res = evaluate_dead_drone_carry(
        intercept_range_m=50.0,
        intercept_altitude_m=intercept_alt_m,
        approach_speed_mps=approach_speed_mps,
        dive_angle_deg=dive_angle_deg,
        drone_mass_kg=mass_kg,
        drag_area_m2=drag_area_m2,
        warhead_tnt_kg=warhead_tnt_kg,
    )
    return {
        "carry_ground_distance_m": float(res["carry_ground_distance_m"]),
        "warhead_blast_safe_radius_m": float(res["warhead_blast_safe_radius_m"]),
        "min_safe_intercept_range_m": float(res["min_safe_intercept_range_m"]),
        "debris_impact_ke_j": float(res["debris_impact_ke_j"]),
    }


@register_formula("CU-13")
def cu_13_multirotor_attitude_tilt(
    speed_mps: float = 25.0,
    accel_fwd_mps2: float = 4.0,
    accel_lat_mps2: float = 8.0,
    mass_kg: float = 2.1,
    drag_area_m2: float = 0.042,
) -> dict[str, float]:
    """Multirotor thrust-coupled dynamic pitch/roll tilt (`S66`)."""
    from ammo_mc.cuas_drone_ops import compute_coupled_drone_attitude

    return compute_coupled_drone_attitude(
        vx_mps=speed_mps,
        vy_mps=0.0,
        vz_mps=0.0,
        ax_mps2=accel_fwd_mps2,
        ay_mps2=accel_lat_mps2,
        az_mps2=0.0,
        drone_type="quadcopter",
        mass_kg=mass_kg,
        drag_area_m2=drag_area_m2,
    )


@register_formula("CU-14")
def cu_14_airburst_cone_pk(
    slant_range_m: float = 350.0,
    standoff_m: float = 12.0,
    fuze_jitter_ms: float = 0.65,
    n_sub: int = 152,
    cone_half_deg: float = 7.5,
    target_area_m2: float = 0.028,
) -> dict[str, float]:
    """Programmable airburst tungsten sub-projectile cone & fuze-jitter Pk (`S102; S119`)."""
    v_b = 920.0 * math.exp(-0.00045 * max(0.0, float(slant_range_m)))
    sigma_x = v_b * max(0.05, float(fuze_jitter_ms)) * 1e-3
    tan_h = math.tan(math.radians(max(1.0, float(cone_half_deg))))
    offsets = np.linspace(-2.0 * sigma_x, 2.0 * sigma_x, 7)
    weights = np.exp(-0.5 * (offsets / max(0.1, sigma_x)) ** 2)
    weights /= np.sum(weights)
    pk_1 = 0.0
    for off, w in zip(offsets, weights):
        s_act = float(standoff_m) + float(off)
        if s_act <= 0.2:
            continue
        r_c = s_act * tan_h
        lam = max(1, int(n_sub)) * (max(1e-4, float(target_area_m2)) / max(0.05, math.pi * r_c * r_c))
        pk_1 += float(w) * (1.0 - math.exp(-lam))
    return {
        "single_round_pk": float(pk_1),
        "axial_jitter_sigma_m": float(sigma_x),
        "cone_radius_m": float(float(standoff_m) * tan_h),
    }


@register_formula("SE-10")
def se_10_hel_dwell_time(
    slant_range_m: float = 400.0,
    laser_power_kw: float = 15.0,
    extinction_per_km: float = 0.08,
    fluence_j_cm2: float = 850.0,
    drone_speed_mps: float = 25.0,
) -> dict[str, float]:
    """HEL Beer-Lambert irradiance & required burn-through dwell time (`S112; S113`)."""
    r_m = max(10.0, float(slant_range_m))
    trans = math.exp(-max(0.0, float(extinction_per_km)) * (r_m / 1000.0))
    w_diff = (1.8 * 1.22 * 1.064e-6 * r_m) / 0.15
    w_jit = 12.0e-6 * r_m
    spot_r_cm = max(0.4, math.hypot(w_diff, w_jit) * 100.0)
    irr = (max(0.5, float(laser_power_kw)) * 1000.0 * 0.85 * trans) / (math.pi * spot_r_cm * spot_r_cm)
    t_dwell = max(1.0, float(fluence_j_cm2)) / max(1e-3, irr)
    t_avail = max(0.1, (r_m - 20.0) / max(1.0, float(drone_speed_mps)))
    return {
        "required_dwell_s": float(t_dwell),
        "irradiance_w_cm2": float(irr),
        "transmission": float(trans),
        "available_window_s": float(t_avail),
    }


@register_formula("SE-11")
def se_11_ew_jammer_js_ratio(
    jammer_range_m: float = 300.0,
    jammer_erp_w: float = 50.0,
    controller_erp_w: float = 1.0,
    controller_range_m: float = 1500.0,
    fhss_gain_db: float = 12.0,
) -> dict[str, float]:
    """Friis RF / EW Jammer-to-Signal (J/S) link budget (`S113; S115`)."""
    js_db = (
        10.0 * math.log10(max(0.1, float(jammer_erp_w)) / max(0.01, float(controller_erp_w)))
        + 20.0 * math.log10(max(10.0, float(controller_range_m)) / max(5.0, float(jammer_range_m)))
        - float(fhss_gain_db)
    )
    return {
        "js_ratio_db": float(js_db),
        "margin_above_6db": float(js_db - 6.0),
    }


@register_formula("VV-09")
def vv_09_gum_expanded_uncertainty(
    u_type_a: float = 3.22,
    u_type_b: float = 2.17,
    coverage_k: float = 1.96,
    dof_a: int = 50,
    dof_b: int = 20,
) -> dict[str, float]:
    """JCGM 100 (GUM) combined & expanded uncertainty with Welch-Satterthwaite nu_eff (`S85; S114`)."""
    ua = max(0.0, float(u_type_a))
    ub = max(0.0, float(u_type_b))
    uc = math.hypot(ua, ub)
    u_exp = max(1.0, float(coverage_k)) * uc
    denom = (ua ** 4) / max(1.0, float(dof_a)) + (ub ** 4) / max(1.0, float(dof_b))
    nu_eff = (uc ** 4) / denom if denom > 1e-18 else 1e6
    return {
        "u_combined": float(uc),
        "u_expanded": float(u_exp),
        "nu_eff": float(min(1e6, nu_eff)),
    }


@register_formula("VV-10")
def vv_10_mc_sample_size_convergence(
    mean: float = 40.0,
    std: float = 3.2,
    n_samples: int = 120,
    target_rel_ci_pct: float = 5.0,
    z_crit: float = 1.96,
) -> dict[str, float]:
    """Monte Carlo CLT relative CI half-width and required sample count N_req (`S64; S85`)."""
    mu = max(abs(float(mean)), 1e-6)
    s = max(0.0, float(std))
    n = max(1, int(n_samples))
    z = max(0.5, float(z_crit))
    tol_abs = (max(0.1, float(target_rel_ci_pct)) / 100.0) * mu
    rel_hw = (z * s / math.sqrt(n)) / mu * 100.0
    n_req = math.ceil((z * s / max(tol_abs, 1e-9)) ** 2) if s > 0 else 1
    return {
        "rel_halfwidth_pct": float(rel_hw),
        "n_required": float(max(1, n_req)),
    }


@register_formula("VV-11")
def vv_11_topsis_closeness(
    d_pos: float = 0.18,
    d_neg: float = 0.42,
) -> dict[str, float]:
    """Hwang & Yoon TOPSIS relative closeness coefficient C* to the ideal solution (`S64; S85`)."""
    dp = max(0.0, float(d_pos))
    dn = max(0.0, float(d_neg))
    denom = max(dp + dn, 1e-12)
    return {
        "closeness_c_star": float(dn / denom),
        "d_pos": float(dp),
        "d_neg": float(dn),
        "dominance_ratio": float(dn / max(dp, 1e-6)),
    }


@register_formula("VV-12")
def vv_12_gum_finite_diff_sensitivity(
    y_plus: float = 41.8,
    y_minus: float = 36.2,
    delta_x: float = 2.0,
    u_input: float = 1.5,
) -> dict[str, float]:
    """Central finite-difference JCGM 100 (GUM) sensitivity coefficient & uncertainty contribution (`S84; S85`)."""
    dx = max(1e-9, abs(float(delta_x)))
    c_i = (float(y_plus) - float(y_minus)) / (2.0 * dx)
    contrib = abs(c_i * max(0.0, float(u_input)))
    return {
        "sensitivity_c_i": float(c_i),
        "uncertainty_contrib": float(contrib),
        "variance_contrib": float(contrib * contrib),
    }


@register_formula("IB-09")
def ib_09_lawton_barrel_erosion(
    t_max_k: float = 1150.0,
    t_eff_ms: float = 2.5,
    e_act_j_mol: float = 78000.0,
    a_coeff_um_ms: float = 1450.0,
    condemn_wear_mm: float = 1.25,
) -> dict[str, float]:
    """Lawton (2001) Arrhenius thermo-chemical gun barrel bore erosion & life (`S127`)."""
    r_gas = 8.314462618
    t_k = max(350.0, float(t_max_k))
    t_ms = max(0.05, float(t_eff_ms))
    wear_um = max(1e-6, float(a_coeff_um_ms) * math.exp(-float(e_act_j_mol) / (r_gas * t_k)) * t_ms)
    wear_mm = wear_um * 1e-3
    life_rds = (max(0.05, float(condemn_wear_mm)) * 1000.0) / wear_um
    return {
        "wear_um_per_round": float(wear_um),
        "wear_mm_per_round": float(wear_mm),
        "barrel_life_rounds": float(min(250_000.0, life_rds)),
    }


@register_formula("IB-10")
def ib_10_barrel_convective_radiative_cooling(
    temp_c: float = 140.0,
    ambient_c: float = 22.0,
    barrel_mass_kg: float = 1.15,
    surface_area_m2: float = 0.058,
    h_conv_w_m2k: float = 24.0,
    emissivity: float = 0.72,
    cp_j_kgk: float = 460.0,
) -> dict[str, float]:
    """Combined convective & Stefan-Boltzmann radiative barrel cooling rate (`S128`)."""
    sigma_sb = 5.670374419e-8
    t_k = max(200.0, float(temp_c) + 273.15)
    t_amb_k = max(200.0, float(ambient_c) + 273.15)
    area = max(0.005, float(surface_area_m2))
    cap = max(50.0, float(barrel_mass_kg) * float(cp_j_kgk))
    q_conv = float(h_conv_w_m2k) * area * (t_k - t_amb_k)
    q_rad = float(emissivity) * sigma_sb * area * (t_k ** 4 - t_amb_k ** 4)
    rate_c_s = -(q_conv + q_rad) / cap
    dt = max(1e-6, abs(t_k - t_amb_k))
    tau_eff = dt / max(1e-6, abs(rate_c_s)) if (t_k > t_amb_k + 0.01) else (cap / max(1e-6, float(h_conv_w_m2k) * area))
    return {
        "cooling_rate_c_per_s": float(rate_c_s),
        "tau_eff_s": float(min(5000.0, tau_eff)),
        "q_conv_w": float(q_conv),
        "q_rad_w": float(q_rad),
    }


@register_formula("SE-12")
def se_12_fried_coherence_turbulent_spread(
    range_m: float = 800.0,
    cn2_m23: float = 5e-14,
    wavelength_um: float = 1.064,
    aperture_m: float = 0.15,
    beam_quality_m2: float = 1.8,
) -> dict[str, float]:
    """Fried (1966) coherence diameter r0 & combined diffraction + turbulence beam radius (`S121; S122`)."""
    r_m = max(10.0, float(range_m))
    lam_m = max(0.2e-6, float(wavelength_um) * 1e-6)
    k = 2.0 * math.pi / lam_m
    cn2 = max(1e-17, float(cn2_m23))
    r0_m = (0.423 * (k ** 2) * cn2 * r_m) ** (-0.6)
    d_ap = max(0.03, float(aperture_m))
    w_diff_m = (max(1.0, float(beam_quality_m2)) * 1.22 * lam_m * r_m) / d_ap
    w_turb_m = (1.22 * lam_m * r_m) / max(1e-4, r0_m)
    w_eff_m = math.hypot(w_diff_m, w_turb_m)
    strehl_turb = 1.0 / (1.0 + (d_ap / max(1e-4, r0_m)) ** (5.0 / 3.0))
    return {
        "fried_r0_cm": float(r0_m * 100.0),
        "w_eff_cm": float(w_eff_m * 100.0),
        "w_diff_cm": float(w_diff_m * 100.0),
        "w_turb_cm": float(w_turb_m * 100.0),
        "strehl_turb": float(strehl_turb),
    }


@register_formula("SE-13")
def se_13_rytov_scintillation_variance(
    range_m: float = 800.0,
    cn2_m23: float = 5e-14,
    wavelength_um: float = 1.064,
) -> dict[str, float]:
    """Rytov variance & Andrews-Phillips saturated scintillation index (`S122`)."""
    r_m = max(10.0, float(range_m))
    lam_m = max(0.2e-6, float(wavelength_um) * 1e-6)
    k = 2.0 * math.pi / lam_m
    cn2 = max(1e-17, float(cn2_m23))
    sig_r2 = 1.23 * cn2 * (k ** (7.0 / 6.0)) * (r_m ** (11.0 / 6.0))
    term1 = (0.49 * sig_r2) / ((1.0 + 1.11 * (sig_r2 ** 1.2)) ** (7.0 / 6.0))
    term2 = (0.51 * sig_r2) / ((1.0 + 0.69 * (sig_r2 ** 1.2)) ** (5.0 / 6.0))
    sig_i2 = math.expm1(min(20.0, term1 + term2))
    fade_factor = 1.0 / (1.0 + 0.25 * math.sqrt(max(0.0, sig_i2)))
    return {
        "rytov_variance": float(sig_r2),
        "scintillation_index": float(sig_i2),
        "fade_factor": float(fade_factor),
    }


@register_formula("SE-14")
def se_14_thermal_blooming_strehl(
    power_kw: float = 15.0,
    range_m: float = 800.0,
    alpha_abs_per_km: float = 0.04,
    crosswind_mps: float = 3.0,
    aperture_m: float = 0.15,
    wavelength_um: float = 1.064,
) -> dict[str, float]:
    """Smith (1977) HEL thermal blooming distortion number N_D & Strehl ratio (`S123`)."""
    p_w = max(0.0, float(power_kw)) * 1000.0
    r_m = max(10.0, float(range_m))
    alpha_m = max(0.0, float(alpha_abs_per_km)) * 1e-3
    vw = max(0.25, float(crosswind_mps))
    d_ap = max(0.03, float(aperture_m))
    lam_m = max(0.2e-6, float(wavelength_um) * 1e-6)
    k = 2.0 * math.pi / lam_m
    dndt_abs = 9.3e-7  # |dn/dT| air @ STP (1/K)
    rho_cp = 1230.0    # rho * cp air @ STP (J/(m^3*K))
    n_d = (4.0 * math.sqrt(2.0) * k * dndt_abs * alpha_m * p_w * r_m) / (rho_cp * vw * (d_ap ** 3))
    strehl = 1.0 / (1.0 + 0.0625 * (n_d ** 2))
    spread_mult = 1.0 / math.sqrt(max(1e-4, strehl))
    return {
        "distortion_number_nd": float(n_d),
        "blooming_strehl": float(strehl),
        "beam_spread_mult": float(spread_mult),
    }


@register_formula("SE-15")
def se_15_hpm_far_field_strength(
    erp_gw: float = 2.0,
    range_m: float = 250.0,
    atm_loss_db_km: float = 0.05,
) -> dict[str, float]:
    """High-Power Microwave (HPM) far-field power density & RMS E-field (`S124; S125`)."""
    z0 = 376.730313668
    r_m = max(5.0, float(range_m))
    p_w = max(0.0, float(erp_gw)) * 1e9
    l_atm = 10.0 ** (-max(0.0, float(atm_loss_db_km)) * (r_m / 1000.0) / 10.0)
    s_wm2 = (p_w * l_atm) / (4.0 * math.pi * r_m * r_m)
    e_vm = math.sqrt(z0 * max(0.0, s_wm2))
    return {
        "e_field_v_per_m": float(e_vm),
        "e_field_kv_per_m": float(e_vm * 1e-3),
        "power_density_w_m2": float(s_wm2),
    }


@register_formula("SE-16")
def se_16_hpm_multipulse_upset_pk(
    e_field_kv_m: float = 4.0,
    e50_kv_m: float = 3.5,
    n_pulses: int = 20,
    weibull_beta: float = 2.6,
    pulse_accum_gamma: float = 0.35,
) -> dict[str, float]:
    """Multi-pulse Weibull avionics upset probability under repetitive HPM (`S125; S126`)."""
    e_val = max(0.0, float(e_field_kv_m))
    e50 = max(0.05, float(e50_kv_m))
    np_cnt = max(1, int(n_pulses))
    beta = max(0.5, float(weibull_beta))
    gamma = max(0.0, float(pulse_accum_gamma))
    ln2 = math.log(2.0)
    haz_1 = ((e_val / e50) ** beta) * ln2
    haz_n = (np_cnt ** gamma) * haz_1
    p_1 = -math.expm1(-min(50.0, haz_1))
    p_n = -math.expm1(-min(50.0, haz_n))
    margin_db = 20.0 * math.log10(max(e_val, 1e-6) / e50)
    return {
        "upset_prob": float(p_n),
        "single_pulse_prob": float(p_1),
        "margin_db": float(margin_db),
    }


@register_formula("TB-17")
def tb_17_friedlander_decay_inversion(
    ps_kpa: float = 35.0,
    is_kpa_ms: float = 80.0,
    td_ms: float = 7.5,
    t_eval_frac: float = 0.25,
) -> dict[str, float]:
    """Exact Friedlander waveform decay constant b inversion from (Ps, Is, td) (`S129; S01`)."""
    from scipy.optimize import brentq

    ps = max(1e-4, float(ps_kpa))
    is_val = max(1e-4, float(is_kpa_ms))
    td = max(1e-4, float(td_ms))
    eta = max(0.025, min(0.495, is_val / (ps * td)))

    def _res(b: float) -> float:
        return (1.0 / b) - ((1.0 - math.exp(-b)) / (b * b)) - eta

    decay_b = float(brentq(_res, 1e-4, 40.0, xtol=1e-7))
    xi = max(0.0, min(1.0, float(t_eval_frac)))
    p_eval = ps * (1.0 - xi) * math.exp(-decay_b * xi)
    return {
        "decay_b": decay_b,
        "impulse_ratio": float(eta),
        "p_at_eval_kpa": float(p_eval),
    }


@register_formula("TF-16")
def tf_16_controlled_frag_dynamic_spray(
    v0_frag_mps: float = 1650.0,
    v_warhead_mps: float = 820.0,
    static_angle_deg: float = 90.0,
    half_zone_deg: float = 12.0,
    n_frags: int = 420,
    range_m: float = 15.0,
) -> dict[str, float]:
    """Dynamic velocity-coupled controlled fragmentation spray & areal density (`S130; S05`)."""
    v0 = max(1.0, float(v0_frag_mps))
    vw = max(0.0, float(v_warhead_mps))
    th_s = math.radians(max(1.0, min(179.0, float(static_angle_deg))))
    d_th = math.radians(max(0.5, min(45.0, float(half_zone_deg))))
    r_m = max(0.5, float(range_m))

    v_dyn = math.sqrt(v0 * v0 + vw * vw + 2.0 * v0 * vw * math.cos(th_s))
    th_dyn = math.atan2(v0 * math.sin(th_s), vw + v0 * math.cos(th_s))
    # Solid angle of spherical band [th_dyn - d_th, th_dyn + d_th]
    lo = max(0.0, th_dyn - d_th)
    hi = min(math.pi, th_dyn + d_th)
    omega = max(1e-4, 2.0 * math.pi * (math.cos(lo) - math.cos(hi)))
    band_area = omega * r_m * r_m
    areal_dens = max(0.0, float(n_frags)) / max(1e-4, band_area)
    return {
        "v_dynamic_mps": float(v_dyn),
        "theta_dynamic_deg": float(math.degrees(th_dyn)),
        "areal_density_per_m2": float(areal_dens),
    }


@register_formula("TP-07")
def tp_07_rosenberg_dekel_perforation(
    plate_thickness_mm: float = 20.0,
    penetrator_diam_mm: float = 7.62,
    penetrator_len_mm: float = 28.0,
    rho_p_kg_m3: float = 7850.0,
    target_strength_gpa: float = 4.8,
    obliquity_deg: float = 0.0,
) -> dict[str, float]:
    """Rosenberg-Dekel rigid-penetrator cavity-expansion ballistic limit (`S131; S133`)."""
    h_mm = max(0.5, float(plate_thickness_mm))
    d_mm = max(0.5, float(penetrator_diam_mm))
    l_mm = max(d_mm * 0.5, float(penetrator_len_mm))
    cos_ob = max(0.25, math.cos(math.radians(min(75.0, abs(float(obliquity_deg))))))
    h_los_m = (h_mm / cos_ob) * 1e-3
    l_eff_m = l_mm * 1e-3
    h_over_d = (h_mm / cos_ob) / d_mm
    # Transition function from thin-plate membrane/plugging to thick-plate cavity expansion
    f_hd = 0.55 + 0.45 * min(1.0, h_over_d / 2.5)
    r_t_pa = max(0.1, float(target_strength_gpa)) * 1e9
    v_bl = math.sqrt((2.0 * r_t_pa * h_los_m * f_hd) / max(500.0, float(rho_p_kg_m3) * l_eff_m))
    return {
        "v_bl_mps": float(v_bl),
        "h_over_d": float(h_over_d),
        "r_t_gpa": float(target_strength_gpa),
    }


@register_formula("TP-08")
def tp_08_zaera_florence_ceramic_armor(
    proj_mass_g: float = 9.5,
    proj_diam_mm: float = 7.62,
    ceramic_thk_mm: float = 8.0,
    ceramic_rho_kg_m3: float = 3200.0,
    backing_thk_mm: float = 6.0,
    backing_rho_kg_m3: float = 2700.0,
    backing_sigma_mpa: float = 450.0,
    backing_strain_fail: float = 0.10,
) -> dict[str, float]:
    """Florence / Zaera-Sanchez-Galvez ceramic-composite armor V50 limit (`S132; S133`)."""
    m_p = max(1e-4, float(proj_mass_g) * 1e-3)
    r_p = max(0.5e-3, 0.5 * float(proj_diam_mm) * 1e-3)
    h_c = max(0.0, float(ceramic_thk_mm) * 1e-3)
    h_b = max(0.5e-3, float(backing_thk_mm) * 1e-3)
    a_m = r_p + 2.0 * h_c
    area_c = math.pi * a_m * a_m
    ad_c = float(ceramic_rho_kg_m3) * h_c
    ad_b = float(backing_rho_kg_m3) * h_b
    ad_tot = max(0.5, ad_c + ad_b)
    eps_s = float(backing_sigma_mpa) * 1e6 * max(0.01, float(backing_strain_fail)) * h_b
    m_conoid = ad_tot * area_c
    # Exact Florence (1969) / Hetherington (1992) form: f(a) = m_p / ((m_p + M_t) * pi * a^2)
    f_a = m_p / max(1e-9, (m_p + m_conoid) * area_c)
    v50 = math.sqrt(eps_s / max(1e-9, 0.91 * m_p * f_a))
    return {
        "v50_mps": float(v50),
        "areal_density_kg_m2": float(ad_tot),
        "conoid_radius_mm": float(a_m * 1000.0),
    }


@register_formula("CU-15")
def cu_15_multirotor_power_and_acoustic_spl(
    mass_kg: float = 2.1,
    n_rotors: int = 4,
    rotor_radius_m: float = 0.089,
    figure_of_merit: float = 0.62,
    range_m: float = 150.0,
    alpha_db_m: float = 0.005,
    ambient_floor_db: float = 45.0,
) -> dict[str, float]:
    """Multirotor momentum-theory hover power & acoustic SPL detection scaling (`S134; S112`)."""
    rho = 1.225
    g0 = 9.80665
    thrust_n = max(0.5, float(mass_kg) * g0)
    disk_area = max(0.005, max(1, int(n_rotors)) * math.pi * (max(0.02, float(rotor_radius_m)) ** 2))
    v_i = math.sqrt(thrust_n / (2.0 * rho * disk_area))
    p_hover = (thrust_n * v_i) / max(0.2, min(0.95, float(figure_of_merit)))
    # Empirical quadcopter 1 m SPL scaling anchored to Intaratep et al. (2016)
    spl_1m = 56.0 + 10.0 * math.log10(max(1.0, p_hover))
    r_m = max(1.0, float(range_m))
    spl_r = spl_1m - 20.0 * math.log10(r_m) - max(0.0, float(alpha_db_m)) * r_m
    # Solve passive detection range where spl(R) = ambient_floor_db
    target = float(ambient_floor_db)
    lo, hi = 1.0, 2500.0
    for _ in range(32):
        mid = 0.5 * (lo + hi)
        if (spl_1m - 20.0 * math.log10(mid) - max(0.0, float(alpha_db_m)) * mid) > target:
            lo = mid
        else:
            hi = mid
    return {
        "spl_at_range_db": float(spl_r),
        "spl_1m_db": float(spl_1m),
        "hover_power_w": float(p_hover),
        "induced_vel_mps": float(v_i),
        "acoustic_detect_range_m": float(lo),
    }


@register_formula("CU-16")
def cu_16_salvo_swarm_attrition(
    n_attackers: int = 12,
    defender_shots: int = 18,
    pk_per_shot: float = 0.72,
    drone_cost_usd: float = 650.0,
    shot_cost_usd: float = 4.0,
) -> dict[str, float]:
    """Hughes-Armstrong stochastic salvo-attrition & saturation model (`S135; S136`)."""
    from scipy.stats import binom

    n_att = max(1, int(n_attackers))
    s_def = max(0, int(defender_shots))
    pk = max(0.0, min(1.0, float(pk_per_shot)))

    sat_thresh = math.floor(s_def * pk)
    if s_def == 0:
        exp_leakers = float(n_att)
        p_zero = 0.0
    else:
        ks = np.arange(0, s_def + 1)
        probs = binom.pmf(ks, s_def, pk)
        exp_leakers = float(np.sum(np.maximum(0, n_att - ks) * probs))
        p_zero = float(1.0 - binom.cdf(n_att - 1, s_def, pk)) if n_att > 0 else 1.0
    cer = (s_def * max(0.0, float(shot_cost_usd))) / max(1.0, n_att * max(1.0, float(drone_cost_usd)))
    return {
        "expected_leakers": float(exp_leakers),
        "zero_leaker_prob": float(max(0.0, min(1.0, p_zero))),
        "saturation_threshold": float(sat_thresh),
        "cost_exchange_ratio": float(cer),
    }


@register_formula("VV-13")
def vv_13_gum_student_t_coverage(
    u_combined: float = 2.5,
    nu_eff: float = 14.0,
    confidence: float = 0.95,
) -> dict[str, float]:
    """JCGM 100 Annex G Welch-Satterthwaite Student-t coverage factor (`S138; S85`)."""
    from scipy.stats import norm, t as student_t

    uc = max(0.0, float(u_combined))
    nu = max(1.0, float(nu_eff))
    conf = max(0.50, min(0.999, float(confidence)))
    k_t = float(student_t.ppf(0.5 * (1.0 + conf), df=nu))
    k_norm = float(norm.ppf(0.5 * (1.0 + conf)))
    return {
        "k_student_t": k_t,
        "u_expanded_t": float(k_t * uc),
        "k_normal_ratio": float(k_t / max(1e-6, k_norm)),
    }


# =============================================================================
# 5B. v3.1.0 EO/IR NVTHERM TTP, SWERLING RADAR, MULTIPATH & HYPERSONIC HEATING
# =============================================================================


@register_formula("SE-17")
def se_17_johnson_ttp_acquisition(
    target_area_m2: float = 0.16,
    range_m: float = 280.0,
    ifov_mrad: float = 0.28,
    delta_t_k: float = 6.0,
    netd_mk: float = 50.0,
    extinction_km_inv: float = 0.25,
    v50_detect: float = 1.8,
    v50_recognize: float = 6.0,
    v50_identify: float = 11.5,
) -> dict[str, float]:
    """Johnson / Vollmerhausen-Jacobs-Driggers (2004) NVTherm TTP EO-IR acquisition (`S139; S140`)."""
    a_t = max(1e-4, float(target_area_m2))
    d_char = math.sqrt(a_t)
    ifov_rad = max(1e-6, float(ifov_mrad) * 1e-3)
    dt_k = max(0.05, float(delta_t_k))
    netd_k = max(1e-4, float(netd_mk) * 1e-3)
    beta_m = max(1e-6, float(extinction_km_inv) * 1e-3)
    contrast_gain = math.sqrt(dt_k / netd_k)

    def _ttp_at(r_val: float) -> float:
        r_safe = max(1.0, float(r_val))
        return (d_char / (r_safe * ifov_rad)) * contrast_gain * math.exp(-beta_m * r_safe)

    def _prob(v_val: float, v50: float) -> float:
        ratio = max(0.0, v_val / max(0.1, float(v50)))
        if ratio <= 1e-9:
            return 0.0
        exp_e = 2.7 + 0.7 * ratio
        log_val = exp_e * math.log(ratio)
        if log_val >= 50.0:
            return 1.0
        if log_val <= -50.0:
            return 0.0
        val = math.exp(log_val)
        return float(val / (1.0 + val))

    ttp_v = _ttp_at(range_m)
    p_det = _prob(ttp_v, v50_detect)
    p_rec = _prob(ttp_v, v50_recognize)
    p_id = _prob(ttp_v, v50_identify)

    # Exact bisection solve for R_50 detection range where TTP(R) == v50_detect
    lo, hi = 1.0, 20000.0
    if _ttp_at(hi) >= v50_detect:
        r50_det = hi
    elif _ttp_at(lo) <= v50_detect:
        r50_det = lo
    else:
        for _ in range(44):
            mid = 0.5 * (lo + hi)
            if _ttp_at(mid) > v50_detect:
                lo = mid
            else:
                hi = mid
        r50_det = 0.5 * (lo + hi)

    return {
        "ttp_cycles": float(ttp_v),
        "p_detect": float(p_det),
        "p_recognize": float(p_rec),
        "p_identify": float(p_id),
        "detect_range_50pct_m": float(r50_det),
    }


@register_formula("SE-18")
def se_18_eoir_thermal_snr_range(
    delta_t_k: float = 6.0,
    target_area_m2: float = 0.16,
    range_m: float = 280.0,
    ifov_mrad: float = 0.28,
    netd_mk: float = 50.0,
    extinction_km_inv: float = 0.25,
    n_frames_integrated: int = 4,
) -> dict[str, float]:
    """EO/IR apparent thermal contrast, sub-pixel fill factor & frame-integrated NETD SNR (`S140; S139`)."""
    dt0 = max(0.0, float(delta_t_k))
    a_t = max(1e-5, float(target_area_m2))
    r_m = max(1.0, float(range_m))
    ifov_rad = max(1e-6, float(ifov_mrad) * 1e-3)
    netd_k = max(1e-4, float(netd_mk) * 1e-3)
    beta_m = max(0.0, float(extinction_km_inv) * 1e-3)
    n_int = max(1, int(n_frames_integrated))

    trans = math.exp(-beta_m * r_m)
    dt_app = dt0 * trans
    pixel_area = (r_m * ifov_rad) ** 2
    fill = min(1.0, a_t / max(pixel_area, 1e-9))
    snr_lin = (dt_app * fill / netd_k) * math.sqrt(float(n_int))
    snr_db = 10.0 * math.log10(max(snr_lin, 1e-12))

    return {
        "snr_linear": float(snr_lin),
        "snr_db": float(snr_db),
        "delta_t_apparent_k": float(dt_app),
        "pixel_fill_factor": float(fill),
        "transmission": float(trans),
    }


@register_formula("SE-19")
def se_19_marcum_nonfluctuating_pd(
    snr_db: float = 15.0,
    p_fa: float = 1.0e-6,
    n_pulses: int = 1,
) -> dict[str, float]:
    """Marcum (1960) non-fluctuating (Swerling 0) pulsed radar Pd (`S141`)."""
    from scipy.stats import chi2, ncx2

    snr_lin = 10.0 ** (float(snr_db) / 10.0)
    pfa = max(1e-12, min(0.5, float(p_fa)))
    n_p = max(1, int(n_pulses))

    gamma_th = 0.5 * float(chi2.isf(pfa, df=2 * n_p))
    pd = float(ncx2.sf(2.0 * gamma_th, df=2 * n_p, nc=2.0 * n_p * snr_lin))
    return {
        "pd": float(max(0.0, min(1.0, pd))),
        "threshold_gamma": float(gamma_th),
        "snr_linear": float(snr_lin),
    }


@register_formula("SE-20")
def se_20_swerling_fluctuating_pd(
    snr_db: float = 15.0,
    p_fa: float = 1.0e-6,
    swerling_case: int = 1,
    n_pulses: int = 1,
) -> dict[str, float]:
    """Swerling (1960) Case 1 & Case 3 fluctuating-RCS radar detection Pd (`S142; S141`)."""
    from scipy.special import gammainc
    from scipy.stats import chi2

    snr_lin = max(1e-9, 10.0 ** (float(snr_db) / 10.0))
    pfa = max(1e-12, min(0.5, float(p_fa)))
    n_p = max(1, int(n_pulses))
    sw_case = 3 if int(swerling_case) == 3 else 1

    gamma_th = 0.5 * float(chi2.isf(pfa, df=2 * n_p))

    def _sw1_of_c(c_val: float) -> float:
        if n_p == 1:
            return float(math.exp(-gamma_th / (1.0 + c_val)))
        p_nm1 = float(gammainc(n_p - 1, gamma_th))
        p_arg = float(gammainc(n_p - 1, gamma_th / (1.0 + 1.0 / c_val)))
        return float((1.0 - p_nm1) + ((1.0 + 1.0 / c_val) ** (n_p - 1)) * math.exp(-gamma_th / (1.0 + c_val)) * p_arg)

    if sw_case == 1:
        pd = float(pfa ** (1.0 / (1.0 + snr_lin))) if n_p == 1 else _sw1_of_c(n_p * snr_lin)
    else:
        if n_p == 1:
            pd = float((1.0 + (2.0 * gamma_th * snr_lin) / ((2.0 + snr_lin) ** 2)) * math.exp(-2.0 * gamma_th / (2.0 + snr_lin)))
        else:
            # Exact identity: f_3(x) = u*e^(-u) with c = Np*SNR/2 => Pd_Sw3 = Pd_Sw1(c) + c * d/dc[Pd_Sw1(c)]
            c = 0.5 * n_p * snr_lin
            eps = max(1e-7, 1e-5 * c)
            pd = _sw1_of_c(c) + c * (_sw1_of_c(c + eps) - _sw1_of_c(c - eps)) / (2.0 * eps)

    pd_sw0 = float(se_19_marcum_nonfluctuating_pd(snr_db=snr_db, p_fa=pfa, n_pulses=n_p)["pd"])
    return {
        "pd": float(max(0.0, min(1.0, pd))),
        "pd_marcum_case0": pd_sw0,
        "fluctuation_delta_pd": float(pd - pd_sw0),
        "threshold_gamma": float(gamma_th),
        "swerling_case": float(sw_case),
    }


@register_formula("SE-21")
def se_21_two_ray_multipath_factor(
    radar_height_m: float = 4.0,
    target_height_m: float = 8.0,
    range_m: float = 250.0,
    freq_ghz: float = 15.0,
    reflection_coeff: float = -0.92,
) -> dict[str, float]:
    """Kerr (1951/1987) two-ray ground/sea multipath propagation factor F^4 (`S143`)."""
    h_r = max(0.05, float(radar_height_m))
    h_t = max(0.05, float(target_height_m))
    r_m = max(1.0, float(range_m))
    lam = 0.299792458 / max(0.05, float(freq_ghz))
    gamma_r = max(-1.0, min(1.0, float(reflection_coeff)))

    delta_r = (2.0 * h_r * h_t) / r_m
    delta_phi = (2.0 * math.pi * delta_r) / lam
    f_one_way = abs(complex(1.0 + gamma_r * math.cos(delta_phi), -gamma_r * math.sin(delta_phi)))
    f_one_way_clamped = max(1e-4, f_one_way)
    f4_lin = f_one_way_clamped ** 4
    f4_db = 40.0 * math.log10(f_one_way_clamped)

    return {
        "f4_db": float(f4_db),
        "f_one_way": float(f_one_way),
        "f4_linear": float(f4_lin),
        "path_diff_m": float(delta_r),
        "phase_diff_rad": float(delta_phi),
    }


@register_formula("EA-12")
def ea_12_fay_riddell_stagnation_heating(
    velocity_mps: float = 2100.0,
    rho_kg_m3: float = 1.225,
    nose_radius_m: float = 0.012,
    temp_k: float = 288.15,
    gamma: float = 1.4,
) -> dict[str, float]:
    """Fay-Riddell (1958) / Sutton-Graves stagnation heat flux & Lees (1956) modified Newtonian Cp,max (`S149; S150`)."""
    v = max(1.0, float(velocity_mps))
    rho = max(1e-6, float(rho_kg_m3))
    r_n = max(1e-4, float(nose_radius_m))
    t_k = max(50.0, float(temp_k))
    g = max(1.1, float(gamma))

    a_inf = math.sqrt(g * 287.05287 * t_k)
    mach = v / a_inf
    k_sg = 1.7415e-4  # SI air constant (Sutton-Graves / Fay-Riddell cold-wall baseline)
    q_dot_w_m2 = k_sg * math.sqrt(rho / r_n) * (v ** 3)
    q_dot_mw_m2 = q_dot_w_m2 * 1e-6

    if mach >= 1.0:
        term1 = (((g + 1.0) ** 2) * (mach ** 2) / (4.0 * g * (mach ** 2) - 2.0 * (g - 1.0))) ** (g / (g - 1.0))
        term2 = (1.0 - g + 2.0 * g * (mach ** 2)) / (g + 1.0)
        cp_max = (2.0 / (g * (mach ** 2))) * (term1 * term2 - 1.0)
    else:
        cp_max = 1.0 + 0.25 * (mach ** 2)

    return {
        "q_dot_mw_m2": float(q_dot_mw_m2),
        "q_dot_w_m2": float(q_dot_w_m2),
        "mach": float(mach),
        "cp_max_newtonian": float(cp_max),
    }


# Import v3.1.0 solvers from dedicated domain modules so importing equations_library registers all 177 formulas
from ammo_mc.exterior import eb_18_dynamic_stability_factor  # noqa: E402, F401
from ammo_mc.interior import ib_11_le_duc_interior_ballistics  # noqa: E402, F401
from ammo_mc.terminal_blast import (  # noqa: E402, F401
    tb_18_blast_wall_diffraction,
    tb_19_confined_quasistatic_pressure,
    tb_20_ground_shock_ppv,
)


# =============================================================================
# 6. INTERACTIVE SANDBOX CATALOG, EVALUATION & 1D SWEEP ENGINE
# =============================================================================


EQUATION_SANDBOX_SPECS: dict[str, dict[str, Any]] = {
    "IB-01": {
        "formula_id": "IB-01",
        "primary_output_key": "_scalar",
        "output_label": "Propellant Burn Rate",
        "output_unit": "m/s",
        "sweep_default_param": "p_Pa",
        "params": [
            {"name": "beta", "label": "Burning Rate Coefficient (beta)", "unit": "m/(s*Pa^alpha)", "default": 1.2e-7, "min": 1.0e-9, "max": 1.0e-4, "step": 1.0e-8},
            {"name": "p_Pa", "label": "Chamber Pressure (p)", "unit": "Pa", "default": 3.0e8, "min": 1.0e6, "max": 7.0e8, "step": 1.0e7},
            {"name": "alpha", "label": "Pressure Exponent (alpha)", "unit": "-", "default": 0.85, "min": 0.30, "max": 1.20, "step": 0.02},
        ],
    },
    "EB-07": {
        "formula_id": "EB-07",
        "primary_output_key": "_scalar",
        "output_label": "Gyroscopic Stability Factor Sg",
        "output_unit": "-",
        "sweep_default_param": "p_spin_rad_s",
        "params": [
            {"name": "ix_kg_m2", "label": "Axial Moment Ix", "unit": "kg*m^2", "default": 0.145, "min": 1e-6, "max": 2.0, "step": 0.01},
            {"name": "iy_kg_m2", "label": "Transverse Moment Iy", "unit": "kg*m^2", "default": 1.65, "min": 1e-5, "max": 20.0, "step": 0.05},
            {"name": "p_spin_rad_s", "label": "Axial Spin Rate (p)", "unit": "rad/s", "default": 1800.0, "min": 200.0, "max": 6000.0, "step": 50.0},
            {"name": "rho_kg_m3", "label": "Air Density (rho)", "unit": "kg/m^3", "default": 1.225, "min": 0.2, "max": 1.5, "step": 0.05},
            {"name": "d_m", "label": "Calibre Diameter (d)", "unit": "m", "default": 0.155, "min": 0.005, "max": 0.25, "step": 0.005},
            {"name": "v_rel_mps", "label": "Velocity (v)", "unit": "m/s", "default": 820.0, "min": 100.0, "max": 1500.0, "step": 20.0},
            {"name": "c_ma", "label": "Overturning Moment Deriv (CMa)", "unit": "1/rad", "default": 3.5, "min": 0.5, "max": 10.0, "step": 0.2},
        ],
    },
    "EB-10": {
        "formula_id": "EB-10",
        "primary_output_key": "a_east",
        "output_label": "Eastward Coriolis Acceleration",
        "output_unit": "m/s^2",
        "sweep_default_param": "lat_deg",
        "params": [
            {"name": "v_east", "label": "East Velocity", "unit": "m/s", "default": 750.0, "min": -1200.0, "max": 1200.0, "step": 50.0},
            {"name": "v_north", "label": "North Velocity", "unit": "m/s", "default": 200.0, "min": -1200.0, "max": 1200.0, "step": 50.0},
            {"name": "v_up", "label": "Vertical Velocity", "unit": "m/s", "default": 150.0, "min": -500.0, "max": 800.0, "step": 25.0},
            {"name": "lat_deg", "label": "Latitude", "unit": "deg", "default": 45.0, "min": -89.0, "max": 89.0, "step": 5.0},
        ],
    },
    "TB-03": {
        "formula_id": "TB-03",
        "primary_output_key": "_scalar",
        "output_label": "Kingery-Bulmash Incident Overpressure",
        "output_unit": "kPa",
        "sweep_default_param": "Z",
        "params": [
            {"name": "Z", "label": "Hopkinson-Cranz Scaled Distance (Z)", "unit": "m/kg^(1/3)", "default": 2.5, "min": 0.2, "max": 35.0, "step": 0.5},
            {"name": "W", "label": "TNT Equivalent Charge Mass", "unit": "kg", "default": 5.0, "min": 0.05, "max": 5000.0, "step": 0.5},
        ],
    },
    "TF-01": {
        "formula_id": "TF-01",
        "primary_output_key": "_scalar",
        "output_label": "Gurney Initial Fragment Velocity",
        "output_unit": "m/s",
        "sweep_default_param": "C_charge_kg",
        "params": [
            {"name": "M_case_kg", "label": "Metal Case Mass (M)", "unit": "kg", "default": 32.0, "min": 0.1, "max": 200.0, "step": 1.0},
            {"name": "C_charge_kg", "label": "HE Charge Mass (C)", "unit": "kg", "default": 10.5, "min": 0.05, "max": 100.0, "step": 0.5},
            {"name": "gurney_mps", "label": "Gurney Constant sqrt(2E)", "unit": "m/s", "default": 2700.0, "min": 1800.0, "max": 3100.0, "step": 50.0},
        ],
    },
    "TV-01": {
        "formula_id": "TV-01",
        "primary_output_key": "_scalar",
        "output_label": "Carleton Damage Probability Pk",
        "output_unit": "-",
        "sweep_default_param": "x_m",
        "params": [
            {"name": "x_m", "label": "Downrange Offset (x)", "unit": "m", "default": 12.0, "min": 0.0, "max": 100.0, "step": 2.0},
            {"name": "y_m", "label": "Crossrange Offset (y)", "unit": "m", "default": 4.0, "min": 0.0, "max": 100.0, "step": 2.0},
            {"name": "Rx_m", "label": "Lethal Semi-Axis Rx", "unit": "m", "default": 20.0, "min": 1.0, "max": 100.0, "step": 1.0},
            {"name": "Ry_m", "label": "Lethal Semi-Axis Ry", "unit": "m", "default": 15.0, "min": 1.0, "max": 100.0, "step": 1.0},
        ],
    },
    "EA-04": {
        "formula_id": "EA-04",
        "primary_output_key": "_scalar",
        "output_label": "Singh Universal Sphere Drag Cd",
        "output_unit": "-",
        "sweep_default_param": "mach",
        "params": [
            {"name": "re", "label": "Reynolds Number (Re)", "unit": "-", "default": 5.0e4, "min": 10.0, "max": 5.0e5, "step": 1000.0},
            {"name": "mach", "label": "Mach Number (M)", "unit": "-", "default": 1.25, "min": 0.05, "max": 4.0, "step": 0.05},
            {"name": "gamma", "label": "Specific Heat Ratio (gamma)", "unit": "-", "default": 1.4, "min": 1.1, "max": 1.67, "step": 0.05},
        ],
    },
    "EA-08": {
        "formula_id": "EA-08",
        "primary_output_key": "p2_p1",
        "output_label": "Normal Shock Pressure Jump p2/p1",
        "output_unit": "-",
        "sweep_default_param": "mach",
        "params": [
            {"name": "mach", "label": "Upstream Mach Number (M1)", "unit": "-", "default": 2.0, "min": 1.0, "max": 6.0, "step": 0.1},
            {"name": "gamma", "label": "Specific Heat Ratio (gamma)", "unit": "-", "default": 1.4, "min": 1.1, "max": 1.67, "step": 0.05},
        ],
    },
    "EA-09": {
        "formula_id": "EA-09",
        "primary_output_key": "triple_point_height_m",
        "output_label": "Mach-Stem Triple-Point Height",
        "output_unit": "m",
        "sweep_default_param": "ground_range_m",
        "params": [
            {"name": "hob_m", "label": "Height of Burst (HOB)", "unit": "m", "default": 10.0, "min": 1.0, "max": 60.0, "step": 1.0},
            {"name": "ground_range_m", "label": "Ground Range (R)", "unit": "m", "default": 25.0, "min": 1.0, "max": 100.0, "step": 2.0},
            {"name": "w_tnt_kg", "label": "TNT Charge Mass", "unit": "kg", "default": 4.0, "min": 0.1, "max": 200.0, "step": 0.5},
        ],
    },
    "CU-03": {
        "formula_id": "CU-03",
        "primary_output_key": "v_residual_mps",
        "output_label": "Recht-Ipson Residual Velocity",
        "output_unit": "m/s",
        "sweep_default_param": "obliquity_deg",
        "params": [
            {"name": "v_strike_mps", "label": "Striking Velocity (Vs)", "unit": "m/s", "default": 320.0, "min": 50.0, "max": 1200.0, "step": 10.0},
            {"name": "v50_normal_mps", "label": "Normal V50 Limit", "unit": "m/s", "default": 120.0, "min": 30.0, "max": 600.0, "step": 10.0},
            {"name": "obliquity_deg", "label": "Impact Obliquity Angle", "unit": "deg", "default": 30.0, "min": 0.0, "max": 80.0, "step": 5.0},
            {"name": "a_plug", "label": "Plug Inertia Ratio a", "unit": "-", "default": 1.0, "min": 0.4, "max": 1.0, "step": 0.05},
        ],
    },
    "CU-04": {
        "formula_id": "CU-04",
        "primary_output_key": "v_bl_mps",
        "output_label": "Wen (2000) CFRP Ballistic Limit V_bl",
        "output_unit": "m/s",
        "sweep_default_param": "thickness_m",
        "params": [
            {"name": "projectile_mass_kg", "label": "Pellet Mass (mp)", "unit": "kg", "default": 0.003, "min": 0.0002, "max": 0.05, "step": 0.0005},
            {"name": "diameter_m", "label": "Pellet Diameter (D)", "unit": "m", "default": 0.005, "min": 0.0015, "max": 0.02, "step": 0.0005},
            {"name": "thickness_m", "label": "CFRP Laminate Thickness (T)", "unit": "m", "default": 0.003, "min": 0.0005, "max": 0.015, "step": 0.0005},
            {"name": "rho_t_kg_m3", "label": "CFRP Density", "unit": "kg/m^3", "default": 1550.0, "min": 1100.0, "max": 2200.0, "step": 50.0},
            {"name": "sigma_e_pa", "label": "Elastic Limit sigma_e", "unit": "Pa", "default": 260.0e6, "min": 50.0e6, "max": 600.0e6, "step": 10.0e6},
        ],
    },
    "CU-08": {
        "formula_id": "CU-08",
        "primary_output_key": "penetration_m",
        "output_label": "Forrestal-Frew Concrete Depth",
        "output_unit": "m",
        "sweep_default_param": "velocity_mps",
        "params": [
            {"name": "mass_kg", "label": "Projectile Mass (M)", "unit": "kg", "default": 43.2, "min": 0.5, "max": 500.0, "step": 2.0},
            {"name": "diameter_m", "label": "Projectile Diameter (d)", "unit": "m", "default": 0.155, "min": 0.02, "max": 0.40, "step": 0.01},
            {"name": "velocity_mps", "label": "Impact Velocity (Vs)", "unit": "m/s", "default": 450.0, "min": 100.0, "max": 1200.0, "step": 25.0},
            {"name": "crh_psi", "label": "Ogive Nose CRH (psi)", "unit": "cal", "default": 3.0, "min": 1.0, "max": 10.0, "step": 0.5},
            {"name": "fc_mpa", "label": "Concrete Strength f'c", "unit": "MPa", "default": 35.0, "min": 15.0, "max": 120.0, "step": 5.0},
        ],
    },
    "CU-10": {
        "formula_id": "CU-10",
        "primary_output_key": "u_interface_mps",
        "output_label": "Penetration Interface Speed u",
        "output_unit": "m/s",
        "sweep_default_param": "v_mps",
        "params": [
            {"name": "v_mps", "label": "Rod Impact Velocity (v)", "unit": "m/s", "default": 1650.0, "min": 500.0, "max": 3000.0, "step": 50.0},
            {"name": "rho_p", "label": "Penetrator Density (WHA/DU)", "unit": "kg/m^3", "default": 17600.0, "min": 7800.0, "max": 19500.0, "step": 200.0},
            {"name": "rho_t", "label": "Target Armor Density (RHA)", "unit": "kg/m^3", "default": 7850.0, "min": 2700.0, "max": 10000.0, "step": 200.0},
            {"name": "y_p_pa", "label": "Rod Strength Yp", "unit": "Pa", "default": 1.1e9, "min": 0.2e9, "max": 2.5e9, "step": 0.1e9},
            {"name": "r_t_pa", "label": "Target Resistance Rt", "unit": "Pa", "default": 4.2e9, "min": 1.0e9, "max": 9.0e9, "step": 0.2e9},
        ],
    },
    "CU-11": {
        "formula_id": "CU-11",
        "primary_output_key": "_scalar",
        "output_label": "ERA Gurney Flyer-Plate Speed",
        "output_unit": "m/s",
        "sweep_default_param": "m_plate_kg_m2",
        "params": [
            {"name": "c_exp_kg_m2", "label": "Explosive Areal Mass (C)", "unit": "kg/m^2", "default": 4.5, "min": 1.0, "max": 20.0, "step": 0.5},
            {"name": "m_plate_kg_m2", "label": "Flyer Plate Areal Mass (M)", "unit": "kg/m^2", "default": 18.0, "min": 2.0, "max": 60.0, "step": 1.0},
            {"name": "gurney_vel_mps", "label": "Explosive Gurney Velocity", "unit": "m/s", "default": 2400.0, "min": 1800.0, "max": 2900.0, "step": 50.0},
        ],
    },
    "SE-01": {
        "formula_id": "SE-01",
        "primary_output_key": "_scalar",
        "output_label": "Radar Max Detection Range",
        "output_unit": "m",
        "sweep_default_param": "rcs_m2",
        "params": [
            {"name": "pt_w", "label": "Transmit Peak Power (Pt)", "unit": "W", "default": 250.0, "min": 1.0, "max": 10000.0, "step": 25.0},
            {"name": "gain_dbi", "label": "Antenna Gain (G)", "unit": "dBi", "default": 26.0, "min": 6.0, "max": 45.0, "step": 1.0},
            {"name": "freq_ghz", "label": "Carrier Frequency (f)", "unit": "GHz", "default": 15.0, "min": 1.0, "max": 94.0, "step": 1.0},
            {"name": "rcs_m2", "label": "Target RCS (sigma)", "unit": "m^2", "default": 0.015, "min": 0.0005, "max": 1.0, "step": 0.005},
            {"name": "snr_min_db", "label": "Required SNR_min", "unit": "dB", "default": 13.0, "min": 5.0, "max": 25.0, "step": 0.5},
        ],
    },
    "SE-03": {
        "formula_id": "SE-03",
        "primary_output_key": "radar_range_multiplier",
        "output_label": "Micro-Doppler Range Gain Multiplier",
        "output_unit": "x",
        "sweep_default_param": "rpm",
        "params": [
            {"name": "n_blades", "label": "Blades per Rotor", "unit": "-", "default": 3, "min": 2, "max": 6, "step": 1},
            {"name": "rotor_radius_m", "label": "Rotor Radius", "unit": "m", "default": 0.12, "min": 0.03, "max": 0.50, "step": 0.01},
            {"name": "rpm", "label": "Rotor Speed", "unit": "RPM", "default": 12000.0, "min": 2000.0, "max": 30000.0, "step": 500.0},
            {"name": "radar_freq_ghz", "label": "Radar Frequency", "unit": "GHz", "default": 15.0, "min": 1.0, "max": 77.0, "step": 1.0},
            {"name": "aspect_deg", "label": "Aspect Angle", "unit": "deg", "default": 0.0, "min": 0.0, "max": 85.0, "step": 5.0},
            {"name": "n_rotors", "label": "Rotor Count", "unit": "-", "default": 4, "min": 1, "max": 8, "step": 1},
        ],
    },
    "SE-05": {
        "formula_id": "SE-05",
        "primary_output_key": "_scalar",
        "output_label": "EW Jamming-to-Signal Ratio (J/S)",
        "output_unit": "dB",
        "sweep_default_param": "r_jam_m",
        "params": [
            {"name": "pj_w", "label": "Jammer Power (Pj)", "unit": "W", "default": 500.0, "min": 1.0, "max": 10000.0, "step": 50.0},
            {"name": "gj_dbi", "label": "Jammer Antenna Gain (Gj)", "unit": "dBi", "default": 10.0, "min": 0.0, "max": 30.0, "step": 1.0},
            {"name": "r_jam_m", "label": "Jammer Range (Rj)", "unit": "m", "default": 1500.0, "min": 50.0, "max": 20000.0, "step": 100.0},
            {"name": "ps_w", "label": "Protected Signal Power (Ps)", "unit": "W", "default": 2.0, "min": 0.1, "max": 500.0, "step": 0.5},
            {"name": "gs_dbi", "label": "Signal Antenna Gain (Gs)", "unit": "dBi", "default": 3.0, "min": 0.0, "max": 25.0, "step": 1.0},
            {"name": "r_sig_m", "label": "Protected Link Range (Rs)", "unit": "m", "default": 3000.0, "min": 50.0, "max": 30000.0, "step": 100.0},
        ],
    },
    "SE-07": {
        "formula_id": "SE-07",
        "primary_output_key": "_scalar",
        "output_label": "Sound Pressure Level Lp(R)",
        "output_unit": "dB",
        "sweep_default_param": "range_m",
        "params": [
            {"name": "lw_db", "label": "Source Sound Power Lw", "unit": "dB", "default": 165.0, "min": 90.0, "max": 210.0, "step": 2.0},
            {"name": "range_m", "label": "Stand-Off Distance (R)", "unit": "m", "default": 50.0, "min": 1.0, "max": 500.0, "step": 5.0},
            {"name": "alpha_db_per_m", "label": "Atmospheric Absorption", "unit": "dB/m", "default": 0.005, "min": 0.0, "max": 0.05, "step": 0.001},
        ],
    },
    "FC-07": {
        "formula_id": "FC-07",
        "primary_output_key": "years_to_critical",
        "output_label": "Propellant Years to Critical Stabilizer",
        "output_unit": "yr",
        "sweep_default_param": "temp_c",
        "params": [
            {"name": "temp_c", "label": "Equivalent Storage Temp", "unit": "C", "default": 40.0, "min": 0.0, "max": 75.0, "step": 2.5},
            {"name": "ea_j_mol", "label": "Activation Energy (Ea)", "unit": "J/mol", "default": 95000.0, "min": 70000.0, "max": 130000.0, "step": 1000.0},
            {"name": "initial_pct", "label": "Initial Stabilizer %", "unit": "%", "default": 1.45, "min": 0.4, "max": 3.0, "step": 0.05},
            {"name": "critical_pct", "label": "Critical Threshold %", "unit": "%", "default": 0.20, "min": 0.1, "max": 0.6, "step": 0.05},
        ],
    },
    "FC-08": {
        "formula_id": "FC-08",
        "primary_output_key": "delta_fk",
        "output_label": "Frank-Kamenetskii Parameter delta",
        "output_unit": "-",
        "sweep_default_param": "t_amb_c",
        "params": [
            {"name": "radius_m", "label": "Charge Half-Thickness r0", "unit": "m", "default": 0.04, "min": 0.005, "max": 0.30, "step": 0.005},
            {"name": "t_amb_c", "label": "Ambient Temperature", "unit": "C", "default": 71.0, "min": 20.0, "max": 220.0, "step": 5.0},
            {"name": "ea_j_mol", "label": "Activation Energy (Ea)", "unit": "J/mol", "default": 135000.0, "min": 80000.0, "max": 180000.0, "step": 2500.0},
            {"name": "lambda_w_mk", "label": "Thermal Conductivity", "unit": "W/(m*K)", "default": 0.22, "min": 0.05, "max": 1.0, "step": 0.02},
        ],
    },
    "VV-01": {
        "formula_id": "VV-01",
        "primary_output_key": "validation_ratio",
        "output_label": "ASME V&V 20 Ratio |E| / u_val",
        "output_unit": "-",
        "sweep_default_param": "sim_val",
        "params": [
            {"name": "sim_val", "label": "Simulation Prediction (S)", "unit": "-", "default": 42.5, "min": 10.0, "max": 100.0, "step": 0.5},
            {"name": "exp_val", "label": "Experimental Mean (D)", "unit": "-", "default": 40.0, "min": 10.0, "max": 100.0, "step": 0.5},
            {"name": "u_num", "label": "Numerical Uncertainty u_num", "unit": "-", "default": 0.4, "min": 0.0, "max": 5.0, "step": 0.1},
            {"name": "u_input", "label": "Input Uncertainty u_input", "unit": "-", "default": 1.8, "min": 0.0, "max": 10.0, "step": 0.2},
            {"name": "u_data", "label": "Experimental Uncertainty u_D", "unit": "-", "default": 1.5, "min": 0.0, "max": 10.0, "step": 0.2},
        ],
    },
    "VV-03": {
        "formula_id": "VV-03",
        "primary_output_key": "llr",
        "output_label": "Wald SPRT Log-Likelihood Ratio",
        "output_unit": "-",
        "sweep_default_param": "passes",
        "params": [
            {"name": "passes", "label": "Observed Kills / Passes (d)", "unit": "count", "default": 18, "min": 0, "max": 60, "step": 1},
            {"name": "total", "label": "Total Rounds Fired (n)", "unit": "count", "default": 20, "min": 1, "max": 60, "step": 1},
            {"name": "p0", "label": "Null Rate H0 (p0)", "unit": "-", "default": 0.70, "min": 0.05, "max": 0.90, "step": 0.05},
            {"name": "p1", "label": "Target Rate H1 (p1)", "unit": "-", "default": 0.90, "min": 0.10, "max": 0.99, "step": 0.05},
        ],
    },
    "VV-08": {
        "formula_id": "VV-08",
        "primary_output_key": "_scalar",
        "output_label": "Matern-5/2 Covariance k(r)",
        "output_unit": "-",
        "sweep_default_param": "r_dist",
        "params": [
            {"name": "r_dist", "label": "Separation Distance (r)", "unit": "-", "default": 0.5, "min": 0.0, "max": 5.0, "step": 0.1},
            {"name": "length_scale", "label": "Correlation Length (ell)", "unit": "-", "default": 1.0, "min": 0.1, "max": 5.0, "step": 0.1},
            {"name": "sigma_f", "label": "Signal Std (sigma_f)", "unit": "-", "default": 1.0, "min": 0.1, "max": 5.0, "step": 0.1},
        ],
    },
    # Additional v2.6.0 live sandboxes (23 -> 56 total)
    "EA-10": {
        "formula_id": "EA-10",
        "primary_output_key": "beta_deg",
        "output_label": "Oblique Shock Wave Angle beta",
        "output_unit": "deg",
        "sweep_default_param": "wedge_deg",
        "params": [
            {"name": "mach", "label": "Upstream Mach (M1)", "unit": "-", "default": 2.5, "min": 1.2, "max": 6.0, "step": 0.1},
            {"name": "wedge_deg", "label": "Wedge Deflection Angle (theta)", "unit": "deg", "default": 12.0, "min": 0.0, "max": 45.0, "step": 1.0},
            {"name": "gamma", "label": "Specific Heat Ratio (gamma)", "unit": "-", "default": 1.4, "min": 1.1, "max": 1.67, "step": 0.05},
        ],
    },
    "EA-11": {
        "formula_id": "EA-11",
        "primary_output_key": "mach_downstream",
        "output_label": "Expanded Mach Number M2",
        "output_unit": "-",
        "sweep_default_param": "turn_deg",
        "params": [
            {"name": "mach", "label": "Upstream Mach (M1)", "unit": "-", "default": 2.0, "min": 1.05, "max": 6.0, "step": 0.1},
            {"name": "turn_deg", "label": "Expansion Turn Angle (theta)", "unit": "deg", "default": 10.0, "min": 0.0, "max": 40.0, "step": 1.0},
            {"name": "gamma", "label": "Specific Heat Ratio (gamma)", "unit": "-", "default": 1.4, "min": 1.1, "max": 1.67, "step": 0.05},
        ],
    },
    "SE-09": {
        "formula_id": "SE-09",
        "primary_output_key": "spl_refraction_delta_db",
        "output_label": "Acoustic Refraction Delta SPL",
        "output_unit": "dB",
        "sweep_default_param": "temp_grad_c_per_100m",
        "params": [
            {"name": "range_m", "label": "Ground Range (R)", "unit": "m", "default": 250.0, "min": 20.0, "max": 1500.0, "step": 25.0},
            {"name": "source_height_m", "label": "Source Height AGL", "unit": "m", "default": 2.0, "min": 0.5, "max": 30.0, "step": 0.5},
            {"name": "temp_grad_c_per_100m", "label": "Temp Gradient dT/dz", "unit": "C/100m", "default": -0.65, "min": -3.0, "max": 3.0, "step": 0.2},
            {"name": "wind_grad_mps_per_100m", "label": "Wind Shear du/dz", "unit": "m/s/100m", "default": 0.0, "min": -5.0, "max": 5.0, "step": 0.5},
            {"name": "temp_c", "label": "Ambient Temp", "unit": "C", "default": 15.0, "min": -20.0, "max": 45.0, "step": 2.0},
        ],
    },
    "IB-03": {
        "formula_id": "IB-03",
        "primary_output_key": "_scalar",
        "output_label": "Noble-Abel Chamber Pressure",
        "output_unit": "Pa",
        "sweep_default_param": "z",
        "params": [
            {"name": "C_kg", "label": "Charge Mass (C)", "unit": "kg", "default": 5.0, "min": 0.1, "max": 25.0, "step": 0.5},
            {"name": "z", "label": "Burnt Charge Fraction (z)", "unit": "-", "default": 0.65, "min": 0.05, "max": 1.0, "step": 0.05},
            {"name": "F_J_kg", "label": "Propellant Impetus (F)", "unit": "J/kg", "default": 1.05e6, "min": 5.0e5, "max": 1.4e6, "step": 5.0e4},
            {"name": "V_g_m3", "label": "Gas Volume (Vg)", "unit": "m^3", "default": 0.015, "min": 0.005, "max": 0.08, "step": 0.002},
            {"name": "eta_m3_kg", "label": "Covolume (eta)", "unit": "m^3/kg", "default": 0.001, "min": 0.0005, "max": 0.0015, "step": 0.0001},
        ],
    },
    "IB-06": {
        "formula_id": "IB-06",
        "primary_output_key": "efficiency",
        "output_label": "Interior Ballistic Efficiency",
        "output_unit": "-",
        "sweep_default_param": "v_m_mps",
        "params": [
            {"name": "m_p_kg", "label": "Projectile Mass", "unit": "kg", "default": 43.2, "min": 0.5, "max": 100.0, "step": 1.0},
            {"name": "v_m_mps", "label": "Muzzle Velocity", "unit": "m/s", "default": 827.0, "min": 200.0, "max": 1400.0, "step": 25.0},
            {"name": "C_kg", "label": "Charge Mass", "unit": "kg", "default": 11.5, "min": 0.1, "max": 30.0, "step": 0.5},
            {"name": "F_J_kg", "label": "Propellant Impetus", "unit": "J/kg", "default": 1.0e6, "min": 6.0e5, "max": 1.4e6, "step": 5.0e4},
            {"name": "gamma", "label": "Specific Heat Ratio", "unit": "-", "default": 1.25, "min": 1.15, "max": 1.35, "step": 0.02},
        ],
    },
    "EB-02": {
        "formula_id": "EB-02",
        "primary_output_key": "cd",
        "output_label": "G7 Standard Drag Coefficient Cd",
        "output_unit": "-",
        "sweep_default_param": "mach",
        "params": [
            {"name": "mach", "label": "Mach Number", "unit": "-", "default": 1.5, "min": 0.2, "max": 4.0, "step": 0.1},
            {"name": "m_kg", "label": "Projectile Mass", "unit": "kg", "default": 43.2, "min": 0.005, "max": 100.0, "step": 1.0},
            {"name": "d_m", "label": "Calibre Diameter", "unit": "m", "default": 0.155, "min": 0.005, "max": 0.30, "step": 0.005},
            {"name": "i_form", "label": "Form Factor (i)", "unit": "-", "default": 1.0, "min": 0.6, "max": 1.6, "step": 0.05},
        ],
    },
    "EB-06": {
        "formula_id": "EB-06",
        "primary_output_key": "_scalar",
        "output_label": "Spin Damping Rate dp/dt",
        "output_unit": "rad/s^2",
        "sweep_default_param": "v_rel_mag_mps",
        "params": [
            {"name": "p_spin_rad_s", "label": "Axial Spin Rate (p)", "unit": "rad/s", "default": 1600.0, "min": 100.0, "max": 5000.0, "step": 100.0},
            {"name": "v_rel_mag_mps", "label": "Airspeed", "unit": "m/s", "default": 800.0, "min": 100.0, "max": 1500.0, "step": 50.0},
            {"name": "rho_kg_m3", "label": "Air Density", "unit": "kg/m^3", "default": 1.225, "min": 0.2, "max": 1.5, "step": 0.05},
            {"name": "d_m", "label": "Calibre Diameter", "unit": "m", "default": 0.155, "min": 0.005, "max": 0.25, "step": 0.005},
            {"name": "ix_kg_m2", "label": "Axial Inertia Ix", "unit": "kg*m^2", "default": 0.145, "min": 1e-6, "max": 2.0, "step": 0.01},
        ],
    },
    "EB-08": {
        "formula_id": "EB-08",
        "primary_output_key": "_scalar",
        "output_label": "Miller Twist Stability Sg",
        "output_unit": "-",
        "sweep_default_param": "twist_in_per_turn",
        "params": [
            {"name": "m_grains", "label": "Bullet Weight", "unit": "gr", "default": 175.0, "min": 40.0, "max": 750.0, "step": 5.0},
            {"name": "d_in", "label": "Bullet Diameter", "unit": "in", "default": 0.308, "min": 0.17, "max": 0.51, "step": 0.01},
            {"name": "length_in", "label": "Bullet Length", "unit": "in", "default": 1.24, "min": 0.5, "max": 2.5, "step": 0.05},
            {"name": "twist_in_per_turn", "label": "Rifling Twist", "unit": "in/turn", "default": 10.0, "min": 5.0, "max": 20.0, "step": 0.5},
            {"name": "v_fps", "label": "Muzzle Velocity", "unit": "fps", "default": 2650.0, "min": 1000.0, "max": 3800.0, "step": 50.0},
            {"name": "h_ft", "label": "Altitude", "unit": "ft", "default": 0.0, "min": 0.0, "max": 12000.0, "step": 500.0},
        ],
    },
    "EB-09": {
        "formula_id": "EB-09",
        "primary_output_key": "_scalar",
        "output_label": "Muzzle Spin Rate p0",
        "output_unit": "rad/s",
        "sweep_default_param": "twist_cal_per_turn",
        "params": [
            {"name": "v0_mps", "label": "Muzzle Velocity", "unit": "m/s", "default": 827.0, "min": 200.0, "max": 1500.0, "step": 25.0},
            {"name": "twist_cal_per_turn", "label": "Twist Rate", "unit": "cal/turn", "default": 20.0, "min": 10.0, "max": 45.0, "step": 1.0},
            {"name": "d_m", "label": "Calibre Diameter", "unit": "m", "default": 0.155, "min": 0.005, "max": 0.25, "step": 0.005},
        ],
    },
    "EB-11": {
        "formula_id": "EB-11",
        "primary_output_key": "_scalar",
        "output_label": "Vacuum Ballistic Range",
        "output_unit": "m",
        "sweep_default_param": "theta_deg",
        "params": [
            {"name": "v0_mps", "label": "Muzzle Velocity", "unit": "m/s", "default": 827.0, "min": 100.0, "max": 1600.0, "step": 25.0},
            {"name": "theta_deg", "label": "Launch Elevation", "unit": "deg", "default": 45.0, "min": 5.0, "max": 85.0, "step": 2.5},
        ],
    },
    "EB-17": {
        "formula_id": "EB-17",
        "primary_output_key": "_scalar",
        "output_label": "Remaining Fragment Velocity",
        "output_unit": "m/s",
        "sweep_default_param": "R_m",
        "params": [
            {"name": "v0_mps", "label": "Initial Velocity", "unit": "m/s", "default": 1200.0, "min": 200.0, "max": 2500.0, "step": 50.0},
            {"name": "R_m", "label": "Stand-Off Range", "unit": "m", "default": 50.0, "min": 5.0, "max": 400.0, "step": 10.0},
            {"name": "m_kg", "label": "Fragment Mass", "unit": "kg", "default": 0.015, "min": 0.001, "max": 0.5, "step": 0.005},
            {"name": "A_p_m2", "label": "Presented Area", "unit": "m^2", "default": 0.00025, "min": 1e-5, "max": 0.005, "step": 5e-5},
            {"name": "cd", "label": "Drag Coefficient", "unit": "-", "default": 1.29, "min": 0.4, "max": 1.8, "step": 0.05},
        ],
    },
    "DA-03": {
        "formula_id": "DA-03",
        "primary_output_key": "_scalar",
        "output_label": "Circular CEP",
        "output_unit": "m",
        "sweep_default_param": "sigma",
        "params": [
            {"name": "sigma", "label": "1D Standard Deviation (sigma)", "unit": "m", "default": 25.0, "min": 0.5, "max": 200.0, "step": 2.5},
        ],
    },
    "DA-04": {
        "formula_id": "DA-04",
        "primary_output_key": "_scalar",
        "output_label": "Elliptical CEP Approx",
        "output_unit": "m",
        "sweep_default_param": "sigma_x",
        "params": [
            {"name": "sigma_x", "label": "Range Sigma (x)", "unit": "m", "default": 35.0, "min": 1.0, "max": 200.0, "step": 5.0},
            {"name": "sigma_y", "label": "Deflection Sigma (y)", "unit": "m", "default": 18.0, "min": 1.0, "max": 200.0, "step": 2.0},
        ],
    },
    "DA-05": {
        "formula_id": "DA-05",
        "primary_output_key": "_scalar",
        "output_label": "Radial Miss CDF P(r <= R)",
        "output_unit": "-",
        "sweep_default_param": "R_m",
        "params": [
            {"name": "R_m", "label": "Target Circle Radius", "unit": "m", "default": 30.0, "min": 1.0, "max": 200.0, "step": 5.0},
            {"name": "sigma", "label": "1D Radial Sigma", "unit": "m", "default": 25.0, "min": 1.0, "max": 150.0, "step": 2.5},
        ],
    },
    "DA-07": {
        "formula_id": "DA-07",
        "primary_output_key": "_scalar",
        "output_label": "Linear Dispersion Sigma",
        "output_unit": "m",
        "sweep_default_param": "range_m",
        "params": [
            {"name": "range_m", "label": "Range", "unit": "m", "default": 1000.0, "min": 50.0, "max": 20000.0, "step": 100.0},
            {"name": "sigma_mils", "label": "Angular Error (NATO mils)", "unit": "mils", "default": 2.0, "min": 0.1, "max": 20.0, "step": 0.2},
        ],
    },
    "TB-01": {
        "formula_id": "TB-01",
        "primary_output_key": "_scalar",
        "output_label": "Scaled Distance Z",
        "output_unit": "m/kg^(1/3)",
        "sweep_default_param": "R_m",
        "params": [
            {"name": "R_m", "label": "Standoff Distance", "unit": "m", "default": 25.0, "min": 1.0, "max": 500.0, "step": 5.0},
            {"name": "W_kg", "label": "TNT Mass", "unit": "kg", "default": 100.0, "min": 0.1, "max": 5000.0, "step": 10.0},
        ],
    },
    "TB-04": {
        "formula_id": "TB-04",
        "primary_output_key": "_scalar",
        "output_label": "Kinney-Graham Overpressure",
        "output_unit": "kPa",
        "sweep_default_param": "Z",
        "params": [
            {"name": "Z", "label": "Scaled Distance (Z)", "unit": "m/kg^(1/3)", "default": 3.0, "min": 0.2, "max": 30.0, "step": 0.5},
            {"name": "Pa_kPa", "label": "Ambient Pressure", "unit": "kPa", "default": 101.325, "min": 50.0, "max": 110.0, "step": 1.0},
        ],
    },
    "TB-05": {
        "formula_id": "TB-05",
        "primary_output_key": "_scalar",
        "output_label": "Dynamic Blast Pressure q",
        "output_unit": "kPa",
        "sweep_default_param": "Ps",
        "params": [
            {"name": "Ps", "label": "Incident Overpressure (Ps)", "unit": "kPa", "default": 150.0, "min": 5.0, "max": 2000.0, "step": 25.0},
            {"name": "Pa", "label": "Ambient Pressure", "unit": "kPa", "default": 101.325, "min": 50.0, "max": 110.0, "step": 1.0},
        ],
    },
    "TB-07": {
        "formula_id": "TB-07",
        "primary_output_key": "_scalar",
        "output_label": "Normal Reflected Pressure Pr",
        "output_unit": "kPa",
        "sweep_default_param": "Ps",
        "params": [
            {"name": "Ps", "label": "Incident Overpressure (Ps)", "unit": "kPa", "default": 150.0, "min": 5.0, "max": 2000.0, "step": 25.0},
            {"name": "Pa", "label": "Ambient Pressure", "unit": "kPa", "default": 101.325, "min": 50.0, "max": 110.0, "step": 1.0},
        ],
    },
    "TB-08": {
        "formula_id": "TB-08",
        "primary_output_key": "_scalar",
        "output_label": "Friedlander Pressure p(t)",
        "output_unit": "kPa",
        "sweep_default_param": "t_ms",
        "params": [
            {"name": "t_ms", "label": "Time Since Arrival", "unit": "ms", "default": 2.0, "min": 0.0, "max": 25.0, "step": 0.5},
            {"name": "Ps_kPa", "label": "Peak Overpressure", "unit": "kPa", "default": 120.0, "min": 5.0, "max": 1000.0, "step": 10.0},
            {"name": "td_ms", "label": "Positive Duration", "unit": "ms", "default": 10.0, "min": 1.0, "max": 50.0, "step": 1.0},
        ],
    },
    "TB-10": {
        "formula_id": "TB-10",
        "primary_output_key": "_scalar",
        "output_label": "Brick-House Damage Range",
        "output_unit": "m",
        "sweep_default_param": "M_kg",
        "params": [
            {"name": "M_kg", "label": "Explosive Mass (NEQ)", "unit": "kg", "default": 500.0, "min": 1.0, "max": 20000.0, "step": 50.0},
        ],
    },
    "TB-16": {
        "formula_id": "TB-16",
        "primary_output_key": "dose",
        "output_label": "Thermal Dose Units",
        "output_unit": "TDU",
        "sweep_default_param": "q_kw_m2",
        "params": [
            {"name": "q_kw_m2", "label": "Thermal Flux", "unit": "kW/m^2", "default": 15.0, "min": 1.0, "max": 100.0, "step": 2.0},
            {"name": "t_exposure_s", "label": "Exposure Duration", "unit": "s", "default": 10.0, "min": 0.5, "max": 60.0, "step": 1.0},
        ],
    },
    "TF-04": {
        "formula_id": "TF-04",
        "primary_output_key": "total_fragments",
        "output_label": "Mott Total Fragment Count",
        "output_unit": "count",
        "sweep_default_param": "t_in",
        "params": [
            {"name": "M0_kg", "label": "Casing Mass", "unit": "kg", "default": 32.0, "min": 0.5, "max": 150.0, "step": 1.0},
            {"name": "t_in", "label": "Wall Thickness", "unit": "in", "default": 0.5, "min": 0.08, "max": 2.0, "step": 0.05},
            {"name": "d_in", "label": "Casing Inner Diameter", "unit": "in", "default": 5.0, "min": 1.0, "max": 12.0, "step": 0.5},
            {"name": "B", "label": "Mott Constant (B)", "unit": "lb^0.5/in^...", "default": 0.0779, "min": 0.04, "max": 0.14, "step": 0.005},
        ],
    },
    "TF-06": {
        "formula_id": "TF-06",
        "primary_output_key": "A_m2",
        "output_label": "Fragment Presented Area",
        "output_unit": "m^2",
        "sweep_default_param": "m_kg",
        "params": [
            {"name": "m_kg", "label": "Fragment Mass", "unit": "kg", "default": 0.015, "min": 0.0005, "max": 0.5, "step": 0.005},
        ],
    },
    "TF-08": {
        "formula_id": "TF-08",
        "primary_output_key": "_scalar",
        "output_label": "Taylor Spray Angle",
        "output_unit": "rad",
        "sweep_default_param": "v0_mps",
        "params": [
            {"name": "v0_mps", "label": "Initial Fragment Speed", "unit": "m/s", "default": 1200.0, "min": 300.0, "max": 2500.0, "step": 50.0},
            {"name": "D_det_mps", "label": "Detonation Velocity", "unit": "m/s", "default": 7980.0, "min": 4000.0, "max": 9200.0, "step": 100.0},
        ],
    },
    "TF-09": {
        "formula_id": "TF-09",
        "primary_output_key": "p_kill",
        "output_label": "Poisson Kill Probability",
        "output_unit": "-",
        "sweep_default_param": "rho_f_m2",
        "params": [
            {"name": "rho_f_m2", "label": "Fragment Density", "unit": "frags/m^2", "default": 1.5, "min": 0.05, "max": 10.0, "step": 0.25},
            {"name": "A_target_m2", "label": "Target Vulnerable Area", "unit": "m^2", "default": 0.56, "min": 0.01, "max": 5.0, "step": 0.05},
            {"name": "pk_given_hit", "label": "Conditional P(kill|hit)", "unit": "-", "default": 0.75, "min": 0.05, "max": 1.0, "step": 0.05},
        ],
    },
    "TP-02": {
        "formula_id": "TP-02",
        "primary_output_key": "_scalar",
        "output_label": "Hydrodynamic Jet Penetration",
        "output_unit": "m",
        "sweep_default_param": "L_jet_m",
        "params": [
            {"name": "L_jet_m", "label": "Effective Jet Length", "unit": "m", "default": 0.35, "min": 0.05, "max": 1.2, "step": 0.05},
            {"name": "rho_jet_kg_m3", "label": "Jet Density (Cu)", "unit": "kg/m^3", "default": 8960.0, "min": 2700.0, "max": 19000.0, "step": 200.0},
            {"name": "rho_target_kg_m3", "label": "Target Density (RHA)", "unit": "kg/m^3", "default": 7850.0, "min": 2000.0, "max": 10000.0, "step": 200.0},
        ],
    },
    "TP-04": {
        "formula_id": "TP-04",
        "primary_output_key": "_scalar",
        "output_label": "Lambert-Jonas Residual Speed",
        "output_unit": "m/s",
        "sweep_default_param": "v_s_mps",
        "params": [
            {"name": "v_s_mps", "label": "Striking Velocity", "unit": "m/s", "default": 800.0, "min": 100.0, "max": 2000.0, "step": 25.0},
            {"name": "v_bl_mps", "label": "Ballistic Limit Vbl", "unit": "m/s", "default": 420.0, "min": 50.0, "max": 1200.0, "step": 20.0},
            {"name": "a", "label": "LJ Scaling Factor (a)", "unit": "-", "default": 0.92, "min": 0.4, "max": 1.0, "step": 0.02},
            {"name": "p", "label": "LJ Exponent (p)", "unit": "-", "default": 2.0, "min": 1.5, "max": 3.5, "step": 0.1},
        ],
    },
    "TP-05": {
        "formula_id": "TP-05",
        "primary_output_key": "_scalar",
        "output_label": "Line-of-Sight Armor Thickness",
        "output_unit": "m",
        "sweep_default_param": "obliquity_deg",
        "params": [
            {"name": "t_plate_m", "label": "Normal Plate Thickness", "unit": "m", "default": 0.05, "min": 0.005, "max": 0.5, "step": 0.005},
            {"name": "obliquity_deg", "label": "Obliquity Angle", "unit": "deg", "default": 45.0, "min": 0.0, "max": 80.0, "step": 2.5},
        ],
    },
    "TP-06": {
        "formula_id": "TP-06",
        "primary_output_key": "_scalar",
        "output_label": "Perforation Probability",
        "output_unit": "-",
        "sweep_default_param": "v_striking_mps",
        "params": [
            {"name": "v_striking_mps", "label": "Striking Velocity", "unit": "m/s", "default": 450.0, "min": 100.0, "max": 1000.0, "step": 10.0},
            {"name": "v50_mps", "label": "V50 Limit", "unit": "m/s", "default": 420.0, "min": 100.0, "max": 900.0, "step": 10.0},
            {"name": "sigma_v50_mps", "label": "V50 Std Dev", "unit": "m/s", "default": 25.0, "min": 2.0, "max": 80.0, "step": 2.0},
        ],
    },
    "TV-03": {
        "formula_id": "TV-03",
        "primary_output_key": "_scalar",
        "output_label": "Cookie-Cutter SSPK",
        "output_unit": "-",
        "sweep_default_param": "lethal_radius_m",
        "params": [
            {"name": "lethal_radius_m", "label": "Lethal Radius", "unit": "m", "default": 18.0, "min": 1.0, "max": 100.0, "step": 2.0},
            {"name": "sigma_m", "label": "1D Delivery Sigma", "unit": "m", "default": 25.0, "min": 1.0, "max": 150.0, "step": 2.5},
        ],
    },
    "TV-04": {
        "formula_id": "TV-04",
        "primary_output_key": "_scalar",
        "output_label": "Carleton SSPK",
        "output_unit": "-",
        "sweep_default_param": "sigma_m",
        "params": [
            {"name": "R_m", "label": "Effective Lethal Radius", "unit": "m", "default": 18.0, "min": 1.0, "max": 100.0, "step": 2.0},
            {"name": "sigma_m", "label": "1D Delivery Sigma", "unit": "m", "default": 25.0, "min": 1.0, "max": 150.0, "step": 2.5},
            {"name": "bias_m", "label": "Mean Bias Offset", "unit": "m", "default": 5.0, "min": 0.0, "max": 60.0, "step": 2.0},
            {"name": "p_dud", "label": "Fuze Dud Rate", "unit": "-", "default": 0.02, "min": 0.0, "max": 0.5, "step": 0.01},
        ],
    },
    "MC-02": {
        "formula_id": "MC-02",
        "primary_output_key": "p_hat",
        "output_label": "Wilson Proportion Estimate",
        "output_unit": "-",
        "sweep_default_param": "k",
        "params": [
            {"name": "k", "label": "Successes (k)", "unit": "count", "default": 18, "min": 0, "max": 100, "step": 1},
            {"name": "n", "label": "Trials (n)", "unit": "count", "default": 20, "min": 1, "max": 100, "step": 1},
            {"name": "confidence", "label": "Confidence Level", "unit": "-", "default": 0.95, "min": 0.50, "max": 0.99, "step": 0.01},
        ],
    },
    "CU-12": {
        "formula_id": "CU-12",
        "primary_output_key": "min_safe_intercept_range_m",
        "output_label": "Minimum Safe Intercept Range (R_min,safe)",
        "output_unit": "m",
        "sweep_default_param": "approach_speed_mps",
        "params": [
            {"name": "intercept_alt_m", "label": "Intercept Altitude", "unit": "m", "default": 22.0, "min": 5.0, "max": 80.0, "step": 5.0},
            {"name": "approach_speed_mps", "label": "Approach Speed", "unit": "m/s", "default": 32.0, "min": 5.0, "max": 80.0, "step": 5.0},
            {"name": "dive_angle_deg", "label": "Dive Angle", "unit": "deg", "default": 20.0, "min": 5.0, "max": 75.0, "step": 5.0},
            {"name": "mass_kg", "label": "Drone Mass", "unit": "kg", "default": 2.1, "min": 0.5, "max": 50.0, "step": 0.5},
            {"name": "drag_area_m2", "label": "Drag Area CdA", "unit": "m^2", "default": 0.042, "min": 0.01, "max": 0.25, "step": 0.01},
            {"name": "warhead_tnt_kg", "label": "Warhead TNT Eq.", "unit": "kg", "default": 0.35, "min": 0.0, "max": 10.0, "step": 0.1},
        ],
    },
    "CU-13": {
        "formula_id": "CU-13",
        "primary_output_key": "total_tilt_deg",
        "output_label": "Total Coupled Tilt Angle",
        "output_unit": "deg",
        "sweep_default_param": "speed_mps",
        "params": [
            {"name": "speed_mps", "label": "Forward Speed", "unit": "m/s", "default": 25.0, "min": 0.0, "max": 45.0, "step": 2.5},
            {"name": "accel_fwd_mps2", "label": "Forward Accel", "unit": "m/s^2", "default": 4.0, "min": -10.0, "max": 20.0, "step": 1.0},
            {"name": "accel_lat_mps2", "label": "Lateral Accel", "unit": "m/s^2", "default": 8.0, "min": -25.0, "max": 25.0, "step": 1.0},
            {"name": "mass_kg", "label": "Drone Mass", "unit": "kg", "default": 2.1, "min": 0.5, "max": 20.0, "step": 0.5},
            {"name": "drag_area_m2", "label": "Drag Area CdA", "unit": "m^2", "default": 0.042, "min": 0.01, "max": 0.20, "step": 0.01},
        ],
    },
    "CU-14": {
        "formula_id": "CU-14",
        "primary_output_key": "single_round_pk",
        "output_label": "Single-Round Airburst Pk",
        "output_unit": "-",
        "sweep_default_param": "fuze_jitter_ms",
        "params": [
            {"name": "slant_range_m", "label": "Slant Range", "unit": "m", "default": 350.0, "min": 50.0, "max": 1200.0, "step": 50.0},
            {"name": "standoff_m", "label": "Burst Standoff", "unit": "m", "default": 12.0, "min": 3.0, "max": 30.0, "step": 1.0},
            {"name": "fuze_jitter_ms", "label": "Fuze Timing Jitter", "unit": "ms", "default": 0.65, "min": 0.1, "max": 3.0, "step": 0.1},
            {"name": "n_sub", "label": "Sub-Projectiles", "unit": "count", "default": 152, "min": 20, "max": 400, "step": 10},
            {"name": "cone_half_deg", "label": "Cone Half-Angle", "unit": "deg", "default": 7.5, "min": 3.0, "max": 18.0, "step": 0.5},
            {"name": "target_area_m2", "label": "Target Area", "unit": "m^2", "default": 0.028, "min": 0.005, "max": 0.20, "step": 0.005},
        ],
    },
    "SE-10": {
        "formula_id": "SE-10",
        "primary_output_key": "required_dwell_s",
        "output_label": "Required HEL Dwell Time",
        "output_unit": "s",
        "sweep_default_param": "slant_range_m",
        "params": [
            {"name": "slant_range_m", "label": "Slant Range", "unit": "m", "default": 400.0, "min": 50.0, "max": 1500.0, "step": 50.0},
            {"name": "laser_power_kw", "label": "Laser Power", "unit": "kW", "default": 15.0, "min": 2.0, "max": 100.0, "step": 2.0},
            {"name": "extinction_per_km", "label": "Atm. Extinction", "unit": "1/km", "default": 0.08, "min": 0.02, "max": 4.0, "step": 0.05},
            {"name": "fluence_j_cm2", "label": "Burn-Through Fluence", "unit": "J/cm^2", "default": 850.0, "min": 150.0, "max": 2000.0, "step": 50.0},
            {"name": "drone_speed_mps", "label": "Drone Speed", "unit": "m/s", "default": 25.0, "min": 5.0, "max": 80.0, "step": 5.0},
        ],
    },
    "SE-11": {
        "formula_id": "SE-11",
        "primary_output_key": "js_ratio_db",
        "output_label": "Jammer-to-Signal Ratio (J/S)",
        "output_unit": "dB",
        "sweep_default_param": "jammer_range_m",
        "params": [
            {"name": "jammer_range_m", "label": "Jammer Range", "unit": "m", "default": 300.0, "min": 25.0, "max": 1500.0, "step": 25.0},
            {"name": "jammer_erp_w", "label": "Jammer ERP", "unit": "W", "default": 50.0, "min": 1.0, "max": 500.0, "step": 10.0},
            {"name": "controller_erp_w", "label": "Controller ERP", "unit": "W", "default": 1.0, "min": 0.1, "max": 10.0, "step": 0.2},
            {"name": "controller_range_m", "label": "Controller Range", "unit": "m", "default": 1500.0, "min": 100.0, "max": 5000.0, "step": 100.0},
            {"name": "fhss_gain_db", "label": "FHSS Processing Gain", "unit": "dB", "default": 12.0, "min": 0.0, "max": 30.0, "step": 1.0},
        ],
    },
    "VV-09": {
        "formula_id": "VV-09",
        "primary_output_key": "u_expanded",
        "output_label": "GUM Expanded Uncertainty U_95",
        "output_unit": "m",
        "sweep_default_param": "u_type_a",
        "params": [
            {"name": "u_type_a", "label": "Type A (Aleatory) u_A", "unit": "m", "default": 3.22, "min": 0.0, "max": 20.0, "step": 0.25},
            {"name": "u_type_b", "label": "Type B (Epistemic) u_B", "unit": "m", "default": 2.17, "min": 0.0, "max": 20.0, "step": 0.25},
            {"name": "coverage_k", "label": "Coverage Factor k", "unit": "-", "default": 1.96, "min": 1.0, "max": 3.0, "step": 0.05},
            {"name": "dof_a", "label": "DoF Type A", "unit": "-", "default": 50, "min": 5, "max": 500, "step": 5},
            {"name": "dof_b", "label": "DoF Type B", "unit": "-", "default": 20, "min": 5, "max": 500, "step": 5},
        ],
    },
    "VV-10": {
        "formula_id": "VV-10",
        "primary_output_key": "rel_halfwidth_pct",
        "output_label": "MC Relative CI Half-Width",
        "output_unit": "%",
        "sweep_default_param": "n_samples",
        "params": [
            {"name": "mean", "label": "Sample Mean", "unit": "m", "default": 40.0, "min": 1.0, "max": 500.0, "step": 5.0},
            {"name": "std", "label": "Sample Std Dev", "unit": "m", "default": 3.2, "min": 0.1, "max": 50.0, "step": 0.5},
            {"name": "n_samples", "label": "Sample Count N", "unit": "trials", "default": 120, "min": 10, "max": 2000, "step": 20},
            {"name": "target_rel_ci_pct", "label": "Target Rel CI %", "unit": "%", "default": 5.0, "min": 0.5, "max": 20.0, "step": 0.5},
            {"name": "z_crit", "label": "Normal Quantile z", "unit": "-", "default": 1.96, "min": 1.28, "max": 2.58, "step": 0.05},
        ],
    },
    "VV-11": {
        "formula_id": "VV-11",
        "primary_output_key": "closeness_c_star",
        "output_label": "TOPSIS Relative Closeness C*",
        "output_unit": "-",
        "sweep_default_param": "d_neg",
        "params": [
            {"name": "d_pos", "label": "Distance to Positive Ideal D+", "unit": "-", "default": 0.18, "min": 0.01, "max": 1.0, "step": 0.02},
            {"name": "d_neg", "label": "Distance to Negative Ideal D-", "unit": "-", "default": 0.42, "min": 0.01, "max": 1.0, "step": 0.02},
        ],
    },
    "VV-12": {
        "formula_id": "VV-12",
        "primary_output_key": "sensitivity_c_i",
        "output_label": "GUM Sensitivity Coefficient c_i",
        "output_unit": "dY/dX",
        "sweep_default_param": "delta_x",
        "params": [
            {"name": "y_plus", "label": "Upper Perturbation Y(x+dx)", "unit": "m", "default": 41.8, "min": 0.0, "max": 200.0, "step": 0.5},
            {"name": "y_minus", "label": "Lower Perturbation Y(x-dx)", "unit": "m", "default": 36.2, "min": 0.0, "max": 200.0, "step": 0.5},
            {"name": "delta_x", "label": "Step Size dx", "unit": "x", "default": 2.0, "min": 0.1, "max": 20.0, "step": 0.25},
            {"name": "u_input", "label": "Input Std Uncertainty u(x)", "unit": "x", "default": 1.5, "min": 0.0, "max": 20.0, "step": 0.25},
        ],
    },
    "IB-09": {
        "formula_id": "IB-09",
        "primary_output_key": "wear_um_per_round",
        "output_label": "Lawton Bore Erosion per Round",
        "output_unit": "um/rd",
        "sweep_default_param": "t_max_k",
        "params": [
            {"name": "t_max_k", "label": "Peak Bore Surface Temp", "unit": "K", "default": 1150.0, "min": 650.0, "max": 1800.0, "step": 25.0},
            {"name": "t_eff_ms", "label": "Exposure Duration", "unit": "ms", "default": 2.5, "min": 0.5, "max": 12.0, "step": 0.5},
            {"name": "e_act_j_mol", "label": "Activation Energy Ea", "unit": "J/mol", "default": 78000.0, "min": 50000.0, "max": 120000.0, "step": 2000.0},
            {"name": "a_coeff_um_ms", "label": "Pre-Exp Rate A_e", "unit": "um/ms", "default": 1450.0, "min": 200.0, "max": 5000.0, "step": 50.0},
            {"name": "condemn_wear_mm", "label": "Condemnation Wear Limit", "unit": "mm", "default": 1.25, "min": 0.2, "max": 5.0, "step": 0.1},
        ],
    },
    "IB-10": {
        "formula_id": "IB-10",
        "primary_output_key": "tau_eff_s",
        "output_label": "Effective Cooling Time Constant",
        "output_unit": "s",
        "sweep_default_param": "temp_c",
        "params": [
            {"name": "temp_c", "label": "Barrel Temperature", "unit": "C", "default": 140.0, "min": 30.0, "max": 450.0, "step": 10.0},
            {"name": "ambient_c", "label": "Ambient Temp", "unit": "C", "default": 22.0, "min": -20.0, "max": 50.0, "step": 2.0},
            {"name": "barrel_mass_kg", "label": "Barrel Mass", "unit": "kg", "default": 1.15, "min": 0.4, "max": 12.0, "step": 0.1},
            {"name": "h_conv_w_m2k", "label": "Convective h", "unit": "W/m^2K", "default": 24.0, "min": 5.0, "max": 120.0, "step": 2.0},
            {"name": "emissivity", "label": "Surface Emissivity", "unit": "-", "default": 0.72, "min": 0.1, "max": 0.98, "step": 0.05},
        ],
    },
    "SE-12": {
        "formula_id": "SE-12",
        "primary_output_key": "w_eff_cm",
        "output_label": "Turbulent Laser Spot Radius",
        "output_unit": "cm",
        "sweep_default_param": "range_m",
        "params": [
            {"name": "range_m", "label": "Slant Range R", "unit": "m", "default": 800.0, "min": 50.0, "max": 3000.0, "step": 50.0},
            {"name": "cn2_m23", "label": "Turbulence Cn2", "unit": "m^-2/3", "default": 5e-14, "min": 1e-16, "max": 1e-12, "step": 1e-14},
            {"name": "wavelength_um", "label": "Wavelength", "unit": "um", "default": 1.064, "min": 0.5, "max": 10.6, "step": 0.1},
            {"name": "aperture_m", "label": "Aperture Diam D", "unit": "m", "default": 0.15, "min": 0.05, "max": 0.5, "step": 0.01},
            {"name": "beam_quality_m2", "label": "Beam Quality M^2", "unit": "-", "default": 1.8, "min": 1.0, "max": 6.0, "step": 0.1},
        ],
    },
    "SE-13": {
        "formula_id": "SE-13",
        "primary_output_key": "scintillation_index",
        "output_label": "Saturated Scintillation Index",
        "output_unit": "-",
        "sweep_default_param": "range_m",
        "params": [
            {"name": "range_m", "label": "Slant Range R", "unit": "m", "default": 800.0, "min": 50.0, "max": 5000.0, "step": 100.0},
            {"name": "cn2_m23", "label": "Turbulence Cn2", "unit": "m^-2/3", "default": 5e-14, "min": 1e-16, "max": 1e-12, "step": 1e-14},
            {"name": "wavelength_um", "label": "Wavelength", "unit": "um", "default": 1.064, "min": 0.5, "max": 10.6, "step": 0.1},
        ],
    },
    "SE-14": {
        "formula_id": "SE-14",
        "primary_output_key": "blooming_strehl",
        "output_label": "Thermal Blooming Strehl Ratio",
        "output_unit": "-",
        "sweep_default_param": "crosswind_mps",
        "params": [
            {"name": "power_kw", "label": "Laser Power", "unit": "kW", "default": 15.0, "min": 1.0, "max": 150.0, "step": 5.0},
            {"name": "range_m", "label": "Slant Range R", "unit": "m", "default": 800.0, "min": 50.0, "max": 3000.0, "step": 50.0},
            {"name": "alpha_abs_per_km", "label": "Absorption alpha", "unit": "km^-1", "default": 0.04, "min": 0.005, "max": 1.0, "step": 0.02},
            {"name": "crosswind_mps", "label": "Crosswind Speed", "unit": "m/s", "default": 3.0, "min": 0.3, "max": 15.0, "step": 0.5},
            {"name": "aperture_m", "label": "Aperture Diam D", "unit": "m", "default": 0.15, "min": 0.05, "max": 0.5, "step": 0.01},
        ],
    },
    "SE-15": {
        "formula_id": "SE-15",
        "primary_output_key": "e_field_kv_per_m",
        "output_label": "HPM RMS E-Field",
        "output_unit": "kV/m",
        "sweep_default_param": "range_m",
        "params": [
            {"name": "erp_gw", "label": "Effective Radiated Power", "unit": "GW", "default": 2.0, "min": 0.1, "max": 50.0, "step": 0.5},
            {"name": "range_m", "label": "Slant Range R", "unit": "m", "default": 250.0, "min": 20.0, "max": 2000.0, "step": 25.0},
            {"name": "atm_loss_db_km", "label": "Atmospheric Loss", "unit": "dB/km", "default": 0.05, "min": 0.0, "max": 2.0, "step": 0.05},
        ],
    },
    "SE-16": {
        "formula_id": "SE-16",
        "primary_output_key": "upset_prob",
        "output_label": "HPM Multi-Pulse Upset Prob",
        "output_unit": "-",
        "sweep_default_param": "e_field_kv_m",
        "params": [
            {"name": "e_field_kv_m", "label": "Incident E-Field", "unit": "kV/m", "default": 4.0, "min": 0.2, "max": 25.0, "step": 0.5},
            {"name": "e50_kv_m", "label": "Median Upset E50", "unit": "kV/m", "default": 3.5, "min": 0.5, "max": 20.0, "step": 0.5},
            {"name": "n_pulses", "label": "Pulse Burst Count", "unit": "pulses", "default": 20, "min": 1, "max": 200, "step": 5},
            {"name": "weibull_beta", "label": "Weibull Slope beta", "unit": "-", "default": 2.6, "min": 0.8, "max": 6.0, "step": 0.2},
            {"name": "pulse_accum_gamma", "label": "Pulse Accum gamma", "unit": "-", "default": 0.35, "min": 0.0, "max": 1.0, "step": 0.05},
        ],
    },
    "TB-17": {
        "formula_id": "TB-17",
        "primary_output_key": "decay_b",
        "output_label": "Friedlander Decay Constant b",
        "output_unit": "-",
        "sweep_default_param": "is_kpa_ms",
        "params": [
            {"name": "ps_kpa", "label": "Peak Overpressure Ps", "unit": "kPa", "default": 35.0, "min": 1.0, "max": 1000.0, "step": 5.0},
            {"name": "is_kpa_ms", "label": "Positive Impulse Is", "unit": "kPa*ms", "default": 80.0, "min": 1.0, "max": 2000.0, "step": 10.0},
            {"name": "td_ms", "label": "Positive Duration td", "unit": "ms", "default": 7.5, "min": 0.5, "max": 100.0, "step": 0.5},
            {"name": "t_eval_frac", "label": "Eval Fraction t/td", "unit": "-", "default": 0.25, "min": 0.0, "max": 1.0, "step": 0.05},
        ],
    },
    "TF-16": {
        "formula_id": "TF-16",
        "primary_output_key": "theta_dynamic_deg",
        "output_label": "Dynamic Frag Spray Angle",
        "output_unit": "deg",
        "sweep_default_param": "v_warhead_mps",
        "params": [
            {"name": "v0_frag_mps", "label": "Static Frag Velocity V0", "unit": "m/s", "default": 1650.0, "min": 400.0, "max": 2800.0, "step": 50.0},
            {"name": "v_warhead_mps", "label": "Warhead Velocity Vw", "unit": "m/s", "default": 820.0, "min": 0.0, "max": 1800.0, "step": 50.0},
            {"name": "static_angle_deg", "label": "Static Ejection Angle", "unit": "deg", "default": 90.0, "min": 15.0, "max": 165.0, "step": 5.0},
            {"name": "n_frags", "label": "Fragment Count", "unit": "count", "default": 420, "min": 50, "max": 5000, "step": 50},
            {"name": "range_m", "label": "Stand-Off Range", "unit": "m", "default": 15.0, "min": 2.0, "max": 100.0, "step": 2.0},
        ],
    },
    "TP-07": {
        "formula_id": "TP-07",
        "primary_output_key": "v_bl_mps",
        "output_label": "Ballistic Limit V_bl",
        "output_unit": "m/s",
        "sweep_default_param": "plate_thickness_mm",
        "params": [
            {"name": "plate_thickness_mm", "label": "Plate Thickness H", "unit": "mm", "default": 20.0, "min": 2.0, "max": 120.0, "step": 2.0},
            {"name": "penetrator_diam_mm", "label": "Penetrator Diam D", "unit": "mm", "default": 7.62, "min": 3.0, "max": 40.0, "step": 0.5},
            {"name": "penetrator_len_mm", "label": "Penetrator Len L", "unit": "mm", "default": 28.0, "min": 6.0, "max": 200.0, "step": 2.0},
            {"name": "target_strength_gpa", "label": "Cavity Resistance Rt", "unit": "GPa", "default": 4.8, "min": 0.5, "max": 8.0, "step": 0.2},
            {"name": "obliquity_deg", "label": "Obliquity Angle", "unit": "deg", "default": 0.0, "min": 0.0, "max": 65.0, "step": 5.0},
        ],
    },
    "TP-08": {
        "formula_id": "TP-08",
        "primary_output_key": "v50_mps",
        "output_label": "Ceramic-Composite V50",
        "output_unit": "m/s",
        "sweep_default_param": "ceramic_thk_mm",
        "params": [
            {"name": "proj_mass_g", "label": "Projectile Mass", "unit": "g", "default": 9.5, "min": 1.0, "max": 100.0, "step": 1.0},
            {"name": "proj_diam_mm", "label": "Projectile Diam", "unit": "mm", "default": 7.62, "min": 3.0, "max": 25.0, "step": 0.5},
            {"name": "ceramic_thk_mm", "label": "Ceramic Tile Thk", "unit": "mm", "default": 8.0, "min": 2.0, "max": 40.0, "step": 1.0},
            {"name": "backing_thk_mm", "label": "Backing Plate Thk", "unit": "mm", "default": 6.0, "min": 2.0, "max": 30.0, "step": 1.0},
            {"name": "backing_sigma_mpa", "label": "Backing UTS", "unit": "MPa", "default": 450.0, "min": 150.0, "max": 1500.0, "step": 25.0},
        ],
    },
    "CU-15": {
        "formula_id": "CU-15",
        "primary_output_key": "acoustic_detect_range_m",
        "output_label": "Passive Acoustic Detect Range",
        "output_unit": "m",
        "sweep_default_param": "mass_kg",
        "params": [
            {"name": "mass_kg", "label": "Drone Mass", "unit": "kg", "default": 2.1, "min": 0.25, "max": 35.0, "step": 0.5},
            {"name": "n_rotors", "label": "Rotor Count", "unit": "count", "default": 4, "min": 2, "max": 8, "step": 1},
            {"name": "rotor_radius_m", "label": "Rotor Radius", "unit": "m", "default": 0.089, "min": 0.03, "max": 0.5, "step": 0.01},
            {"name": "range_m", "label": "Observer Range", "unit": "m", "default": 150.0, "min": 10.0, "max": 800.0, "step": 10.0},
            {"name": "ambient_floor_db", "label": "Ambient Noise Floor", "unit": "dB", "default": 45.0, "min": 25.0, "max": 75.0, "step": 2.0},
        ],
    },
    "CU-16": {
        "formula_id": "CU-16",
        "primary_output_key": "expected_leakers",
        "output_label": "Expected Swarm Leakers",
        "output_unit": "drones",
        "sweep_default_param": "n_attackers",
        "params": [
            {"name": "n_attackers", "label": "Attacking Swarm Size", "unit": "drones", "default": 12, "min": 1, "max": 60, "step": 1},
            {"name": "defender_shots", "label": "Defender Shots Avail", "unit": "shots", "default": 18, "min": 1, "max": 100, "step": 1},
            {"name": "pk_per_shot", "label": "Single-Shot Pk", "unit": "-", "default": 0.72, "min": 0.1, "max": 0.99, "step": 0.03},
            {"name": "drone_cost_usd", "label": "Threat Unit Cost", "unit": "USD", "default": 650.0, "min": 100.0, "max": 50000.0, "step": 100.0},
            {"name": "shot_cost_usd", "label": "Shot Cost", "unit": "USD", "default": 4.0, "min": 0.05, "max": 5000.0, "step": 1.0},
        ],
    },
    "VV-13": {
        "formula_id": "VV-13",
        "primary_output_key": "k_student_t",
        "output_label": "Student-t Coverage Factor k_p",
        "output_unit": "-",
        "sweep_default_param": "nu_eff",
        "params": [
            {"name": "u_combined", "label": "Combined Std Unc u_c", "unit": "m", "default": 2.5, "min": 0.1, "max": 50.0, "step": 0.5},
            {"name": "nu_eff", "label": "Effective DoF nu_eff", "unit": "-", "default": 14.0, "min": 2.0, "max": 120.0, "step": 2.0},
            {"name": "confidence", "label": "Confidence Level p", "unit": "-", "default": 0.95, "min": 0.68, "max": 0.99, "step": 0.01},
        ],
    },
    # v3.1.0 — 11 new governed equations
    "SE-17": {
        "formula_id": "SE-17",
        "primary_output_key": "p_detect",
        "output_label": "EO/IR TTP Detection Prob",
        "output_unit": "-",
        "sweep_default_param": "range_m",
        "params": [
            {"name": "target_area_m2", "label": "Target Area", "unit": "m^2", "default": 0.16, "min": 0.02, "max": 4.0, "step": 0.02},
            {"name": "range_m", "label": "Slant Range", "unit": "m", "default": 280.0, "min": 20.0, "max": 2500.0, "step": 20.0},
            {"name": "ifov_mrad", "label": "Sensor IFOV", "unit": "mrad", "default": 0.28, "min": 0.05, "max": 2.0, "step": 0.02},
            {"name": "delta_t_k", "label": "Thermal Contrast dT", "unit": "K", "default": 6.0, "min": 0.5, "max": 40.0, "step": 0.5},
            {"name": "netd_mk", "label": "Camera NETD", "unit": "mK", "default": 50.0, "min": 10.0, "max": 200.0, "step": 5.0},
            {"name": "extinction_km_inv", "label": "Extinction beta", "unit": "1/km", "default": 0.25, "min": 0.05, "max": 5.0, "step": 0.05},
        ],
    },
    "SE-18": {
        "formula_id": "SE-18",
        "primary_output_key": "snr_db",
        "output_label": "EO/IR Thermal SNR",
        "output_unit": "dB",
        "sweep_default_param": "range_m",
        "params": [
            {"name": "delta_t_k", "label": "Thermal Contrast dT", "unit": "K", "default": 6.0, "min": 0.5, "max": 40.0, "step": 0.5},
            {"name": "target_area_m2", "label": "Target Area", "unit": "m^2", "default": 0.16, "min": 0.02, "max": 4.0, "step": 0.02},
            {"name": "range_m", "label": "Slant Range", "unit": "m", "default": 280.0, "min": 20.0, "max": 2500.0, "step": 20.0},
            {"name": "ifov_mrad", "label": "Sensor IFOV", "unit": "mrad", "default": 0.28, "min": 0.05, "max": 2.0, "step": 0.02},
            {"name": "netd_mk", "label": "Camera NETD", "unit": "mK", "default": 50.0, "min": 10.0, "max": 200.0, "step": 5.0},
            {"name": "extinction_km_inv", "label": "Extinction beta", "unit": "1/km", "default": 0.25, "min": 0.05, "max": 5.0, "step": 0.05},
            {"name": "n_frames_integrated", "label": "Integrated Frames", "unit": "-", "default": 4, "min": 1, "max": 32, "step": 1},
        ],
    },
    "SE-19": {
        "formula_id": "SE-19",
        "primary_output_key": "pd",
        "output_label": "Marcum Non-Fluctuating Pd",
        "output_unit": "-",
        "sweep_default_param": "snr_db",
        "params": [
            {"name": "snr_db", "label": "Single-Pulse SNR", "unit": "dB", "default": 15.0, "min": 0.0, "max": 28.0, "step": 0.5},
            {"name": "p_fa", "label": "False Alarm Prob P_fa", "unit": "-", "default": 1.0e-6, "min": 1.0e-9, "max": 1.0e-2, "step": 1.0e-6},
            {"name": "n_pulses", "label": "Integrated Pulses", "unit": "-", "default": 1, "min": 1, "max": 32, "step": 1},
        ],
    },
    "SE-20": {
        "formula_id": "SE-20",
        "primary_output_key": "pd",
        "output_label": "Swerling Fluctuating Pd",
        "output_unit": "-",
        "sweep_default_param": "snr_db",
        "params": [
            {"name": "snr_db", "label": "Mean SNR", "unit": "dB", "default": 15.0, "min": 0.0, "max": 30.0, "step": 0.5},
            {"name": "p_fa", "label": "False Alarm Prob P_fa", "unit": "-", "default": 1.0e-6, "min": 1.0e-9, "max": 1.0e-2, "step": 1.0e-6},
            {"name": "swerling_case", "label": "Swerling Case (1 or 3)", "unit": "-", "default": 1, "min": 1, "max": 3, "step": 2},
            {"name": "n_pulses", "label": "Integrated Pulses", "unit": "-", "default": 1, "min": 1, "max": 32, "step": 1},
        ],
    },
    "SE-21": {
        "formula_id": "SE-21",
        "primary_output_key": "f4_db",
        "output_label": "Two-Ray Multipath Factor F^4",
        "output_unit": "dB",
        "sweep_default_param": "target_height_m",
        "params": [
            {"name": "radar_height_m", "label": "Radar Height", "unit": "m", "default": 4.0, "min": 0.5, "max": 30.0, "step": 0.5},
            {"name": "target_height_m", "label": "Target Height", "unit": "m", "default": 8.0, "min": 0.5, "max": 60.0, "step": 0.5},
            {"name": "range_m", "label": "Slant Range", "unit": "m", "default": 250.0, "min": 25.0, "max": 2000.0, "step": 25.0},
            {"name": "freq_ghz", "label": "Carrier Frequency", "unit": "GHz", "default": 15.0, "min": 1.0, "max": 40.0, "step": 1.0},
            {"name": "reflection_coeff", "label": "Surface Reflection Gamma", "unit": "-", "default": -0.92, "min": -1.0, "max": 0.0, "step": 0.02},
        ],
    },
    "TB-18": {
        "formula_id": "TB-18",
        "primary_output_key": "ps_shielded_kpa",
        "output_label": "Shielded Overpressure",
        "output_unit": "kPa",
        "sweep_default_param": "wall_height_m",
        "params": [
            {"name": "charge_mass_tnt_kg", "label": "TNT Mass", "unit": "kg", "default": 10.0, "min": 0.2, "max": 500.0, "step": 1.0},
            {"name": "charge_to_wall_m", "label": "Charge-to-Wall R1", "unit": "m", "default": 4.0, "min": 1.0, "max": 30.0, "step": 0.5},
            {"name": "wall_height_m", "label": "Wall Height Hw", "unit": "m", "default": 3.5, "min": 0.0, "max": 12.0, "step": 0.25},
            {"name": "wall_to_target_m", "label": "Wall-to-Target R2", "unit": "m", "default": 8.0, "min": 1.0, "max": 60.0, "step": 1.0},
            {"name": "target_height_m", "label": "Target Height Ht", "unit": "m", "default": 1.5, "min": 0.2, "max": 8.0, "step": 0.25},
        ],
    },
    "TB-19": {
        "formula_id": "TB-19",
        "primary_output_key": "p_qs_kpa",
        "output_label": "Quasi-Static Gas Pressure",
        "output_unit": "kPa",
        "sweep_default_param": "vent_area_m2",
        "params": [
            {"name": "charge_mass_tnt_kg", "label": "TNT Mass", "unit": "kg", "default": 2.0, "min": 0.05, "max": 50.0, "step": 0.2},
            {"name": "chamber_volume_m3", "label": "Chamber Volume", "unit": "m^3", "default": 80.0, "min": 5.0, "max": 2000.0, "step": 5.0},
            {"name": "vent_area_m2", "label": "Vent Area", "unit": "m^2", "default": 0.0, "min": 0.0, "max": 40.0, "step": 0.5},
            {"name": "afterburn_factor", "label": "Afterburn Factor", "unit": "-", "default": 1.0, "min": 0.8, "max": 2.5, "step": 0.1},
        ],
    },
    "TB-20": {
        "formula_id": "TB-20",
        "primary_output_key": "ppv_mm_s",
        "output_label": "Ground-Shock PPV",
        "output_unit": "mm/s",
        "sweep_default_param": "range_m",
        "params": [
            {"name": "charge_mass_tnt_kg", "label": "TNT Mass", "unit": "kg", "default": 25.0, "min": 0.5, "max": 1000.0, "step": 2.0},
            {"name": "range_m", "label": "Stand-Off Range", "unit": "m", "default": 15.0, "min": 2.0, "max": 120.0, "step": 1.0},
            {"name": "coupling_factor", "label": "Ground Coupling f_c", "unit": "-", "default": 0.14, "min": 0.02, "max": 1.0, "step": 0.02},
            {"name": "attenuation_n", "label": "Attenuation Exponent n", "unit": "-", "default": 2.5, "min": 1.5, "max": 3.5, "step": 0.1},
        ],
    },
    "IB-11": {
        "formula_id": "IB-11",
        "primary_output_key": "p_max_mpa",
        "output_label": "Le Duc Peak Pressure",
        "output_unit": "MPa",
        "sweep_default_param": "b_m",
        "params": [
            {"name": "a_mps", "label": "Asymptotic Vel (a)", "unit": "m/s", "default": 1100.0, "min": 400.0, "max": 2200.0, "step": 25.0},
            {"name": "b_m", "label": "Travel Constant (b)", "unit": "m", "default": 1.65, "min": 0.3, "max": 5.0, "step": 0.05},
            {"name": "travel_m", "label": "Barrel Travel (L)", "unit": "m", "default": 5.0, "min": 0.4, "max": 12.0, "step": 0.2},
            {"name": "proj_mass_kg", "label": "Projectile Mass", "unit": "kg", "default": 43.2, "min": 0.01, "max": 100.0, "step": 1.0},
            {"name": "charge_mass_kg", "label": "Charge Mass", "unit": "kg", "default": 10.0, "min": 0.002, "max": 25.0, "step": 0.5},
            {"name": "calibre_m", "label": "Bore Calibre", "unit": "m", "default": 0.155, "min": 0.005, "max": 0.25, "step": 0.005},
        ],
    },
    "EB-18": {
        "formula_id": "EB-18",
        "primary_output_key": "dynamic_stability_sd",
        "output_label": "Dynamic Stability Factor Sd",
        "output_unit": "-",
        "sweep_default_param": "cm_p_alpha",
        "params": [
            {"name": "cl_alpha", "label": "Lift Slope C_La", "unit": "1/rad", "default": 2.2, "min": 0.5, "max": 6.0, "step": 0.1},
            {"name": "cd", "label": "Drag Coeff C_D", "unit": "-", "default": 0.28, "min": 0.05, "max": 1.0, "step": 0.02},
            {"name": "cm_p_alpha", "label": "Magnus Moment C_mpa", "unit": "1/rad", "default": -0.25, "min": -1.5, "max": 0.8, "step": 0.05},
            {"name": "cm_q_plus_cm_adot", "label": "Pitch Damping Sum", "unit": "1/rad", "default": -12.0, "min": -30.0, "max": -1.0, "step": 0.5},
            {"name": "sg", "label": "Gyroscopic Sg", "unit": "-", "default": 1.80, "min": 1.0, "max": 5.0, "step": 0.1},
        ],
    },
    "EA-12": {
        "formula_id": "EA-12",
        "primary_output_key": "q_dot_mw_m2",
        "output_label": "Stagnation Heat Flux",
        "output_unit": "MW/m^2",
        "sweep_default_param": "velocity_mps",
        "params": [
            {"name": "velocity_mps", "label": "Flight Velocity", "unit": "m/s", "default": 2100.0, "min": 400.0, "max": 6000.0, "step": 100.0},
            {"name": "rho_kg_m3", "label": "Air Density", "unit": "kg/m^3", "default": 1.225, "min": 0.01, "max": 1.5, "step": 0.05},
            {"name": "nose_radius_m", "label": "Nose Tip Radius", "unit": "m", "default": 0.012, "min": 0.001, "max": 0.2, "step": 0.002},
            {"name": "temp_k", "label": "Ambient Temp", "unit": "K", "default": 288.15, "min": 200.0, "max": 330.0, "step": 5.0},
        ],
    },
    # v3.1.0 — Track 1 sandbox coverage closure (Fuze 7/7, Fire Control 8/8, Target Vuln 8/8, DA 8/9, MC +3)
    "FZ-01": {
        "formula_id": "FZ-01",
        "primary_output_key": "r_system",
        "output_label": "Series System Reliability",
        "output_unit": "-",
        "sweep_default_param": "r_fuze",
        "params": [
            {"name": "r_arm", "label": "Arming Reliability", "unit": "-", "default": 0.992, "min": 0.70, "max": 0.9999, "step": 0.005},
            {"name": "r_fuze", "label": "Fuze Function Rel.", "unit": "-", "default": 0.975, "min": 0.70, "max": 0.9999, "step": 0.005},
            {"name": "r_det", "label": "Detonator Train Rel.", "unit": "-", "default": 0.995, "min": 0.70, "max": 0.9999, "step": 0.005},
        ],
    },
    "FZ-02": {
        "formula_id": "FZ-02",
        "primary_output_key": "expected_uxo",
        "output_label": "Expected UXO Duds",
        "output_unit": "rounds",
        "sweep_default_param": "p_dud",
        "params": [
            {"name": "n_rounds", "label": "Rounds Fired", "unit": "rounds", "default": 1000, "min": 10, "max": 10000, "step": 50},
            {"name": "p_dud", "label": "Dud Probability", "unit": "-", "default": 0.02, "min": 0.0005, "max": 0.25, "step": 0.005},
        ],
    },
    "FZ-03": {
        "formula_id": "FZ-03",
        "primary_output_key": "post_mean",
        "output_label": "Bayesian Posterior Mean Dud Rate",
        "output_unit": "-",
        "sweep_default_param": "n_tests",
        "params": [
            {"name": "failures", "label": "Observed Failures (k)", "unit": "-", "default": 2.0, "min": 0.0, "max": 50.0, "step": 1.0},
            {"name": "n_tests", "label": "Test Trials (n)", "unit": "-", "default": 100.0, "min": 10.0, "max": 2000.0, "step": 10.0},
            {"name": "a0", "label": "Beta Prior a0", "unit": "-", "default": 1.0, "min": 0.5, "max": 10.0, "step": 0.5},
            {"name": "b0", "label": "Beta Prior b0", "unit": "-", "default": 1.0, "min": 0.5, "max": 50.0, "step": 0.5},
        ],
    },
    "FZ-04": {
        "formula_id": "FZ-04",
        "primary_output_key": "_scalar",
        "output_label": "Zero-Failure UCB Dud Rate",
        "output_unit": "-",
        "sweep_default_param": "n_tests",
        "params": [
            {"name": "n_tests", "label": "Zero-Failure Trials (n)", "unit": "-", "default": 60, "min": 5, "max": 1000, "step": 5},
            {"name": "confidence", "label": "Confidence Level", "unit": "-", "default": 0.95, "min": 0.50, "max": 0.999, "step": 0.01},
        ],
    },
    "FZ-05": {
        "formula_id": "FZ-05",
        "primary_output_key": "mean_hob_m",
        "output_label": "Mean Burst HOB",
        "output_unit": "m",
        "sweep_default_param": "hob_nom_m",
        "params": [
            {"name": "hob_nom_m", "label": "Nominal HOB", "unit": "m", "default": 12.0, "min": 0.5, "max": 50.0, "step": 0.5},
            {"name": "sigma_hob_m", "label": "HOB Dispersion sigma", "unit": "m", "default": 1.5, "min": 0.1, "max": 10.0, "step": 0.2},
            {"name": "n_samples", "label": "MC Samples", "unit": "-", "default": 500, "min": 50, "max": 2000, "step": 50},
        ],
    },
    "FZ-06": {
        "formula_id": "FZ-06",
        "primary_output_key": "p_function",
        "output_label": "Impact Fuze Function Prob",
        "output_unit": "-",
        "sweep_default_param": "angle_of_fall_deg",
        "params": [
            {"name": "angle_of_fall_deg", "label": "Angle of Fall", "unit": "deg", "default": 25.0, "min": 1.0, "max": 89.0, "step": 1.0},
            {"name": "v_impact_mps", "label": "Impact Velocity", "unit": "m/s", "default": 320.0, "min": 20.0, "max": 1000.0, "step": 15.0},
            {"name": "graze_threshold_deg", "label": "Graze Threshold", "unit": "deg", "default": 8.0, "min": 1.0, "max": 30.0, "step": 0.5},
            {"name": "min_arm_vel_mps", "label": "Min Arming Vel.", "unit": "m/s", "default": 60.0, "min": 10.0, "max": 250.0, "step": 5.0},
        ],
    },
    "FZ-07": {
        "formula_id": "FZ-07",
        "primary_output_key": "_scalar",
        "output_label": "Residual Dud Prob (w/ SD)",
        "output_unit": "-",
        "sweep_default_param": "common_cause_beta",
        "params": [
            {"name": "p_dud_primary", "label": "Primary Dud Prob", "unit": "-", "default": 0.05, "min": 0.001, "max": 0.30, "step": 0.005},
            {"name": "p_fail_sd", "label": "SD Fail Prob", "unit": "-", "default": 0.02, "min": 0.001, "max": 0.30, "step": 0.005},
            {"name": "common_cause_beta", "label": "Common-Cause Beta", "unit": "-", "default": 0.05, "min": 0.0, "max": 0.5, "step": 0.01},
        ],
    },
    "FC-01": {
        "formula_id": "FC-01",
        "primary_output_key": "a_apn_mps2",
        "output_label": "APN Guidance Accel",
        "output_unit": "m/s^2",
        "sweep_default_param": "los_rate_rad_s",
        "params": [
            {"name": "range_m", "label": "Range to Target", "unit": "m", "default": 1200.0, "min": 50.0, "max": 5000.0, "step": 50.0},
            {"name": "closing_velocity_mps", "label": "Closing Velocity", "unit": "m/s", "default": 450.0, "min": 50.0, "max": 1800.0, "step": 25.0},
            {"name": "los_rate_rad_s", "label": "LOS Rate", "unit": "rad/s", "default": 0.04, "min": -0.2, "max": 0.2, "step": 0.01},
            {"name": "n_prime", "label": "Nav Gain N'", "unit": "-", "default": 3.5, "min": 2.0, "max": 6.0, "step": 0.25},
            {"name": "a_target_perp_mps2", "label": "Target Normal Accel", "unit": "m/s^2", "default": 15.0, "min": 0.0, "max": 90.0, "step": 5.0},
        ],
    },
    "FC-02": {
        "formula_id": "FC-02",
        "primary_output_key": "phi_k",
        "output_label": "Singer Accel Correlation",
        "output_unit": "-",
        "sweep_default_param": "dt_s",
        "params": [
            {"name": "dt_s", "label": "Update Step dt", "unit": "s", "default": 0.05, "min": 0.01, "max": 2.0, "step": 0.05},
            {"name": "tau_maneuver_s", "label": "Maneuver Time Const tau", "unit": "s", "default": 2.0, "min": 0.2, "max": 10.0, "step": 0.2},
            {"name": "sigma_accel_mps2", "label": "Accel Std Dev", "unit": "m/s^2", "default": 12.0, "min": 1.0, "max": 50.0, "step": 1.0},
        ],
    },
    "FC-03": {
        "formula_id": "FC-03",
        "primary_output_key": "_scalar",
        "output_label": "Wilkening SLS Cumulative Pk",
        "output_unit": "-",
        "sweep_default_param": "p1",
        "params": [
            {"name": "p1", "label": "Salvo 1 SSPK", "unit": "-", "default": 0.45, "min": 0.05, "max": 0.99, "step": 0.05},
            {"name": "n1_shots", "label": "Salvo 1 Shots", "unit": "-", "default": 2, "min": 1, "max": 8, "step": 1},
            {"name": "p2", "label": "Salvo 2 SSPK", "unit": "-", "default": 0.45, "min": 0.05, "max": 0.99, "step": 0.05},
            {"name": "n2_shots", "label": "Salvo 2 Shots", "unit": "-", "default": 2, "min": 1, "max": 8, "step": 1},
        ],
    },
    "FC-04": {
        "formula_id": "FC-04",
        "primary_output_key": "pk_shared_lower",
        "output_label": "Washburn Salvo Lower Pk",
        "output_unit": "-",
        "sweep_default_param": "n_shots",
        "params": [
            {"name": "lambda0", "label": "Target Density lambda0", "unit": "-", "default": 1.6, "min": 0.2, "max": 5.0, "step": 0.2},
            {"name": "sigma_p_m", "label": "Pattern Sigma", "unit": "m", "default": 0.45, "min": 0.1, "max": 2.0, "step": 0.05},
            {"name": "sigma_aim_m", "label": "Aim Error Sigma", "unit": "m", "default": 0.30, "min": 0.05, "max": 2.0, "step": 0.05},
            {"name": "n_shots", "label": "Shots Fired", "unit": "-", "default": 4, "min": 1, "max": 12, "step": 1},
        ],
    },
    "FC-05": {
        "formula_id": "FC-05",
        "primary_output_key": "_scalar",
        "output_label": "Gittins Priority Index",
        "output_unit": "-",
        "sweep_default_param": "p_kill_shot",
        "params": [
            {"name": "target_value", "label": "Target Value", "unit": "-", "default": 100.0, "min": 10.0, "max": 500.0, "step": 10.0},
            {"name": "p_kill_shot", "label": "Single-Shot Pk", "unit": "-", "default": 0.45, "min": 0.05, "max": 0.99, "step": 0.05},
            {"name": "discount_factor", "label": "Discount Factor", "unit": "-", "default": 0.90, "min": 0.50, "max": 0.99, "step": 0.02},
            {"name": "p_alive", "label": "Target Alive Prob", "unit": "-", "default": 1.0, "min": 0.1, "max": 1.0, "step": 0.05},
            {"name": "shot_cost", "label": "Shot Cost", "unit": "-", "default": 0.0, "min": 0.0, "max": 25.0, "step": 1.0},
        ],
    },
    "FC-06": {
        "formula_id": "FC-06",
        "primary_output_key": "usable_window_time_s",
        "output_label": "Usable Engagement Window",
        "output_unit": "s",
        "sweep_default_param": "drone_speed_mps",
        "params": [
            {"name": "drone_speed_mps", "label": "Drone Speed", "unit": "m/s", "default": 25.0, "min": 5.0, "max": 60.0, "step": 2.0},
            {"name": "drone_altitude_m", "label": "Drone Altitude", "unit": "m", "default": 15.0, "min": 2.0, "max": 80.0, "step": 2.0},
            {"name": "warhead_blast_radius_m", "label": "Warhead Blast Radius", "unit": "m", "default": 8.0, "min": 1.0, "max": 30.0, "step": 1.0},
            {"name": "n_barrels", "label": "Turret Barrels", "unit": "-", "default": 4, "min": 1, "max": 12, "step": 1},
        ],
    },
    "TV-02": {
        "formula_id": "TV-02",
        "primary_output_key": "_scalar",
        "output_label": "Cookie-Cutter Damage",
        "output_unit": "-",
        "sweep_default_param": "r_m",
        "params": [
            {"name": "r_m", "label": "Miss Distance r", "unit": "m", "default": 8.0, "min": 0.0, "max": 30.0, "step": 0.5},
            {"name": "lethal_radius_m", "label": "Lethal Radius R_L", "unit": "m", "default": 10.0, "min": 1.0, "max": 30.0, "step": 0.5},
        ],
    },
    "TV-05": {
        "formula_id": "TV-05",
        "primary_output_key": "_scalar",
        "output_label": "Multi-Round Cumulative Pk",
        "output_unit": "-",
        "sweep_default_param": "n_rounds",
        "params": [
            {"name": "sspk", "label": "Single-Shot Pk", "unit": "-", "default": 0.35, "min": 0.01, "max": 0.99, "step": 0.02},
            {"name": "n_rounds", "label": "Independent Rounds", "unit": "-", "default": 4, "min": 1, "max": 20, "step": 1},
        ],
    },
    "TV-06": {
        "formula_id": "TV-06",
        "primary_output_key": "_scalar",
        "output_label": "Area Target Fractional Damage",
        "output_unit": "-",
        "sweep_default_param": "Rx_m",
        "params": [
            {"name": "target_half_width_m", "label": "Target Half-Width", "unit": "m", "default": 25.0, "min": 5.0, "max": 100.0, "step": 5.0},
            {"name": "Rx_m", "label": "Lethal Radius Rx", "unit": "m", "default": 12.0, "min": 1.0, "max": 40.0, "step": 1.0},
        ],
    },
    "TV-07": {
        "formula_id": "TV-07",
        "primary_output_key": "lethal_area_m2",
        "output_label": "Mean Area of Effectiveness",
        "output_unit": "m^2",
        "sweep_default_param": "peak_pk",
        "params": [
            {"name": "lethal_radius_m", "label": "Gaussian Radius sigma_L", "unit": "m", "default": 10.0, "min": 1.0, "max": 40.0, "step": 1.0},
            {"name": "peak_pk", "label": "Center Pk(0)", "unit": "-", "default": 0.92, "min": 0.1, "max": 1.0, "step": 0.02},
        ],
    },
    "TV-08": {
        "formula_id": "TV-08",
        "primary_output_key": "_scalar",
        "output_label": "Union Kill Probability",
        "output_unit": "-",
        "sweep_default_param": "p_frag",
        "params": [
            {"name": "p_blast", "label": "Blast Kill Prob", "unit": "-", "default": 0.40, "min": 0.0, "max": 1.0, "step": 0.05},
            {"name": "p_frag", "label": "Fragment Kill Prob", "unit": "-", "default": 0.65, "min": 0.0, "max": 1.0, "step": 0.05},
            {"name": "p_thermal", "label": "Thermal Kill Prob", "unit": "-", "default": 0.15, "min": 0.0, "max": 1.0, "step": 0.05},
        ],
    },
    "DA-02": {
        "formula_id": "DA-02",
        "primary_output_key": "_scalar",
        "output_label": "Std Dev sigma from PE",
        "output_unit": "m",
        "sweep_default_param": "pe",
        "params": [
            {"name": "pe", "label": "Probable Error (PE)", "unit": "m", "default": 15.0, "min": 0.5, "max": 200.0, "step": 2.0},
        ],
    },
    "DA-06": {
        "formula_id": "DA-06",
        "primary_output_key": "_scalar",
        "output_label": "Rect. Target Hit Prob",
        "output_unit": "-",
        "sweep_default_param": "sx",
        "params": [
            {"name": "half_x", "label": "Target Half-Length", "unit": "m", "default": 3.0, "min": 0.2, "max": 30.0, "step": 0.5},
            {"name": "half_y", "label": "Target Half-Width", "unit": "m", "default": 1.5, "min": 0.2, "max": 30.0, "step": 0.5},
            {"name": "sx", "label": "Dispersion sigma_x", "unit": "m", "default": 2.5, "min": 0.2, "max": 30.0, "step": 0.25},
            {"name": "sy", "label": "Dispersion sigma_y", "unit": "m", "default": 2.0, "min": 0.2, "max": 30.0, "step": 0.25},
            {"name": "mx", "label": "MPI Bias X", "unit": "m", "default": 0.5, "min": -15.0, "max": 15.0, "step": 0.5},
        ],
    },
    "DA-08": {
        "formula_id": "DA-08",
        "primary_output_key": "_scalar",
        "output_label": "RSS Combined Error",
        "output_unit": "m",
        "sweep_default_param": "sigma_v0",
        "params": [
            {"name": "sigma_v0", "label": "Vel. Error Contrib.", "unit": "m", "default": 12.0, "min": 0.0, "max": 80.0, "step": 2.0},
            {"name": "sigma_wind", "label": "Wind Error Contrib.", "unit": "m", "default": 9.0, "min": 0.0, "max": 80.0, "step": 2.0},
            {"name": "sigma_aim", "label": "Aim Error Contrib.", "unit": "m", "default": 6.0, "min": 0.0, "max": 80.0, "step": 2.0},
        ],
    },
    "DA-09": {
        "formula_id": "DA-09",
        "primary_output_key": "sample_corr",
        "output_label": "Realized Sample Correlation",
        "output_unit": "-",
        "sweep_default_param": "rho",
        "params": [
            {"name": "sx", "label": "Range sigma_x", "unit": "m", "default": 20.0, "min": 1.0, "max": 100.0, "step": 2.0},
            {"name": "sy", "label": "Deflection sigma_y", "unit": "m", "default": 10.0, "min": 1.0, "max": 100.0, "step": 2.0},
            {"name": "rho", "label": "Target Correlation rho", "unit": "-", "default": 0.65, "min": -0.95, "max": 0.95, "step": 0.05},
        ],
    },
    "MC-01": {
        "formula_id": "MC-01",
        "primary_output_key": "ci_half_width",
        "output_label": "MC 95% CI Half-Width",
        "output_unit": "m",
        "sweep_default_param": "n_samples",
        "params": [
            {"name": "sigma", "label": "Sample Std Dev", "unit": "m", "default": 20.0, "min": 1.0, "max": 200.0, "step": 2.0},
            {"name": "n_samples", "label": "Sample Count N", "unit": "-", "default": 200, "min": 20, "max": 5000, "step": 50},
            {"name": "confidence", "label": "Confidence Level", "unit": "-", "default": 0.95, "min": 0.80, "max": 0.99, "step": 0.01},
        ],
    },
    "MC-04": {
        "formula_id": "MC-04",
        "primary_output_key": "z1",
        "output_label": "Box-Muller Normal z1",
        "output_unit": "-",
        "sweep_default_param": "u1",
        "params": [
            {"name": "u1", "label": "Uniform u1", "unit": "-", "default": 0.35, "min": 0.01, "max": 0.99, "step": 0.02},
            {"name": "u2", "label": "Uniform u2", "unit": "-", "default": 0.25, "min": 0.01, "max": 0.99, "step": 0.02},
        ],
    },
    "MC-09": {
        "formula_id": "MC-09",
        "primary_output_key": "hazard_distance_m",
        "output_label": "Quantile Hazard Distance",
        "output_unit": "m",
        "sweep_default_param": "q",
        "params": [
            {"name": "mean_range_m", "label": "Mean Max Range", "unit": "m", "default": 450.0, "min": 50.0, "max": 3000.0, "step": 50.0},
            {"name": "sigma_range_m", "label": "Range Std Dev", "unit": "m", "default": 45.0, "min": 5.0, "max": 300.0, "step": 5.0},
            {"name": "q", "label": "Safety Quantile q", "unit": "-", "default": 0.99, "min": 0.50, "max": 0.999, "step": 0.01},
        ],
    },
}


def get_equation_catalog(
    domain: str | None = None,
    query: str = "",
    flagged_only: bool = False,
) -> list[dict[str, Any]]:
    """Return enriched equation metadata records across all 140 governed formulas."""
    kb = get_kb()
    dom_filter = None if not domain or domain == "All" else domain.strip().lower()
    q = query.strip().lower()

    out: list[dict[str, Any]] = []
    for row in kb.formulas:
        fid = str(row["formula_id"])
        mod = str(row["module"])
        if dom_filter and mod.lower() != dom_filter:
            continue
        if flagged_only and not row.get("is_flagged"):
            continue
        if q:
            hay = " ".join(
                [
                    fid,
                    mod,
                    str(row.get("name", "")),
                    str(row.get("equation_math", "")),
                    str(row.get("equation_latex", "")),
                    str(row.get("variables_units", "")),
                    str(row.get("source_id", "")),
                ]
            ).lower()
            if q not in hay:
                continue

        spec = EQUATION_SANDBOX_SPECS.get(fid)
        fn = FORMULA_REGISTRY.get(fid)
        out.append(
            {
                **row,
                "is_sandbox_supported": spec is not None,
                "sandbox_spec": spec,
                "registered_function": getattr(fn, "__name__", None),
            }
        )
    return out


def _extract_primary_scalar(raw_result: Any, primary_key: str) -> float:
    if primary_key == "_scalar":
        return float(raw_result)
    if isinstance(raw_result, dict):
        return float(raw_result[primary_key])
    raise KeyError(f"Cannot extract '{primary_key}' from result of type {type(raw_result).__name__}")


def _invoke_sandbox_formula(fid: str, merged: dict[str, Any]) -> Any:
    fn = FORMULA_REGISTRY[fid]
    if fid == "EB-10":
        v_mps = np.array([merged["v_east"], merged["v_north"], merged["v_up"]], dtype=np.float64)
        a_vec = fn(v_mps, lat_rad=math.radians(float(merged["lat_deg"])), az_rad=math.pi / 2.0)
        return {
            "a_east": float(a_vec[0]),
            "a_north": float(a_vec[1]),
            "a_up": float(a_vec[2]),
            "magnitude_mps2": float(np.linalg.norm(a_vec)),
        }
    if fid == "IB-06":
        e_m, eff = fn(**merged)
        return {"muzzle_energy_J": float(e_m), "efficiency": float(eff)}
    if fid == "EB-11":
        return fn(v0_mps=merged["v0_mps"], theta_rad=math.radians(float(merged["theta_deg"])))
    if fid == "TP-05":
        return fn(t_plate_m=merged["t_plate_m"], obliquity_rad=math.radians(float(merged["obliquity_deg"])))
    if fid == "FZ-01":
        r_sys, p_dud = fn([merged["r_arm"], merged["r_fuze"], merged["r_det"]])
        return {"r_system": float(r_sys), "p_dud": float(p_dud)}
    if fid == "FZ-02":
        return fn(int(merged["n_rounds"]), float(merged["p_dud"]), rng=np.random.default_rng(42))
    if fid == "FZ-03":
        a_post = float(merged["a0"]) + float(merged["failures"])
        b_post = float(merged["b0"]) + max(0.0, float(merged["n_tests"]) - float(merged["failures"]))
        draw = float(fn(merged["failures"], merged["n_tests"], merged["a0"], merged["b0"], rng=np.random.default_rng(42)))
        return {"post_mean": float(a_post / (a_post + b_post)), "sample_draw": draw}
    if fid == "FZ-05":
        res = fn("proximity", hob_nom_m=merged["hob_nom_m"], sigma_hob_m=merged["sigma_hob_m"], n_samples=int(merged["n_samples"]), rng=np.random.default_rng(42))
        arr = np.asarray(res["hob_m"], dtype=np.float64)
        return {"mean_hob_m": float(np.mean(arr)), "p95_hob_m": float(np.percentile(arr, 95))}
    if fid == "FZ-06":
        return fn(
            angle_of_fall_rad=math.radians(float(merged["angle_of_fall_deg"])),
            v_impact_mps=merged["v_impact_mps"],
            graze_threshold_deg=merged["graze_threshold_deg"],
            min_arm_vel_mps=merged["min_arm_vel_mps"],
        )
    if fid == "FC-06":
        return dict(fn(**merged)["summary"])
    if fid == "TV-06":
        impacts = np.array([[0.0, 0.0], [merged["target_half_width_m"] * 0.4, 0.0]], dtype=np.float64)
        return float(fn(impacts, merged["target_half_width_m"], merged["target_half_width_m"], merged["Rx_m"]))
    if fid == "TV-07":
        dx = 0.5
        coords = np.linspace(-3.0 * merged["lethal_radius_m"], 3.0 * merged["lethal_radius_m"], 41)
        xx, yy = np.meshgrid(coords, coords)
        sig2 = max(1e-4, float(merged["lethal_radius_m"]) ** 2)
        pk_grid = float(merged["peak_pk"]) * np.exp(-0.5 * (xx ** 2 + yy ** 2) / sig2)
        return fn(pk_grid, dx_m=float(coords[1] - coords[0]))
    if fid == "DA-06":
        return float(fn(-merged["half_x"], merged["half_x"], -merged["half_y"], merged["half_y"], merged["sx"], merged["sy"], mx=merged["mx"]))
    if fid == "DA-08":
        return float(fn([1.0, 1.0, 1.0], [merged["sigma_v0"], merged["sigma_wind"], merged["sigma_aim"]]))
    if fid == "DA-09":
        samples = fn(merged["sx"], merged["sy"], rho=merged["rho"], n_samples=400, rng=np.random.default_rng(42))
        corr = float(np.corrcoef(samples[:, 0], samples[:, 1])[0, 1])
        return {"sample_corr": corr, "mean_x": float(np.mean(samples[:, 0])), "mean_y": float(np.mean(samples[:, 1]))}
    if fid == "MC-01":
        rng = np.random.default_rng(42)
        arr = rng.normal(0.0, float(merged["sigma"]), size=int(merged["n_samples"]))
        return fn(arr, confidence=float(merged["confidence"]))
    if fid == "MC-04":
        z1, z2 = fn(merged["u1"], merged["u2"])
        return {"z1": float(z1), "z2": float(z2)}
    if fid == "MC-09":
        rng = np.random.default_rng(42)
        arr = rng.normal(float(merged["mean_range_m"]), float(merged["sigma_range_m"]), size=2000)
        return {"hazard_distance_m": float(fn(arr, q=float(merged["q"])))}
    return fn(**merged)


def evaluate_sandbox_equation(
    formula_id: str,
    params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute one sandbox-enabled registered equation inside `ProvenanceTracker`."""
    fid = str(formula_id).strip().upper()
    if fid not in EQUATION_SANDBOX_SPECS:
        raise KeyError(f"Formula '{fid}' is not configured in EQUATION_SANDBOX_SPECS.")
    spec = EQUATION_SANDBOX_SPECS[fid]
    kb_row = get_kb().formulas_by_id[fid]

    merged: dict[str, Any] = {}
    for p in spec["params"]:
        pname = p["name"]
        raw_v = (params or {}).get(pname, p["default"])
        merged[pname] = int(round(float(raw_v))) if isinstance(p["default"], int) else float(raw_v)

    with ProvenanceTracker() as tracker:
        res = _invoke_sandbox_formula(fid, merged)
        prov = tracker.to_provenance_dict(seed=None, sampler="analytic", fidelity="exact")

    primary_val = _extract_primary_scalar(res, spec["primary_output_key"])
    return {
        "formula_id": fid,
        "name": str(kb_row["name"]),
        "module": str(kb_row["module"]),
        "equation_latex": str(kb_row.get("equation_latex", "")),
        "source_id": str(kb_row.get("source_id", "")),
        "inputs": merged,
        "result": res,
        "primary_value": float(primary_val),
        "output_label": str(spec["output_label"]),
        "output_unit": str(spec["output_unit"]),
        "provenance": prov,
    }


def sweep_sandbox_equation(
    formula_id: str,
    sweep_param: str | None = None,
    start: float | None = None,
    stop: float | None = None,
    points: int = 40,
    base_params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Generate a 1D sensitivity curve across one sandbox parameter for interactive plotting."""
    fid = str(formula_id).strip().upper()
    if fid not in EQUATION_SANDBOX_SPECS:
        raise KeyError(f"Formula '{fid}' is not configured in EQUATION_SANDBOX_SPECS.")
    spec = EQUATION_SANDBOX_SPECS[fid]
    fn = FORMULA_REGISTRY[fid]

    param_name = sweep_param or str(spec["sweep_default_param"])
    p_meta = next((p for p in spec["params"] if p["name"] == param_name), None)
    if p_meta is None:
        raise KeyError(f"Parameter '{param_name}' is not part of sandbox formula '{fid}'.")

    lo = float(p_meta["min"] if start is None else start)
    hi = float(p_meta["max"] if stop is None else stop)
    n_pts = max(5, min(200, int(points)))
    grid = np.linspace(lo, hi, n_pts)

    base = {
        p["name"]: (int(round(float((base_params or {}).get(p["name"], p["default"]))))
                    if isinstance(p["default"], int)
                    else float((base_params or {}).get(p["name"], p["default"])))
        for p in spec["params"]
    }

    xs: list[float] = []
    ys: list[float] = []
    for val in grid:
        cur = dict(base)
        cur[param_name] = int(round(float(val))) if isinstance(p_meta["default"], int) else float(val)
        res = _invoke_sandbox_formula(fid, cur)
        xs.append(float(cur[param_name]))
        ys.append(_extract_primary_scalar(res, spec["primary_output_key"]))

    return {
        "formula_id": fid,
        "sweep_param": param_name,
        "sweep_label": f"{p_meta['label']} ({p_meta['unit']})",
        "output_key": str(spec["primary_output_key"]),
        "output_label": str(spec["output_label"]),
        "output_unit": str(spec["output_unit"]),
        "x_values": xs,
        "y_values": ys,
    }


def sweep_sandbox_equation_2d(
    formula_id: str,
    param_x: str | None = None,
    param_y: str | None = None,
    x_start: float | None = None,
    x_stop: float | None = None,
    y_start: float | None = None,
    y_stop: float | None = None,
    nx: int = 18,
    ny: int = 18,
    base_params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Generate a 2D trade-surface contour matrix across two sandbox parameters."""
    fid = str(formula_id).strip().upper()
    if fid not in EQUATION_SANDBOX_SPECS:
        raise KeyError(f"Formula '{fid}' is not configured in EQUATION_SANDBOX_SPECS.")
    spec = EQUATION_SANDBOX_SPECS[fid]
    p_list = spec["params"]
    if len(p_list) < 2:
        raise ValueError(f"Formula '{fid}' has fewer than 2 parameters; 2D sweep requires at least 2.")

    px_name = param_x or str(p_list[0]["name"])
    py_name = param_y or str(p_list[1]["name"])
    if px_name == py_name:
        raise ValueError("param_x and param_y must be distinct for a 2D trade surface.")

    px_meta = next((p for p in p_list if p["name"] == px_name), None)
    py_meta = next((p for p in p_list if p["name"] == py_name), None)
    if px_meta is None or py_meta is None:
        raise KeyError(f"Unknown sweep parameter(s) ({px_name}, {py_name}) for '{fid}'.")

    gx = np.linspace(float(px_meta["min"] if x_start is None else x_start), float(px_meta["max"] if x_stop is None else x_stop), max(5, min(60, int(nx))))
    gy = np.linspace(float(py_meta["min"] if y_start is None else y_start), float(py_meta["max"] if y_stop is None else y_stop), max(5, min(60, int(ny))))

    base = {
        p["name"]: (int(round(float((base_params or {}).get(p["name"], p["default"]))))
                    if isinstance(p["default"], int)
                    else float((base_params or {}).get(p["name"], p["default"])))
        for p in p_list
    }

    z_mat: list[list[float]] = []
    for y_val in gy:
        row_vals: list[float] = []
        yv = int(round(float(y_val))) if isinstance(py_meta["default"], int) else float(y_val)
        for x_val in gx:
            cur = dict(base)
            cur[px_name] = int(round(float(x_val))) if isinstance(px_meta["default"], int) else float(x_val)
            cur[py_name] = yv
            res = _invoke_sandbox_formula(fid, cur)
            row_vals.append(_extract_primary_scalar(res, spec["primary_output_key"]))
        z_mat.append(row_vals)

    return {
        "formula_id": fid,
        "param_x": px_name,
        "param_y": py_name,
        "x_label": f"{px_meta['label']} ({px_meta['unit']})",
        "y_label": f"{py_meta['label']} ({py_meta['unit']})",
        "output_key": str(spec["primary_output_key"]),
        "output_label": str(spec["output_label"]),
        "output_unit": str(spec["output_unit"]),
        "x_values": [int(round(float(v))) if isinstance(px_meta["default"], int) else float(v) for v in gx],
        "y_values": [int(round(float(v))) if isinstance(py_meta["default"], int) else float(v) for v in gy],
        "z_matrix": z_mat,
    }


__all__ = [
    "EQUATION_SANDBOX_SPECS",
    "evaluate_sandbox_equation",
    "get_equation_catalog",
    "sweep_sandbox_equation",
    "sweep_sandbox_equation_2d",
    "ea_01_sutherland_viscosity",
    "ea_02_cipm2007_air_density",
    "ea_03_morrison_sphere_drag",
    "ea_04_singh_universal_sphere_drag",
    "ea_05_log_law_wind_profile",
    "ea_06_didion_crosswind_drift",
    "ea_07_mach_cone_angle",
    "ea_08_normal_shock_jump",
    "ea_09_mach_stem_triple_point",
    "ea_10_oblique_shock_theta_beta_m",
    "ea_11_prandtl_meyer_expansion",
    "cu_01_optimal_pattern_radius",
    "cu_02_negative_binomial_hit_prob",
    "cu_03_recht_ipson_residual_velocity",
    "cu_04_wen_frp_ballistic_limit",
    "cu_05_faa_shear_plugging_v50",
    "cu_06_saami_recoil_impulse",
    "cu_07_rotor_blade_strike_prob",
    "cu_08_forrestal_concrete_penetration",
    "cu_09_ndrc_concrete_limits",
    "cu_10_tate_alekseevskii_interface",
    "cu_11_era_flyer_velocity",
    "se_01_radar_range_equation",
    "se_02_projectile_rcs_po",
    "se_03_rotor_micro_doppler",
    "se_04_friis_path_loss_db",
    "se_05_ew_jamming_to_signal_db",
    "se_06_beer_lambert_transmission",
    "se_07_acoustic_spl_db",
    "se_08_urban_canyon_reflection",
    "se_09_acoustic_ray_refraction",
    "fc_01_proportional_navigation",
    "fc_02_singer_maneuver_correlation",
    "fc_03_wilkening_sls_salvo",
    "fc_04_washburn_salvo_bounds",
    "fc_05_gittins_priority_index",
    "fc_06_usable_engagement_window",
    "fc_07_arrhenius_stabilizer_rate",
    "fc_08_frank_kamenetskii_delta",
    "vv_01_asme_vv20_validation",
    "vv_02_ferson_oberkampf_avm",
    "vv_03_wald_sprt",
    "vv_04_clopper_pearson_ci",
    "vv_05_agresti_coull_ci",
    "vv_06_morris_elementary_effects",
    "vv_07_jansen_sobol_total_index",
    "vv_08_matern52_kernel",
    "vv_09_gum_expanded_uncertainty",
    "vv_10_mc_sample_size_convergence",
    "vv_11_topsis_closeness",
    "vv_12_gum_finite_diff_sensitivity",
    "ib_09_lawton_barrel_erosion",
    "ib_10_barrel_convective_radiative_cooling",
    "se_12_fried_coherence_turbulent_spread",
    "se_13_rytov_scintillation_variance",
    "se_14_thermal_blooming_strehl",
    "se_15_hpm_far_field_strength",
    "se_16_hpm_multipulse_upset_pk",
    "tb_17_friedlander_decay_inversion",
    "tf_16_controlled_frag_dynamic_spray",
    "tp_07_rosenberg_dekel_perforation",
    "tp_08_zaera_florence_ceramic_armor",
    "cu_15_multirotor_power_and_acoustic_spl",
    "cu_16_salvo_swarm_attrition",
    "vv_13_gum_student_t_coverage",
    "se_17_johnson_ttp_acquisition",
    "se_18_eoir_thermal_snr_range",
    "se_19_marcum_nonfluctuating_pd",
    "se_20_swerling_fluctuating_pd",
    "se_21_two_ray_multipath_factor",
    "tb_18_blast_wall_diffraction",
    "tb_19_confined_quasistatic_pressure",
    "tb_20_ground_shock_ppv",
    "ib_11_le_duc_interior_ballistics",
    "eb_18_dynamic_stability_factor",
    "ea_12_fay_riddell_stagnation_heating",
]
