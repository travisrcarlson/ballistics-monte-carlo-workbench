"""C-UAS Acoustic Muzzle-Blast, Friendly Danger-Cone & Collateral Safety Envelope Engine."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from ammo_mc.cuas_defense import simulate_cuas_pellet_fallout_hazard
from ammo_mc.small_arms import get_choke_definitions, get_shotgun_presets


def _acoustic_radius_for_db(
    target_db: float,
    l0_db_at_1m: float,
    theta_rel_rad: float,
    air_atten_db_per_m: float = 0.016,
) -> float:
    """Solve L(r, theta) = target_db for range r (m) under spherical spreading + directional lobe."""
    dir_gain = 6.5 * math.cos(theta_rel_rad) - 3.0 * (1.0 - math.cos(theta_rel_rad))
    l_eff_1m = l0_db_at_1m + dir_gain
    if l_eff_1m <= target_db:
        return 0.5
    # Bracket and bisection for 20*log10(r) + alpha*r = l_eff_1m - target_db
    rhs = l_eff_1m - target_db
    lo, hi = 0.5, 650.0
    for _ in range(36):
        mid = 0.5 * (lo + hi)
        loss = 20.0 * math.log10(max(mid, 0.25)) + air_atten_db_per_m * mid
        if loss < rhs:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def evaluate_urban_canyon_facades(
    firing_azimuth_deg: float,
    firing_elevation_deg: float,
    muzzle_peak_1m_db: float,
    fallout_x_m: np.ndarray,
    fallout_y_m: np.ndarray,
    urban_buildings: list[dict[str, float]] | None = None,
    corridor_width_m: float = 18.0,
) -> dict[str, Any]:
    """Model street-canyon acoustic facade reflection (+3..6 dB) and building backstop pellet arrest."""
    cw = max(4.0, float(corridor_width_m))
    facade_reflection_gain_db = round(min(6.0, 3.0 + 3.0 * math.exp(-cw / 18.0)), 2)

    if urban_buildings is None:
        half_w = 0.5 * cw
        buildings = [
            {"name": "Facade North", "x_min": -20.0, "x_max": 260.0, "y_min": half_w, "y_max": half_w + 14.0, "height_m": 20.0},
            {"name": "Facade South", "x_min": -20.0, "x_max": 260.0, "y_min": -(half_w + 14.0), "y_max": -half_w, "height_m": 20.0},
            {"name": "Downrange Block", "x_min": 120.0, "x_max": 150.0, "y_min": -25.0, "y_max": 25.0, "height_m": 22.0},
        ]
    else:
        buildings = [dict(b) for b in urban_buildings]

    xs = np.asarray(fallout_x_m, dtype=np.float64)
    ys = np.asarray(fallout_y_m, dtype=np.float64)
    el_rad = math.radians(max(1.0, min(85.0, float(firing_elevation_deg))))
    arrested_flags = np.zeros(xs.size, dtype=bool)
    max_open_r = 0.0

    for i in range(xs.size):
        xi, yi = float(xs[i]), float(ys[i])
        r_imp = math.hypot(xi, yi)
        blocked = False
        for b in buildings:
            bx0, bx1 = float(b["x_min"]), float(b["x_max"])
            by0, by1 = float(b["y_min"]), float(b["y_max"])
            bh = max(0.0, float(b.get("height_m", 15.0)))
            # Sample 12 points along horizontal pellet ground track from origin to (xi, yi)
            for frac in np.linspace(0.25, 1.0, 12):
                px = xi * float(frac)
                py = yi * float(frac)
                if bx0 <= px <= bx1 and by0 <= py <= by1:
                    r_hit = r_imp * float(frac)
                    # Estimate descending altitude fraction toward ground
                    est_alt = max(0.0, r_hit * math.tan(el_rad) * (1.0 - float(frac)))
                    if bh >= est_alt:
                        blocked = True
                        break
            if blocked:
                break
        arrested_flags[i] = blocked
        if not blocked:
            max_open_r = max(max_open_r, r_imp)

    n_tot = max(1, int(xs.size))
    n_arr = int(np.sum(arrested_flags))
    return {
        "corridor_width_m": cw,
        "facade_reflection_gain_db": facade_reflection_gain_db,
        "effective_canyon_1m_db": round(float(muzzle_peak_1m_db) + facade_reflection_gain_db, 1),
        "building_count": len(buildings),
        "buildings": buildings,
        "arrested_pellets": n_arr,
        "arrested_pct": round(100.0 * n_arr / n_tot, 1),
        "open_street_fallout_pellets": n_tot - n_arr,
        "effective_corridor_max_range_m": round(max_open_r, 1),
    }


def evaluate_acoustic_ray_refraction(
    range_m: float = 250.0,
    source_height_m: float = 2.0,
    temp_grad_c_per_100m: float = -0.65,
    wind_grad_mps_per_100m: float = 0.0,
    temp_c: float = 15.0,
) -> dict[str, Any]:
    """Compute atmospheric thermal & wind-shear acoustic ray curvature, shadow onset, and SPL delta."""
    r = max(1.0, float(range_m))
    h_s = max(0.2, float(source_height_m))
    t_k = max(180.0, float(temp_c) + 273.15)
    c0 = math.sqrt(1.4 * 287.05287 * t_k)
    # dc/dz from temperature lapse: dc/dT = c0 / (2*T); convert per 100 m -> per m
    dc_temp_dz = (c0 / (2.0 * t_k)) * (float(temp_grad_c_per_100m) / 100.0)
    dc_wind_dz = float(wind_grad_mps_per_100m) / 100.0
    dc_eff_dz = dc_temp_dz + dc_wind_dz

    if abs(dc_eff_dz) < 1e-6:
        r_curv = 1.0e9
    else:
        r_curv = c0 / abs(dc_eff_dz)

    if dc_eff_dz > 0.001:
        regime = "downward_ducting"
        shadow_onset = None
        # Nocturnal / downwind ducting focuses rays toward ground (+dB up to +6 dB)
        spl_delta = min(6.0, 1.8 * math.log10(1.0 + r / max(40.0, 0.03 * r_curv)) * (1.0 + min(2.0, dc_eff_dz * 40.0)))
    elif dc_eff_dz < -0.001:
        regime = "upward_shadow"
        shadow_onset = math.sqrt(2.0 * h_s * r_curv)
        if r <= shadow_onset:
            spl_delta = -1.5 * (r / max(shadow_onset, 1.0)) ** 2
        else:
            excess = (r - shadow_onset) / max(shadow_onset, 1.0)
            spl_delta = max(-12.0, -1.5 - 6.5 * math.log10(1.0 + 3.0 * excess))
    else:
        regime = "neutral"
        shadow_onset = None
        spl_delta = 0.0

    spl_delta = max(-12.0, min(6.0, spl_delta))
    return {
        "range_m": float(r),
        "source_height_m": float(h_s),
        "sound_speed_mps": float(c0),
        "dc_eff_dz_per_s": float(dc_eff_dz),
        "curvature_radius_m": float(r_curv),
        "regime": regime,
        "shadow_onset_range_m": None if shadow_onset is None else round(float(shadow_onset), 2),
        "spl_refraction_delta_db": float(spl_delta),
    }


def evaluate_cuas_collateral_safety_envelope(
    n_barrels: int = 6,
    barrels_per_burst: int = 2,
    ammunition_preset: str = "12G_NO4_BUCK_C_UAS",
    default_choke: str = "Modified",
    default_barrel_length_in: float = 24.0,
    firing_elevation_deg: float = 35.0,
    firing_azimuth_deg: float = 0.0,
    turret_height_m: float = 2.0,
    wind_downrange_mps: float = 0.0,
    wind_crossrange_mps: float = 0.0,
    environment_type: str = "urban_permissive",
    calibration_profile: dict[str, Any] | None = None,
    n_sample_pellets: int = 240,
    seed: int = 42,
    drone_mass_kg: float = 1.5,
    drone_altitude_m: float = 35.0,
    drone_frontal_area_m2: float = 0.06,
    site_altitude_m: float = 0.0,
    wind_profile_mode: str = "power_law",
    intercept_range_m: float = 40.0,
    drone_speed_mps: float = 25.0,
    warhead_blast_radius_m: float = 8.0,
    urban_buildings: list[dict[str, float]] | None = None,
    corridor_width_m: float = 18.0,
    temp_lapse_c_per_100m: float = -0.65,
    wind_shear_mps_per_100m: float = 0.0,
) -> dict[str, Any]:
    """Compute directional 12-ga muzzle-blast dB contours, friendly danger cone, & falling-pellet KE tiers."""
    cp = dict(calibration_profile or {})
    presets = get_shotgun_presets()
    ammo = presets.get(ammunition_preset, presets["12G_NO4_BUCK_C_UAS"])
    choke_defs = get_choke_definitions()
    c_info = choke_defs.get(default_choke, choke_defs["Modified"])
    p_bench = float(c_info["benchmark_40yd_30in_pct"])
    sigma_ref = 0.381 / math.sqrt(-2.0 * math.log(1.0 - p_bench))
    spread_fac = max(0.35, float(cp.get("spread_factor", 1.0) or 1.0))
    mv_scale = max(0.5, min(1.5, float(cp.get("mv_scale", 1.0) or 1.0)))

    # 1. Directional Muzzle-Blast Acoustic Contours (175 dB, 165 dB, 140 dB peak SPL)
    bpb = max(1, min(int(n_barrels), int(barrels_per_burst)))
    b_len = max(14.0, min(32.0, float(default_barrel_length_in)))
    # Shorter barrels & higher MV raise muzzle exit overpressure; multi-barrel simultaneous/tight ripple adds power
    l0_1m = 168.5 + 0.35 * (24.0 - b_len) + 9.0 * math.log10(max(bpb, 1)) + 15.0 * math.log10(max(mv_scale, 0.8))
    if str(environment_type) == "urban_canyon":
        air_atten = 0.010  # Reverberant hard facades slow attenuation
        l0_1m += min(6.0, 3.0 + 3.0 * math.exp(-max(float(corridor_width_m), 4.0) / 18.0))
    else:
        air_atten = 0.016

    az0_rad = math.radians(firing_azimuth_deg)
    el0_rad = math.radians(max(0.0, min(85.0, firing_elevation_deg)))
    thetas_rel = np.linspace(0.0, 2.0 * math.pi, 73, endpoint=True)
    db_contours: dict[str, dict[str, Any]] = {}
    for db_level, key_lbl in ((175.0, "db_175"), (165.0, "db_165"), (140.0, "db_140")):
        xs: list[float] = []
        ys: list[float] = []
        rads: list[float] = []
        for th in thetas_rel:
            r_db = _acoustic_radius_for_db(db_level, l0_1m, float(th), air_atten_db_per_m=air_atten)
            world_ang = az0_rad + float(th)
            xs.append(round(r_db * math.cos(world_ang), 2))
            ys.append(round(r_db * math.sin(world_ang), 2))
            rads.append(r_db)
        db_contours[key_lbl] = {
            "threshold_db": db_level,
            "x_m": xs,
            "y_m": ys,
            "max_downrange_m": round(rads[0], 1),
            "rear_radius_m": round(rads[len(rads) // 2], 1),
            "flank_radius_m": round(rads[len(rads) // 4], 1),
        }

    # 2. Friendly-Troop Direct-Fire Danger-Space Cone
    theta_3sig_deg = math.degrees((sigma_ref / 36.58) * spread_fac) * 3.0 + 3.5
    half_cone_deg = max(6.0, min(32.0, theta_3sig_deg))
    # Direct low-angle ground danger projection vs elevated sky shot
    if firing_elevation_deg < 12.0:
        direct_cone_len_m = 260.0 if float(ammo.get("pellet_mass_g", 1.34)) >= 1.5 else 210.0
    else:
        direct_cone_len_m = max(45.0, min(220.0, (float(turret_height_m) + 3.0) / max(math.tan(el0_rad), 0.12) + 85.0))
    c_angs = np.linspace(az0_rad - math.radians(half_cone_deg), az0_rad + math.radians(half_cone_deg), 19)
    cone_x = [0.0] + [round(direct_cone_len_m * math.cos(float(a)), 2) for a in c_angs] + [0.0]
    cone_y = [0.0] + [round(direct_cone_len_m * math.sin(float(a)), 2) for a in c_angs] + [0.0]

    # 3. Falling-Pellet Kinetic Energy Collateral Risk Footprint
    eff_bbl_len_for_mv = b_len + (mv_scale - 1.0) * float(ammo["v0_mps"]) / 2.2
    fallout = simulate_cuas_pellet_fallout_hazard(
        n_barrels=int(n_barrels),
        ammunition_preset=ammunition_preset,
        default_choke=default_choke,
        default_barrel_length_in=max(14.0, min(34.0, eff_bbl_len_for_mv)),
        firing_elevation_deg=firing_elevation_deg,
        firing_azimuth_deg=firing_azimuth_deg,
        turret_height_m=turret_height_m,
        wind_downrange_mps=wind_downrange_mps,
        wind_crossrange_mps=wind_crossrange_mps,
        site_altitude_m=site_altitude_m,
        wind_profile_mode=wind_profile_mode,
        n_sample_pellets=int(n_sample_pellets),
        seed=seed,
    )
    gi = fallout["ground_impacts"]
    e_arr = np.asarray(gi["energy_j"], dtype=np.float64)
    r_arr = np.asarray(gi["range_m"], dtype=np.float64)
    x_arr = np.asarray(gi["x_m"], dtype=np.float64)
    y_arr = np.asarray(gi["y_m"], dtype=np.float64)

    tiers: list[str] = []
    n_lethal = 0
    n_injury = 0
    n_glass = 0
    n_safe = 0
    for e_val in e_arr:
        if e_val >= 15.0:
            tiers.append("Lethal (>15 J)")
            n_lethal += 1
        elif e_val >= 2.0:
            tiers.append("Injury (2-15 J)")
            n_injury += 1
        elif e_val >= 0.5:
            tiers.append("Property/Glass (0.5-2 J)")
            n_glass += 1
        else:
            tiers.append("Safe (<0.5 J)")
            n_safe += 1

    n_tot = max(1, len(e_arr))
    lethal_pct = round(100.0 * n_lethal / n_tot, 1)
    injury_pct = round(100.0 * (n_lethal + n_injury) / n_tot, 1)

    # Dual-Criterion Energy + Sectional Energy Density (RCC 321-23 & Kneubuehl 2022)
    d_cm = max(0.05, float(ammo.get("pellet_diameter_mm", 6.10)) / 10.0)
    area_cm2 = math.pi * 0.25 * (d_cm ** 2)
    sed_arr = e_arr / max(area_cm2, 1e-6)
    rcc_blunt_cas_pct = round(float(np.mean(e_arr >= 14.91)) * 100.0, 1)
    rcc_prone_fat_pct = round(float(np.mean(e_arr >= 18.98)) * 100.0, 1)
    rcc_stand_fat_pct = round(float(np.mean(e_arr >= 33.89)) * 100.0, 1)
    rcc_pen_cas_pct = round(float(np.mean(sed_arr >= 7.145)) * 100.0, 1)
    kneubuehl_skin_pct = round(float(np.mean(sed_arr >= 10.0)) * 100.0, 1)
    kneubuehl_eye_pct = round(float(np.mean(sed_arr >= 3.0)) * 100.0, 1)

    # Falling Drone Debris Impact Energy (SE-F04) vs FAA Cat 2/3, ASTM, EASA
    m_dr = max(0.1, float(drone_mass_kg))
    h_dr = max(1.0, float(drone_altitude_m))
    a_dr = max(0.005, float(drone_frontal_area_m2))
    rho_sl = 1.225
    cd_dr = 0.30
    k_dr = (cd_dr * rho_sl * a_dr) / (2.0 * m_dr)
    v_term_mps = math.sqrt((2.0 * m_dr * 9.80665) / max(cd_dr * rho_sl * a_dr, 1e-6))
    v_imp_dr_mps = v_term_mps * math.sqrt(max(0.0, 1.0 - math.exp(-2.0 * k_dr * h_dr)))
    e_imp_dr_j = 0.5 * m_dr * (v_imp_dr_mps ** 2)
    debris_tier = (
        "Exceeds EASA (>=80 J)" if e_imp_dr_j >= 80.0
        else ("Exceeds ASTM (>=73 J)" if e_imp_dr_j >= 73.0
              else ("Exceeds FAA Cat 3 (>=34 J)" if e_imp_dr_j >= 34.0
                    else ("Exceeds FAA Cat 2 (>=15 J)" if e_imp_dr_j >= 15.0 else "Below 15 J")))
    )

    shot_num_est = float(ammo.get("pellet_diameter_mm", 6.10))
    ar_dist_x_m = 1073.0 if shot_num_est > 2.45 else 275.0  # AR 385-63 Table 5-1: >7.5 shot -> 1073 m, 7.5-9 -> 275 m
    doctrine_reference_overlays = {
        "ar_385_63_table_5_1": {
            "dist_x_m": ar_dist_x_m,
            "class_note": "Shot > #7.5 / Buckshot / Slug (Dist X = 1,073 m)" if ar_dist_x_m > 500.0 else "Shot #7.5-#9 Trap/Skeet (Dist X = 275 m)",
        },
        "uk_jsp_403_vol2_ch2_table3": {
            "lateral_cone_mils": 80.0,
            "vertical_cone_mils": 200.0,
            "note": "UK JSP 403 Vol 2 Ch 2 Table 3 Cone of Fire: +80 mils lateral (azimuth), +200 mils vertical (elevation).",
        },
    }

    max_rng_99 = float(fallout["summary"]["max_fallout_range_99_m"])
    mean_imp_j = float(fallout["summary"]["mean_impact_energy_j"])
    r_140 = float(db_contours["db_140"]["max_downrange_m"])
    r_165 = float(db_contours["db_165"]["max_downrange_m"])
    r_rear_safe = round(max(12.0, float(db_contours["db_140"]["rear_radius_m"])), 1)

    if lethal_pct <= 1.0 and injury_pct <= 15.0 and firing_elevation_deg >= 25.0:
        verdict = "CLEARED_WITH_STANDOFF"
        verdict_note = (
            f"Safe for perimeter C-UAS above {firing_elevation_deg:.0f} deg el: falling lethal pellet fraction is {lethal_pct:.1f}% "
            f"(mean {mean_imp_j:.2f} J); maintain >={r_rear_safe:.0f} m unprotected crew rear standoff and {max_rng_99:.0f} m downrange buffer."
        )
    elif firing_elevation_deg < 20.0 or lethal_pct > 15.0:
        verdict = "RESTRICTED_ELEVATION_OR_AMMO"
        verdict_note = (
            f"HIGH COLLATERAL RISK: {lethal_pct:.1f}% lethal fallout (>15 J) / low {firing_elevation_deg:.0f} deg fire angle. "
            f"Raise minimum fire-inhibit elevation >= 28 deg or restrict urban overflight sectors to lighter shot (#4 Buck / Steel)."
        )
    else:
        verdict = "CLEARED_PERIMETER_CONTROLLED"
        verdict_note = (
            f"Controlled collateral envelope: {injury_pct:.1f}% injury-tier (>=2 J) pellets landing around {fallout['summary']['mean_fallout_range_m']:.0f} m; "
            f"clear unprotected personnel within {r_140:.0f} m downrange / {r_165:.0f} m single-hearing-protection zone."
        )

    # Post-kill UXO & ballistic wreck carry-on ellipse (SE-C20 / DT-F09)
    v_dr_in = max(1.0, float(drone_speed_mps))
    r_int = max(5.0, float(intercept_range_m))
    x_carry_m = v_dr_in * math.sqrt(2.0 * h_dr / 9.80665)
    # Inbound kamikaze vector travels toward origin along -u_az; drift offsets ellipse along wind
    t_fall_dr = math.sqrt(2.0 * h_dr / 9.80665)
    ux_az, uy_az = math.cos(az0_rad), math.sin(az0_rad)
    vx_w_dr = wind_downrange_mps * ux_az - wind_crossrange_mps * uy_az
    vy_w_dr = wind_downrange_mps * uy_az + wind_crossrange_mps * ux_az
    cx_uxo = (r_int - x_carry_m) * ux_az + 0.5 * vx_w_dr * t_fall_dr
    cy_uxo = (r_int - x_carry_m) * uy_az + 0.5 * vy_w_dr * t_fall_dr
    r_blast = max(1.0, float(warhead_blast_radius_m))
    semi_major_uxo = r_blast + 0.18 * x_carry_m
    semi_minor_uxo = r_blast + 0.08 * x_carry_m
    ang_pts = np.linspace(0.0, 2.0 * math.pi, 37, endpoint=True)
    uxo_poly_xy = [
        [
            round(cx_uxo + semi_major_uxo * math.cos(float(t)) * ux_az - semi_minor_uxo * math.sin(float(t)) * uy_az, 2),
            round(cy_uxo + semi_major_uxo * math.cos(float(t)) * uy_az + semi_minor_uxo * math.sin(float(t)) * ux_az, 2),
        ]
        for t in ang_pts
    ]

    return {
        "summary": {
            "verdict": verdict,
            "verdict_note": verdict_note,
            "environment_type": environment_type,
            "firing_elevation_deg": round(float(firing_elevation_deg), 1),
            "firing_azimuth_deg": round(float(firing_azimuth_deg), 1),
            "muzzle_peak_1m_db": round(l0_1m, 1),
            "acoustic_140db_downrange_m": db_contours["db_140"]["max_downrange_m"],
            "acoustic_165db_downrange_m": db_contours["db_165"]["max_downrange_m"],
            "acoustic_175db_downrange_m": db_contours["db_175"]["max_downrange_m"],
            "crew_rear_140db_standoff_m": r_rear_safe,
            "direct_fire_cone_range_m": round(direct_cone_len_m, 1),
            "direct_fire_half_angle_deg": round(half_cone_deg, 1),
            "fallout_99pct_range_m": round(max_rng_99, 1),
            "mean_impact_energy_j": round(mean_imp_j, 2),
            "lethal_15j_pct": lethal_pct,
            "injury_2j_pct": injury_pct,
            "glass_risk_pct": round(100.0 * n_glass / n_tot, 1),
            "safe_low_energy_pct": round(100.0 * n_safe / n_tot, 1),
            "recommended_min_elevation_deg": 28.0 if lethal_pct > 2.0 or firing_elevation_deg < 20.0 else 18.0,
            "site_altitude_m": round(float(site_altitude_m), 1),
            "uxo_carryon_center_range_m": round(math.hypot(cx_uxo, cy_uxo), 1),
        },
        "acoustic_contours": db_contours,
        "direct_fire_cone": {"x_m": cone_x, "y_m": cone_y},
        "fallout_impacts": {
            "x_m": [round(float(v), 2) for v in x_arr],
            "y_m": [round(float(v), 2) for v in y_arr],
            "range_m": [round(float(v), 2) for v in r_arr],
            "energy_j": [round(float(v), 2) for v in e_arr],
            "risk_tier": tiers,
        },
        "shotfall_contour_95_xy_m": fallout.get("shotfall_contour_95_xy_m", []),
        "uxo_carryon_ellipse": {
            "center_x_m": round(cx_uxo, 2),
            "center_y_m": round(cy_uxo, 2),
            "carry_on_distance_m": round(x_carry_m, 1),
            "semi_major_m": round(semi_major_uxo, 1),
            "semi_minor_m": round(semi_minor_uxo, 1),
            "polygon_xy_m": uxo_poly_xy,
        },
        "tier_breakdown": [
            {"tier": "Lethal (>15 J)", "count": n_lethal, "share_pct": lethal_pct},
            {"tier": "Injury (2-15 J)", "count": n_injury, "share_pct": round(100.0 * n_injury / n_tot, 1)},
            {"tier": "Property/Glass (0.5-2 J)", "count": n_glass, "share_pct": round(100.0 * n_glass / n_tot, 1)},
            {"tier": "Safe (<0.5 J)", "count": n_safe, "share_pct": round(100.0 * n_safe / n_tot, 1)},
        ],
        "dual_criterion_hazards": {
            "pellet_area_cm2": round(area_cm2, 4),
            "mean_specific_energy_j_cm2": round(float(np.mean(sed_arr)), 2),
            "rcc_321_23_blunt_casualty_14_91j_pct": rcc_blunt_cas_pct,
            "rcc_321_23_fatality_prone_18_98j_pct": rcc_prone_fat_pct,
            "rcc_321_23_fatality_standing_33_89j_pct": rcc_stand_fat_pct,
            "rcc_321_23_penetration_casualty_7_145j_cm2_pct": rcc_pen_cas_pct,
            "kneubuehl_skin_10j_cm2_pct": kneubuehl_skin_pct,
            "kneubuehl_eye_3j_cm2_pct": kneubuehl_eye_pct,
        },
        "falling_drone_debris": {
            "drone_mass_kg": m_dr,
            "drone_altitude_m": h_dr,
            "terminal_velocity_mps": round(v_term_mps, 2),
            "impact_velocity_mps": round(v_imp_dr_mps, 2),
            "impact_energy_j": round(e_imp_dr_j, 1),
            "threshold_status": debris_tier,
            "uxo_post_kill_notice": (
                "SE-C20 UXO caution: downed strike drones retain unexploded payload and thermal-runaway "
                "LiPo/Li-Ion risk downrange until EOD clearance."
            ),
        },
        "doctrine_reference_overlays": doctrine_reference_overlays,
        "urban_canyon_analysis": (
            evaluate_urban_canyon_facades(
                firing_azimuth_deg=firing_azimuth_deg,
                firing_elevation_deg=firing_elevation_deg,
                muzzle_peak_1m_db=l0_1m,
                fallout_x_m=x_arr,
                fallout_y_m=y_arr,
                urban_buildings=urban_buildings,
                corridor_width_m=corridor_width_m,
            )
            if (str(environment_type) == "urban_canyon" or urban_buildings is not None)
            else None
        ),
        "acoustic_refraction": evaluate_acoustic_ray_refraction(
            range_m=max(10.0, float(db_contours["db_140"]["max_downrange_m"])),
            source_height_m=float(turret_height_m),
            temp_grad_c_per_100m=float(temp_lapse_c_per_100m),
            wind_grad_mps_per_100m=float(wind_shear_mps_per_100m),
        ),
        "scope_notice": (
            "Engineering analysis aid only; does not replace official Range Safety Officer approvals "
            "or governing standards (AR 385-63, UK JSP 403, RCC 321-23)."
        ),
    }
