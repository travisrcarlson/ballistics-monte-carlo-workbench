"""Operational C-UAS Drone Defense Physics & Mission-Card Engine (v2.7.0).

Implements:
  - Post-kill dead-drone ballistic carry, warhead blast/fragmentation stand-off,
    and true minimum safe intercept range (R_min,safe)
  - Differentiated kill classes (instant K-kill, delayed battery thermal-runaway
    M-kill, sensor/link mission kill, and rotor-redundant degraded survival)
  - Multirotor thrust-coupled dynamic attitude (pitch/roll from velocity & acceleration)
  - Five physics-backed non-shotgun C-UAS effector models + 6-effector trade suite:
      1. Smart-Optic Rifle / RWS (5.56 / 7.62 / 12.7 mm)
      2. Programmable Airburst (30 mm AHEAD / 40 mm ABM)
      3. Kinetic Interceptor Drone (3D Proportional Navigation)
      4. Directed-Energy High-Energy Laser (HEL Beer-Lambert + dwell melt-through)
      5. RF / EW Jammer (Friis J/S link budget vs fiber-optic/AI immunity)
      6. 12G Multi-Shotgun Array baseline
  - Moving-convoy / On-the-Move (OTM) C-UAS engagement with zenith blind-cone check
  - 1-Screen Drone Defense Mission Card & ATAK/WinTAK Cursor-on-Target (CoT) XML export

Zero UI imports: callable cleanly from Streamlit, FastAPI, CLI, or tests.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import math
from typing import Any
from xml.etree import ElementTree as ET

import numpy as np

from ammo_mc.aero_sphere import exact_quadratic_drag_tof_and_velocity
from ammo_mc.cuas_defense import _estimate_burst_pk_analytics
from ammo_mc.cuas_hardware import evaluate_otm_stabilization_degradation
from ammo_mc.small_arms import (
    compute_drone_projected_geometry,
    get_drone_target_specs,
    get_shotgun_presets,
)
from ammo_mc.terminal_blast import tb_03_kingery_bulmash

_G0 = 9.80665

_DEFAULT_DRONE_META: dict[str, dict[str, float | str]] = {
    "fpv_7in_18cm_pg7m": {"mass_kg": 2.1, "warhead_tnt_kg": 0.35, "drag_area_m2": 0.042, "max_speed_mps": 32.0, "guidance_mode": "rf_piloted", "unit_cost_usd": 650.0},
    "fpv_14in_36cm_pg7m": {"mass_kg": 3.4, "warhead_tnt_kg": 0.45, "drag_area_m2": 0.068, "max_speed_mps": 28.0, "guidance_mode": "rf_piloted", "unit_cost_usd": 1100.0},
    "fpv_quad_small": {"mass_kg": 1.6, "warhead_tnt_kg": 0.25, "drag_area_m2": 0.036, "max_speed_mps": 35.0, "guidance_mode": "rf_piloted", "unit_cost_usd": 500.0},
    "commercial_quad_medium": {"mass_kg": 1.1, "warhead_tnt_kg": 0.0, "drag_area_m2": 0.052, "max_speed_mps": 21.0, "guidance_mode": "rf_piloted", "unit_cost_usd": 1500.0},
    "heavy_octocopter_large": {"mass_kg": 14.0, "warhead_tnt_kg": 3.0, "drag_area_m2": 0.19, "max_speed_mps": 16.0, "guidance_mode": "rf_piloted", "unit_cost_usd": 12000.0},
    "fixed_wing_loitering": {"mass_kg": 8.0, "warhead_tnt_kg": 2.0, "drag_area_m2": 0.065, "max_speed_mps": 45.0, "guidance_mode": "terminal_ai_optical", "unit_cost_usd": 18000.0},
    "consumer_quad_plastic_shell": {"mass_kg": 0.9, "warhead_tnt_kg": 0.0, "drag_area_m2": 0.048, "max_speed_mps": 19.0, "guidance_mode": "rf_piloted", "unit_cost_usd": 900.0},
    "fpv_quad_cfrp_hardened": {"mass_kg": 2.2, "warhead_tnt_kg": 0.35, "drag_area_m2": 0.044, "max_speed_mps": 34.0, "guidance_mode": "rf_piloted", "unit_cost_usd": 750.0},
}

_SMART_OPTIC_CALIBERS: dict[str, dict[str, float]] = {
    "5.56x45mm": {"mass_kg": 0.0040, "v0_mps": 900.0, "diameter_m": 0.0057, "cd": 0.29, "unit_cost_usd": 0.75},
    "7.62x51mm": {"mass_kg": 0.0095, "v0_mps": 840.0, "diameter_m": 0.0078, "cd": 0.28, "unit_cost_usd": 1.20},
    "12.7x99mm": {"mass_kg": 0.0428, "v0_mps": 890.0, "diameter_m": 0.0130, "cd": 0.26, "unit_cost_usd": 4.50},
}

_AIRBURST_CALIBERS: dict[str, dict[str, float]] = {
    "30mm_ahead": {
        "n_sub": 152.0,
        "sub_mass_kg": 0.0033,
        "sub_diam_m": 0.0055,
        "v0_mps": 1050.0,
        "cd": 0.32,
        "cone_half_deg": 7.5,
        "unit_cost_usd": 420.0,
    },
    "40mm_abm": {
        "n_sub": 220.0,
        "sub_mass_kg": 0.0018,
        "sub_diam_m": 0.0045,
        "v0_mps": 240.0,
        "cd": 0.36,
        "cone_half_deg": 11.0,
        "unit_cost_usd": 280.0,
    },
}

_HEL_EXTINCTION_PER_KM: dict[str, float] = {
    "clear_day": 0.08,
    "overcast_dusk": 0.25,
    "night_clear": 0.09,
    "heavy_fog_rain": 7.50,
}

_HEL_CN2_DEFAULT: dict[str, float] = {
    "clear_day": 2.0e-14,
    "overcast_dusk": 8.0e-15,
    "night_clear": 4.0e-15,
    "heavy_fog_rain": 8.0e-15,
}

_HEL_ABS_PER_KM: dict[str, float] = {
    "clear_day": 0.025,
    "overcast_dusk": 0.045,
    "night_clear": 0.025,
    "heavy_fog_rain": 0.35,
}


def _drag_kappa_per_m(mass_kg: float, diameter_m: float, cd: float, rho: float = 1.225) -> float:
    """Spatial drag deceleration coefficient kappa = 0.5 * rho * Cd * A / m (1/m)."""
    area = 0.25 * math.pi * (float(diameter_m) ** 2)
    return 0.5 * float(rho) * float(cd) * area / max(1e-6, float(mass_kg))


def _resolve_drone_spec_and_meta(drone_model: str) -> tuple[str, dict[str, Any], dict[str, float | str]]:
    specs = get_drone_target_specs()
    key = str(drone_model) if str(drone_model) in specs else "fpv_7in_18cm_pg7m"
    spec = specs[key]
    fb = _DEFAULT_DRONE_META.get(key, {})
    has_wh = bool(spec.get("has_warhead", False))
    meta: dict[str, float | str] = {
        "mass_kg": float(spec.get("mass_kg", fb.get("mass_kg", 2.2))),
        "warhead_tnt_kg": float(spec.get("warhead_tnt_kg", fb.get("warhead_tnt_kg", 0.35 if has_wh else 0.0))),
        "drag_area_m2": float(spec.get("drag_area_m2", fb.get("drag_area_m2", 0.045))),
        "max_speed_mps": float(spec.get("max_speed_mps", fb.get("max_speed_mps", 28.0))),
        "guidance_mode": str(spec.get("guidance_mode", fb.get("guidance_mode", "rf_piloted"))),
        "unit_cost_usd": float(spec.get("unit_cost_usd", fb.get("unit_cost_usd", 850.0))),
    }
    return key, spec, meta


def _warhead_blast_safe_radius_m(w_tnt_kg: float, threshold_kpa: float = 14.0) -> float:
    """Invert Kingery-Bulmash incident overpressure for safe blast/frag stand-off radius."""
    w = max(0.0, float(w_tnt_kg))
    if w <= 1e-6:
        return 0.0
    w_cbrt = w ** (1.0 / 3.0)
    lo_r, hi_r = 0.2 * w_cbrt, 80.0 * w_cbrt
    for _ in range(36):
        mid = 0.5 * (lo_r + hi_r)
        ps = float(tb_03_kingery_bulmash(mid / w_cbrt, w, "Ps"))
        if ps > threshold_kpa:
            lo_r = mid
        else:
            hi_r = mid
    frag_floor = 8.0 * w_cbrt
    return float(max(hi_r, frag_floor))


def _integrate_dead_drone_path(
    x0: float,
    z0: float,
    speed_mps: float,
    dive_rad: float,
    mass_kg: float,
    drag_area_m2: float,
    rho_kg_m3: float,
    dt_s: float,
    asset_radius_m: float,
) -> dict[str, Any]:
    """Integrate tumbling ballistic carry of a dead drone until ground impact."""
    k_drag = 0.5 * rho_kg_m3 * (1.35 * max(0.005, drag_area_m2)) / max(0.1, mass_kg)
    x = float(x0)
    z = max(0.5, float(z0))
    vx = -float(speed_mps) * math.cos(dive_rad)
    vz = -float(speed_mps) * math.sin(dive_rad)
    t = 0.0
    t_list = [t]
    x_list = [x]
    z_list = [z]
    min_dist_to_asset = math.hypot(x, max(0.0, z))
    z_at_x0: float | None = None
    prev_x, prev_z = x, z
    max_steps = int(30.0 / max(0.002, dt_s))

    for _ in range(max_steps):
        spd = math.hypot(vx, vz)
        ax = -k_drag * spd * vx
        az = -k_drag * spd * vz - _G0
        vx += ax * dt_s
        vz += az * dt_s
        x += vx * dt_s
        z += vz * dt_s
        t += dt_s

        if z_at_x0 is None and prev_x >= 0.0 and x <= 0.0:
            frac = prev_x / max(1e-9, prev_x - x)
            z_at_x0 = prev_z + frac * (z - prev_z)

        if z <= 0.0:
            denom = max(1e-9, prev_z - z)
            frac = max(0.0, min(1.0, prev_z / denom))
            x = prev_x + frac * (x - prev_x)
            t = (t - dt_s) + frac * dt_s
            z = 0.0
            t_list.append(round(t, 4))
            x_list.append(round(x, 3))
            z_list.append(0.0)
            min_dist_to_asset = min(min_dist_to_asset, abs(x))
            break

        min_dist_to_asset = min(min_dist_to_asset, math.hypot(x, z))
        if len(t_list) < 200 or int(round(t / dt_s)) % 4 == 0:
            t_list.append(round(t, 4))
            x_list.append(round(x, 3))
            z_list.append(round(z, 3))
        prev_x, prev_z = x, z

    imp_spd = math.hypot(vx, vz)
    carry_dist = float(x0 - x)
    debris_hits = (abs(x) <= asset_radius_m) or (x < 0.0 and z_at_x0 is not None and z_at_x0 <= 4.0)
    return {
        "x_impact_m": x,
        "carry_ground_distance_m": carry_dist,
        "time_to_impact_s": t,
        "impact_speed_mps": imp_spd,
        "impact_ke_j": 0.5 * mass_kg * imp_spd * imp_spd,
        "min_dist_to_asset_m": min_dist_to_asset,
        "z_at_x0_m": z_at_x0,
        "debris_hits_asset": bool(debris_hits),
        "t_s": t_list,
        "x_m": x_list,
        "z_m": z_list,
    }


def evaluate_dead_drone_carry(
    intercept_range_m: float,
    intercept_altitude_m: float,
    approach_speed_mps: float,
    dive_angle_deg: float = 15.0,
    drone_model: str = "fpv_7in_18cm_pg7m",
    drone_mass_kg: float | None = None,
    warhead_tnt_kg: float | None = None,
    drag_area_m2: float | None = None,
    asset_radius_m: float = 5.0,
    overpressure_threshold_kpa: float = 14.0,
    rho_kg_m3: float = 1.225,
    dt_s: float = 0.01,
) -> dict[str, Any]:
    """Model post-kill ballistic carry, blast stand-off, and minimum safe intercept range (R_min,safe)."""
    key, _, meta = _resolve_drone_spec_and_meta(drone_model)
    mass_kg = float(drone_mass_kg if drone_mass_kg is not None else meta["mass_kg"])
    w_tnt = float(warhead_tnt_kg if warhead_tnt_kg is not None else meta["warhead_tnt_kg"])
    cd_a = float(drag_area_m2 if drag_area_m2 is not None else meta["drag_area_m2"])
    dive_rad = math.radians(max(0.0, min(85.0, float(dive_angle_deg))))
    r_int = max(1.0, float(intercept_range_m))
    z_int = max(1.0, float(intercept_altitude_m))
    spd = max(0.0, float(approach_speed_mps))
    a_rad = max(0.5, float(asset_radius_m))

    blast_safe_r = _warhead_blast_safe_radius_m(w_tnt, overpressure_threshold_kpa)
    path = _integrate_dead_drone_path(r_int, z_int, spd, dive_rad, mass_kg, cd_a, rho_kg_m3, dt_s, a_rad)

    impact_offset = abs(path["x_impact_m"])
    blast_threatens = (w_tnt > 1e-6) and (path["min_dist_to_asset_m"] <= a_rad + blast_safe_r)
    asset_survived = not (path["debris_hits_asset"] or blast_threatens)

    # Compute R_min,safe along the approach dive angle so carry clears asset + blast/frag stand-off
    def _is_safe_at_ground_range(xg: float) -> bool:
        zg = max(1.5, xg * math.tan(dive_rad) if dive_rad > math.radians(4.0) else z_int)
        sim = _integrate_dead_drone_path(xg, zg, spd, dive_rad, mass_kg, cd_a, rho_kg_m3, max(0.015, dt_s), a_rad)
        b_bad = (w_tnt > 1e-6) and (sim["min_dist_to_asset_m"] <= a_rad + blast_safe_r)
        return not (sim["debris_hits_asset"] or b_bad)

    lo_x, hi_x = a_rad, max(25.0, path["carry_ground_distance_m"] + a_rad + blast_safe_r + 15.0)
    if not _is_safe_at_ground_range(hi_x):
        hi_x = max(hi_x * 2.0, 220.0)
    for _ in range(22):
        mid = 0.5 * (lo_x + hi_x)
        if _is_safe_at_ground_range(mid):
            hi_x = mid
        else:
            lo_x = mid
    r_min_safe = float(hi_x)

    return {
        "drone_model": key,
        "intercept_range_m": round(r_int, 2),
        "intercept_altitude_m": round(z_int, 2),
        "approach_speed_mps": round(spd, 2),
        "dive_angle_deg": round(math.degrees(dive_rad), 1),
        "drone_mass_kg": round(mass_kg, 2),
        "warhead_tnt_kg": round(w_tnt, 3),
        "carry_ground_distance_m": round(path["carry_ground_distance_m"], 2),
        "x_impact_m": round(path["x_impact_m"], 2),
        "impact_offset_from_asset_m": round(impact_offset, 2),
        "warhead_blast_safe_radius_m": round(blast_safe_r, 2),
        "min_safe_intercept_range_m": round(r_min_safe, 2),
        "asset_survived": bool(asset_survived),
        "debris_hits_asset": bool(path["debris_hits_asset"]),
        "blast_threatens_asset": bool(blast_threatens),
        "time_to_debris_impact_s": round(path["time_to_impact_s"], 3),
        "debris_impact_speed_mps": round(path["impact_speed_mps"], 2),
        "debris_impact_ke_j": round(path["impact_ke_j"], 1),
        "trajectory": {"t_s": path["t_s"], "x_m": path["x_m"], "z_m": path["z_m"]},
    }


def classify_drone_kill_outcome(
    drone_spec: dict[str, Any],
    rotor_kills: int = 0,
    core_hits: int = 0,
    core_max_energy_j: float = 0.0,
    battery_hits: int = 0,
    battery_max_energy_j: float = 0.0,
    arm_kills: int = 0,
    warhead_hits: int = 0,
    warhead_max_energy_j: float = 0.0,
    sensor_link_hits: int = 0,
    guidance_mode: str = "rf_piloted",
    time_to_asset_impact_s: float = 2.0,
) -> dict[str, Any]:
    """Differentiate instant K-kill, delayed battery M-kill, mission kill, and redundant survival."""
    max_lost_rotors = int(drone_spec.get("max_lost_rotors_survivable", 0))
    e_core = float(drone_spec.get("lethal_energy_core_j", 18.0))
    e_wh = float(drone_spec.get("lethal_energy_warhead_j", max(14.0, 0.85 * e_core)))
    g_mode = str(guidance_mode or drone_spec.get("guidance_mode", "rf_piloted")).strip().lower()
    tti = max(0.0, float(time_to_asset_impact_s))

    wh_det_risk = 0.0
    if warhead_hits >= 1 and drone_spec.get("has_warhead", False):
        ratio = warhead_max_energy_j / max(1.0, e_wh)
        wh_det_risk = float(max(0.0, min(1.0, 0.5 * (1.0 + math.tanh(2.5 * (ratio - 1.0))))))

    instant_k = (
        int(rotor_kills) > max_lost_rotors
        or int(arm_kills) >= 1
        or (int(core_hits) >= 1 and float(core_max_energy_j) >= e_core)
        or (int(warhead_hits) >= 1 and float(warhead_max_energy_j) >= e_wh)
    )
    if instant_k:
        reason = "rotor_loss_exceeded" if int(rotor_kills) > max_lost_rotors else (
            "warhead_initiated" if (int(warhead_hits) >= 1 and float(warhead_max_energy_j) >= e_wh) else (
                "arm_structural_shear" if int(arm_kills) >= 1 else "core_avionics_kill"
            )
        )
        return {
            "kill_class": "instant_k_kill",
            "reason": reason,
            "effective_asset_stop": True,
            "thermal_runaway_delay_s": 0.0,
            "maneuver_g_factor": 0.0,
            "midair_warhead_detonation_risk": round(wh_det_risk, 3),
        }

    if int(battery_hits) >= 1 and float(battery_max_energy_j) >= 0.65 * e_core:
        delay_s = max(1.2, min(4.5, 4.5 - 0.08 * (float(battery_max_energy_j) - 10.0)))
        stops_asset = tti > delay_s
        return {
            "kill_class": "delayed_m_kill",
            "reason": "battery_thermal_runaway",
            "effective_asset_stop": bool(stops_asset),
            "thermal_runaway_delay_s": round(delay_s, 2),
            "maneuver_g_factor": 0.45,
            "midair_warhead_detonation_risk": round(wh_det_risk, 3),
        }

    if int(sensor_link_hits) >= 1:
        if g_mode == "rf_piloted":
            return {
                "kill_class": "mission_kill",
                "reason": "rf_c2_link_severed",
                "effective_asset_stop": True,
                "thermal_runaway_delay_s": 0.0,
                "maneuver_g_factor": 0.0,
                "midair_warhead_detonation_risk": round(wh_det_risk, 3),
            }
        if g_mode == "fiber_optic":
            return {
                "kill_class": "mission_kill",
                "reason": "rf_immune_fiber_optic_partial",
                "effective_asset_stop": False,
                "thermal_runaway_delay_s": 0.0,
                "maneuver_g_factor": 0.70,
                "midair_warhead_detonation_risk": round(wh_det_risk, 3),
            }
        return {
            "kill_class": "mission_kill",
            "reason": "terminal_ai_lock_unaffected_by_rf",
            "effective_asset_stop": False,
            "thermal_runaway_delay_s": 0.0,
            "maneuver_g_factor": 0.90,
            "midair_warhead_detonation_risk": round(wh_det_risk, 3),
        }

    if int(rotor_kills) >= 1 and int(rotor_kills) <= max_lost_rotors:
        return {
            "kill_class": "degraded_surviving",
            "reason": "redundant_rotor_compensation",
            "effective_asset_stop": False,
            "thermal_runaway_delay_s": 0.0,
            "maneuver_g_factor": 0.65,
            "midair_warhead_detonation_risk": round(wh_det_risk, 3),
        }

    return {
        "kill_class": "no_effect",
        "reason": "non_lethal_or_miss",
        "effective_asset_stop": False,
        "thermal_runaway_delay_s": 0.0,
        "maneuver_g_factor": 1.0,
        "midair_warhead_detonation_risk": round(wh_det_risk, 3),
    }


def compute_coupled_drone_attitude(
    vx_mps: float,
    vy_mps: float,
    vz_mps: float,
    ax_mps2: float = 0.0,
    ay_mps2: float = 0.0,
    az_mps2: float = 0.0,
    drone_type: str = "quadcopter",
    mass_kg: float = 2.2,
    drag_area_m2: float = 0.045,
    rho_kg_m3: float = 1.225,
) -> dict[str, float]:
    """Compute physical pitch, roll, yaw, and thrust-to-weight coupled to flight kinematics."""
    vx, vy, vz = float(vx_mps), float(vy_mps), float(vz_mps)
    ax, ay, az = float(ax_mps2), float(ay_mps2), float(az_mps2)
    spd = math.sqrt(vx * vx + vy * vy + vz * vz)
    vh = math.hypot(vx, vy)
    yaw_rad = math.atan2(vy, vx) if vh > 0.25 else 0.0
    cos_y, sin_y = math.cos(yaw_rad), math.sin(yaw_rad)

    if str(drone_type).lower() == "fixed_wing":
        fpa_deg = math.degrees(math.atan2(vz, max(0.5, vh)))
        pitch_deg = max(-75.0, min(45.0, fpa_deg + 3.0))
        a_lat = -sin_y * ax + cos_y * ay
        roll_deg = max(-65.0, min(65.0, math.degrees(math.atan2(a_lat, _G0))))
        return {
            "pitch_deg": round(pitch_deg, 2),
            "roll_deg": round(roll_deg, 2),
            "yaw_deg": round(math.degrees(yaw_rad), 2),
            "thrust_to_weight": round(max(0.2, math.hypot(ax, ay, az + _G0) / _G0), 3),
            "total_tilt_deg": round(math.hypot(pitch_deg, roll_deg), 2),
        }

    k_drag = 0.5 * rho_kg_m3 * max(0.005, drag_area_m2) / max(0.1, mass_kg)
    tx = ax + k_drag * spd * vx
    ty = ay + k_drag * spd * vy
    tz = max(1.0, az + _G0 + k_drag * spd * vz)

    # Heading-aligned body components (forward along velocity heading, left-right perpendicular)
    t_fwd = cos_y * tx + sin_y * ty
    t_lat = -sin_y * tx + cos_y * ty
    pitch_deg = max(-65.0, min(45.0, -math.degrees(math.atan2(t_fwd, tz))))
    roll_deg = max(-65.0, min(65.0, math.degrees(math.atan2(t_lat, tz))))
    t_mag = math.sqrt(tx * tx + ty * ty + tz * tz)
    tilt_deg = math.degrees(math.acos(max(-1.0, min(1.0, tz / max(1e-6, t_mag)))))

    return {
        "pitch_deg": round(pitch_deg, 2),
        "roll_deg": round(roll_deg, 2),
        "yaw_deg": round(math.degrees(yaw_rad), 2),
        "thrust_to_weight": round(t_mag / _G0, 3),
        "total_tilt_deg": round(tilt_deg, 2),
    }


def evaluate_smart_optic_rifle_engagement(
    slant_range_m: float,
    drone_model: str = "fpv_7in_18cm_pg7m",
    caliber: str = "5.56x45mm",
    burst_rounds: int = 3,
    gate_tolerance_mrad: float = 1.5,
    cyclic_dispersion_mrad: float = 1.2,
    drone_speed_mps: float = 25.0,
    crosswind_mps: float = 3.0,
    aspect_mode: str = "head_on_frontal",
) -> dict[str, Any]:
    """Physics-based SMASH-style smart-optic rifle engagement against small UAS."""
    cal_key = str(caliber) if str(caliber) in _SMART_OPTIC_CALIBERS else "5.56x45mm"
    cal = _SMART_OPTIC_CALIBERS[cal_key]
    _, spec, _ = _resolve_drone_spec_and_meta(drone_model)
    r_m = max(5.0, float(slant_range_m))

    tof_s, v_imp = exact_quadratic_drag_tof_and_velocity(
        r_m, cal["v0_mps"], _drag_kappa_per_m(cal["mass_kg"], cal["diameter_m"], cal["cd"])
    )
    ke_j = 0.5 * cal["mass_kg"] * v_imp * v_imp
    e_req = float(spec.get("lethal_energy_core_j", 18.0))
    p_lethal_given_hit = 0.96 if ke_j >= e_req else max(0.05, ke_j / max(1.0, e_req))

    geom = compute_drone_projected_geometry(spec, aspect_mode=aspect_mode)
    area_m2 = max(0.008, float(geom.get("presented_area_cm2", 220.0)) * 1e-4)
    r_eff_tgt = math.sqrt(area_m2 / math.pi)

    sigma_lead = (0.012 * float(drone_speed_mps) * tof_s) + (0.08 * abs(float(crosswind_mps)) * tof_s)
    sigma_ang = math.hypot(float(gate_tolerance_mrad) * 1e-3, float(cyclic_dispersion_mrad) * 1e-3) * r_m
    sigma_tot = max(0.02, math.hypot(sigma_ang, sigma_lead))

    p_hit_1 = 1.0 - math.exp(-(r_eff_tgt ** 2) / (2.0 * sigma_tot * sigma_tot))
    p_kill_1 = max(0.0, min(0.99, p_hit_1 * p_lethal_given_hit))
    n_rds = max(1, int(burst_rounds))
    pk = 1.0 - (1.0 - p_kill_1) ** n_rds
    cost = n_rds * cal["unit_cost_usd"]

    return {
        "effector": f"Smart-Optic Rifle ({cal_key})",
        "slant_range_m": round(r_m, 1),
        "pk": round(pk, 4),
        "single_round_pk": round(p_kill_1, 4),
        "tof_s": round(tof_s, 4),
        "impact_velocity_mps": round(v_imp, 1),
        "impact_energy_j": round(ke_j, 1),
        "sigma_miss_m": round(sigma_tot, 3),
        "cost_per_engagement_usd": round(cost, 2),
    }


def evaluate_programmable_airburst_engagement(
    slant_range_m: float,
    drone_model: str = "fpv_7in_18cm_pg7m",
    caliber: str = "30mm_ahead",
    rounds_in_burst: int = 3,
    fuze_jitter_ms: float = 0.65,
    standoff_m: float = 12.0,
    aspect_mode: str = "head_on_frontal",
) -> dict[str, Any]:
    """Physics-based 30mm AHEAD / 40mm programmable airburst tungsten sub-projectile cone model."""
    cal_key = str(caliber) if str(caliber) in _AIRBURST_CALIBERS else "30mm_ahead"
    cal = _AIRBURST_CALIBERS[cal_key]
    _, spec, _ = _resolve_drone_spec_and_meta(drone_model)
    r_m = max(10.0, float(slant_range_m))

    kappa_shell = _drag_kappa_per_m(0.26, 0.030, 0.28)
    kappa_sub = _drag_kappa_per_m(cal["sub_mass_kg"], cal["sub_diam_m"], cal["cd"])
    tof_s, v_burst = exact_quadratic_drag_tof_and_velocity(
        max(5.0, r_m - standoff_m), cal["v0_mps"], kappa_shell
    )
    _, v_sub_imp = exact_quadratic_drag_tof_and_velocity(
        max(2.0, standoff_m), v_burst, kappa_sub
    )
    ke_sub = 0.5 * cal["sub_mass_kg"] * v_sub_imp * v_sub_imp
    e_rot = float(spec.get("lethal_energy_rotor_j", 8.0))
    p_leth = 1.0 if ke_sub >= e_rot else max(0.05, (ke_sub / max(1.0, e_rot)) ** 1.5)

    # Axial timing jitter shifts actual detonation standoff
    sigma_x_m = v_burst * (max(0.05, float(fuze_jitter_ms)) * 1e-3)
    tan_half = math.tan(math.radians(cal["cone_half_deg"]))
    s_eff = max(2.0, float(standoff_m))
    # Integrate expected hit probability over axial burst jitter offsets (-2 sigma .. +2 sigma)
    geom = compute_drone_projected_geometry(spec, aspect_mode=aspect_mode)
    area_m2 = max(0.012, float(geom.get("presented_area_cm2", 220.0)) * 1e-4)

    offsets = np.linspace(-2.0 * sigma_x_m, 2.0 * sigma_x_m, 7)
    weights = np.exp(-0.5 * (offsets / max(0.1, sigma_x_m)) ** 2)
    weights /= np.sum(weights)

    p_kill_1 = 0.0
    for off, w in zip(offsets, weights):
        s_act = float(standoff_m) + float(off)
        if s_act <= 0.2:
            continue  # Passed target before detonation
        r_cone = s_act * tan_half
        cone_area = math.pi * r_cone * r_cone
        lambda_hits = cal["n_sub"] * (area_m2 / max(0.05, cone_area)) * p_leth
        # Slight angular centering loss at extreme dispersion
        p_kill_1 += float(w) * (1.0 - math.exp(-lambda_hits))

    n_rds = max(1, int(rounds_in_burst))
    pk = 1.0 - (1.0 - max(0.0, min(0.995, p_kill_1))) ** n_rds
    cost = n_rds * cal["unit_cost_usd"]

    return {
        "effector": f"Airburst ({cal_key})",
        "slant_range_m": round(r_m, 1),
        "pk": round(pk, 4),
        "single_round_pk": round(p_kill_1, 4),
        "tof_s": round(tof_s, 4),
        "axial_jitter_sigma_m": round(sigma_x_m, 3),
        "subprojectile_ke_j": round(ke_sub, 1),
        "cone_radius_m": round(s_eff * tan_half, 2),
        "cost_per_engagement_usd": round(cost, 2),
    }


def evaluate_interceptor_drone_pn_engagement(
    slant_range_m: float,
    drone_model: str = "fpv_7in_18cm_pg7m",
    target_speed_mps: float = 28.0,
    target_maneuver_g: float = 2.0,
    interceptor_speed_mps: float = 55.0,
    interceptor_max_g: float = 6.0,
    nav_gain_n: float = 4.0,
    sensor_latency_s: float = 0.08,
    battery_endurance_s: float = 180.0,
    proximity_lethal_radius_m: float = 0.85,
    unit_cost_usd: float = 650.0,
) -> dict[str, Any]:
    """3D Proportional Navigation (PN) pursuit kinematics for kinetic interceptor drones."""
    r0 = max(15.0, float(slant_range_m))
    v_tgt = max(1.0, float(target_speed_mps))
    v_int = max(5.0, float(interceptor_speed_mps))
    a_max = max(0.5, float(interceptor_max_g)) * _G0
    a_tgt_amp = max(0.0, float(target_maneuver_g)) * _G0

    dt = 0.02
    t = 0.0
    p_t = np.array([r0, 0.0, 30.0], dtype=float)
    v_t = np.array([-v_tgt, 0.0, 0.0], dtype=float)
    p_i = np.array([0.0, 0.0, 20.0], dtype=float)
    u0 = (p_t - p_i) / max(1e-6, float(np.linalg.norm(p_t - p_i)))
    v_i = u0 * v_int

    min_miss = float(np.linalg.norm(p_t - p_i))
    t_cpa = 0.0
    r_cpa = float(np.linalg.norm(p_t))
    peak_g = 0.0
    delay_steps = max(0, int(round(float(sensor_latency_s) / dt)))
    a_queue: list[np.ndarray] = [np.zeros(3, dtype=float) for _ in range(max(1, delay_steps + 1))]

    max_t = min(float(battery_endurance_s), max(15.0, 2.5 * r0 / max(1.0, v_int)))
    n_steps = int(max_t / dt)
    for _ in range(n_steps):
        r_vec = p_t - p_i
        dist = float(np.linalg.norm(r_vec))
        v_rel = v_t - v_i
        if dist < min_miss:
            min_miss = dist
            t_cpa = t
            r_cpa = float(np.linalg.norm(p_t))
        if dist < max(0.25, proximity_lethal_radius_m) or (t > 0.2 and float(np.dot(r_vec, v_rel)) > 0.0 and dist > min_miss + 0.5):
            break

        # Target sinusoidal lateral weave
        a_t = np.array([0.0, a_tgt_amp * math.sin(2.5 * t), 0.25 * a_tgt_amp * math.cos(2.0 * t)], dtype=float)
        # PN acceleration command: a_cmd = N * V_c * (omega_los x u_r)
        omega_los = np.cross(r_vec, v_rel) / max(1e-4, dist * dist)
        v_c = max(1.0, -float(np.dot(r_vec, v_rel)) / max(1e-4, dist))
        u_r = r_vec / max(1e-4, dist)
        a_cmd = float(nav_gain_n) * v_c * np.cross(omega_los, u_r)
        cmd_mag = float(np.linalg.norm(a_cmd))
        peak_g = max(peak_g, cmd_mag / _G0)
        if cmd_mag > a_max:
            a_cmd = a_cmd * (a_max / cmd_mag)

        a_queue.append(a_cmd)
        a_applied = a_queue.pop(0)

        v_t = v_t + a_t * dt
        v_t = v_t * (v_tgt / max(1e-4, float(np.linalg.norm(v_t))))
        p_t = p_t + v_t * dt

        v_i = v_i + a_applied * dt
        v_i = v_i * (v_int / max(1e-4, float(np.linalg.norm(v_i))))
        p_i = p_i + v_i * dt
        t += dt

    within_endurance = t_cpa <= float(battery_endurance_s)
    speed_ratio = v_int / max(1.0, v_tgt)
    if not within_endurance:
        pk = 0.0
    else:
        r_l = max(0.25, float(proximity_lethal_radius_m))
        pk = math.exp(-0.5 * (max(0.0, min_miss - 0.3 * r_l) / r_l) ** 2)
        if speed_ratio < 1.15:
            pk *= max(0.1, speed_ratio / 1.15)
        pk = max(0.0, min(0.95, pk))

    return {
        "effector": "Kinetic Interceptor Drone (PN)",
        "slant_range_m": round(r0, 1),
        "pk": round(pk, 4),
        "miss_distance_m": round(min_miss, 3),
        "intercept_time_s": round(t_cpa, 2),
        "intercept_range_m": round(r_cpa, 1),
        "peak_commanded_g": round(peak_g, 2),
        "speed_ratio": round(speed_ratio, 2),
        "within_endurance": bool(within_endurance),
        "cost_per_engagement_usd": round(float(unit_cost_usd), 2),
    }


def evaluate_hel_dwell_engagement(
    slant_range_m: float,
    drone_model: str = "fpv_7in_18cm_pg7m",
    laser_power_kw: float = 15.0,
    beam_quality_m2: float = 1.8,
    aperture_diam_m: float = 0.15,
    wavelength_um: float = 1.064,
    jitter_urad: float = 12.0,
    weather: str = "clear_day",
    drone_speed_mps: float = 25.0,
    min_safe_range_m: float = 20.0,
    cn2_m23: float | None = None,
    crosswind_mps: float = 3.0,
) -> dict[str, Any]:
    """High-Energy Laser (HEL) Beer-Lambert, Fried turbulence (SE-12), Rytov scintillation (SE-13) & thermal blooming (SE-14)."""
    from ammo_mc.equations_library import (
        se_12_fried_coherence_turbulent_spread,
        se_13_rytov_scintillation_variance,
        se_14_thermal_blooming_strehl,
    )

    _, spec, _ = _resolve_drone_spec_and_meta(drone_model)
    r_m = max(10.0, float(slant_range_m))
    wx = str(weather)
    ext_km = _HEL_EXTINCTION_PER_KM.get(wx, 0.12)
    cn2 = float(cn2_m23) if cn2_m23 is not None else _HEL_CN2_DEFAULT.get(wx, 1.5e-14)
    alpha_abs = _HEL_ABS_PER_KM.get(wx, 0.03)
    trans = math.exp(-ext_km * (r_m / 1000.0))

    turb = se_12_fried_coherence_turbulent_spread(
        range_m=r_m,
        cn2_m23=cn2,
        wavelength_um=float(wavelength_um),
        aperture_m=float(aperture_diam_m),
        beam_quality_m2=float(beam_quality_m2),
    )
    scint = se_13_rytov_scintillation_variance(
        range_m=r_m,
        cn2_m23=cn2,
        wavelength_um=float(wavelength_um),
    )
    bloom = se_14_thermal_blooming_strehl(
        power_kw=float(laser_power_kw),
        range_m=r_m,
        alpha_abs_per_km=alpha_abs,
        crosswind_mps=float(crosswind_mps),
        aperture_m=float(aperture_diam_m),
        wavelength_um=float(wavelength_um),
    )

    w_turb_eff_m = float(turb["w_eff_cm"]) * 0.01
    w_jit = float(jitter_urad) * 1e-6 * r_m
    spot_r_m = max(0.004, math.hypot(w_turb_eff_m, w_jit) * float(bloom["beam_spread_mult"]))
    spot_area_cm2 = math.pi * (spot_r_m * 100.0) ** 2

    p_target_w = float(laser_power_kw) * 1000.0 * trans * 0.85 * float(scint["fade_factor"])
    irradiance_w_cm2 = p_target_w / max(0.5, spot_area_cm2)

    shell_mat = str(spec.get("shell_material", "CFRP")).upper()
    thk_mm = float(spec.get("shell_thickness_mm", 3.0))
    if "PC" in shell_mat or "ABS" in shell_mat:
        fluence_j_cm2 = 250.0 * (thk_mm / 2.5)
    elif "CFRP" in shell_mat:
        fluence_j_cm2 = 850.0 * (thk_mm / 3.0)
    else:
        fluence_j_cm2 = 1400.0 * (thk_mm / 3.0)

    req_dwell_s = fluence_j_cm2 / max(1e-3, irradiance_w_cm2)
    avail_window_s = max(0.1, (r_m - float(min_safe_range_m)) / max(1.0, float(drone_speed_mps)))
    ratio = avail_window_s / max(0.05, req_dwell_s)
    pk = 0.0 if r_m < min_safe_range_m else float(max(0.0, min(0.95, 0.95 / (1.0 + math.exp(-3.2 * (ratio - 1.0))))))

    return {
        "effector": f"{laser_power_kw:.0f} kW Tactical Laser (HEL)",
        "slant_range_m": round(r_m, 1),
        "pk": round(pk, 4),
        "transmission": round(trans, 4),
        "spot_radius_cm": round(spot_r_m * 100.0, 2),
        "irradiance_w_cm2": round(irradiance_w_cm2, 1),
        "required_dwell_s": round(req_dwell_s, 2),
        "available_window_s": round(avail_window_s, 2),
        "fried_r0_cm": round(float(turb["fried_r0_cm"]), 2),
        "rytov_variance": round(float(scint["rytov_variance"]), 4),
        "blooming_strehl": round(float(bloom["blooming_strehl"]), 4),
        "turbulence_cn2": cn2,
        "cost_per_engagement_usd": 2.50,
    }


def evaluate_hpm_effector_engagement(
    slant_range_m: float,
    drone_model: str = "fpv_7in_18cm_pg7m",
    erp_gw: float = 25.0,
    n_pulses: int = 20,
    hardened_avionics: bool = False,
    weather: str = "clear_day",
    atm_loss_db_km: float | None = None,
) -> dict[str, Any]:
    """High-Power Microwave (HPM) effector (SE-15 + SE-16) effective against RF-silent & fog threats."""
    from ammo_mc.equations_library import (
        se_15_hpm_far_field_strength,
        se_16_hpm_multipulse_upset_pk,
    )

    _, _spec, _meta = _resolve_drone_spec_and_meta(drone_model)
    r_m = max(10.0, float(slant_range_m))
    loss_db = float(atm_loss_db_km) if atm_loss_db_km is not None else (0.18 if str(weather) == "heavy_fog_rain" else 0.05)
    fld = se_15_hpm_far_field_strength(erp_gw=float(erp_gw), range_m=r_m, atm_loss_db_km=loss_db)
    e50 = 12.0 if hardened_avionics else 3.5
    ups = se_16_hpm_multipulse_upset_pk(
        e_field_kv_m=float(fld["e_field_kv_per_m"]),
        e50_kv_m=e50,
        n_pulses=int(n_pulses),
    )
    return {
        "effector": "High-Power Microwave (HPM)",
        "slant_range_m": round(r_m, 1),
        "pk": round(float(ups["upset_prob"]), 4),
        "e_field_kv_per_m": round(float(fld["e_field_kv_per_m"]), 3),
        "power_density_w_m2": round(float(fld["power_density_w_m2"]), 1),
        "margin_db": round(float(ups["margin_db"]), 2),
        "e50_kv_m": e50,
        "all_weather_capable": True,
        "cost_per_engagement_usd": 1.20,
    }


def evaluate_drone_acoustic_signature(
    drone_model: str = "fpv_7in_18cm_pg7m",
    range_m: float = 150.0,
    ambient_floor_db: float = 45.0,
) -> dict[str, Any]:
    """Compute multirotor momentum-theory hover power & acoustic detection range (CU-15)."""
    from ammo_mc.equations_library import cu_15_multirotor_power_and_acoustic_spl

    key, spec, meta = _resolve_drone_spec_and_meta(drone_model)
    n_rotors = max(1, len(spec.get("rotors") or [])) if spec.get("rotors") else 4
    r_rot = float(spec.get("rotor_radius_m", 0.089))
    ac = cu_15_multirotor_power_and_acoustic_spl(
        mass_kg=float(meta["mass_kg"]),
        n_rotors=n_rotors,
        rotor_radius_m=r_rot,
        range_m=float(range_m),
        ambient_floor_db=float(ambient_floor_db),
    )
    return {
        "drone_model": key,
        "n_rotors": n_rotors,
        "hover_power_w": round(float(ac["hover_power_w"]), 1),
        "induced_vel_mps": round(float(ac["induced_vel_mps"]), 2),
        "spl_1m_db": round(float(ac["spl_1m_db"]), 1),
        "spl_at_range_db": round(float(ac["spl_at_range_db"]), 1),
        "acoustic_detect_range_m": round(float(ac["acoustic_detect_range_m"]), 1),
    }


def evaluate_ew_jammer_link_budget(
    slant_range_m: float,
    jammer_erp_w: float = 50.0,
    controller_erp_w: float = 1.0,
    controller_range_m: float = 1500.0,
    fhss_processing_gain_db: float = 12.0,
    required_js_db: float = 6.0,
    guidance_mode: str = "rf_piloted",
    weather: str = "clear_day",
) -> dict[str, Any]:
    """Friis Jammer-to-Signal (J/S) RF link budget with fiber-optic & AI-optical immunity."""
    r_j = max(5.0, float(slant_range_m))
    r_c = max(10.0, float(controller_range_m))
    g_mode = str(guidance_mode or "rf_piloted").strip().lower()
    wx_fac = 0.95 if str(weather) == "heavy_fog_rain" else 1.0
    js_db = (
        10.0 * math.log10(max(0.1, float(jammer_erp_w) * wx_fac) / max(0.01, float(controller_erp_w)))
        + 20.0 * math.log10(r_c / r_j)
        - float(fhss_processing_gain_db)
    )
    margin_db = js_db - float(required_js_db)

    if g_mode in ("fiber_optic", "terminal_ai_optical"):
        pk = 0.0
        immune_reason = "fiber_optic_tether" if g_mode == "fiber_optic" else "terminal_ai_optical_autonomous"
    else:
        pk = float(max(0.0, min(0.92, 0.92 / (1.0 + math.exp(-0.55 * margin_db)))))
        immune_reason = "none"

    return {
        "effector": "RF / GNSS EW Jammer",
        "slant_range_m": round(r_j, 1),
        "pk": round(pk, 4),
        "js_ratio_db": round(js_db, 2),
        "margin_db": round(margin_db, 2),
        "immune_reason": immune_reason,
        "cost_per_engagement_usd": 0.05,
    }


from functools import lru_cache


@lru_cache(maxsize=256)
def _cached_interceptor_drone_pk_cost(r_m: float, key: str, spd: float) -> tuple[float, float]:
    res = evaluate_interceptor_drone_pn_engagement(r_m, key, target_speed_mps=spd)
    return float(res["pk"]), float(res["cost_per_engagement_usd"])


@lru_cache(maxsize=256)
def _cached_dead_drone_carry(
    intercept_range_m: float,
    intercept_altitude_m: float,
    approach_speed_mps: float,
    dive_angle_deg: float,
    drone_model: str,
    asset_radius_m: float,
) -> dict[str, Any]:
    return evaluate_dead_drone_carry(
        intercept_range_m=intercept_range_m,
        intercept_altitude_m=intercept_altitude_m,
        approach_speed_mps=approach_speed_mps,
        dive_angle_deg=dive_angle_deg,
        drone_model=drone_model,
        asset_radius_m=asset_radius_m,
    )


def compare_cuas_effector_suite(
    drone_model: str = "fpv_7in_18cm_pg7m",
    guidance_mode: str | None = None,
    weather: str = "clear_day",
    drone_speed_mps: float | None = None,
    ranges_m: tuple[float, ...] | list[float] = (20.0, 40.0, 70.0, 150.0, 350.0, 700.0),
    dive_angle_deg: float = 20.0,
    asset_radius_m: float = 5.0,
) -> dict[str, Any]:
    """Compare all 7 physics-backed C-UAS effectors across slant range & safe intercept corridor."""
    key, spec, meta = _resolve_drone_spec_and_meta(drone_model)
    g_mode = str(guidance_mode if guidance_mode else meta["guidance_mode"])
    spd = float(drone_speed_mps if drone_speed_mps is not None else meta["max_speed_mps"])
    threat_cost = float(meta["unit_cost_usd"])
    r_list = [float(r) for r in ranges_m]

    carry = _cached_dead_drone_carry(40.0, 22.0, spd, float(dive_angle_deg), key, float(asset_radius_m))
    r_min_safe = float(carry["min_safe_intercept_range_m"])

    sg_presets = get_shotgun_presets()
    sg = sg_presets.get("12G_NO4_BUCK_C_UAS", next(iter(sg_presets.values())))
    geom = compute_drone_projected_geometry(spec, aspect_mode="head_on_frontal")

    def _sg_pk(r_m: float) -> tuple[float, float]:
        if r_m > 95.0:
            return 0.0, 3.0
        p_1 = _estimate_burst_pk_analytics(
            slant_range_m=r_m,
            barrels_fired=2,
            pellets_per_shot=int(sg["pellets_per_shot"]),
            pellet_diameter_mm=float(sg["pellet_diameter_mm"]),
            pellet_mass_g=float(sg["pellet_mass_g"]),
            v0_mps=float(sg["v0_mps"]),
            choke_name="Modified",
            drone_spec=spec,
            base_cd=float(sg.get("effective_cd", 0.46)),
            aspect_mode="head_on_frontal",
            aspect_geom=geom,
        )
        return max(0.0, min(0.99, float(p_1))), 2.0 * float(sg.get("unit_price_eur", 1.5)) * 1.08

    effector_defs = [
        ("12G Multi-Shotgun Array", _sg_pk),
        (
            "Smart-Optic Rifle (5.56mm)",
            lambda r: (
                (res := evaluate_smart_optic_rifle_engagement(r, key, "5.56x45mm", drone_speed_mps=spd))["pk"],
                res["cost_per_engagement_usd"],
            ),
        ),
        (
            "30mm AHEAD Airburst",
            lambda r: (
                (res := evaluate_programmable_airburst_engagement(r, key, "30mm_ahead"))["pk"],
                res["cost_per_engagement_usd"],
            ),
        ),
        (
            "Kinetic Interceptor Drone",
            lambda r: _cached_interceptor_drone_pk_cost(float(r), key, spd),
        ),
        (
            "15 kW Tactical Laser (HEL)",
            lambda r: (
                (res := evaluate_hel_dwell_engagement(r, key, weather=weather, drone_speed_mps=spd, min_safe_range_m=r_min_safe))["pk"],
                res["cost_per_engagement_usd"],
            ),
        ),
        (
            "RF / GNSS EW Jammer",
            lambda r: (
                (res := evaluate_ew_jammer_link_budget(r, guidance_mode=g_mode, weather=weather))["pk"],
                res["cost_per_engagement_usd"],
            ),
        ),
        (
            "High-Power Microwave (HPM)",
            lambda r: (
                (res := evaluate_hpm_effector_engagement(r, key, weather=weather))["pk"],
                res["cost_per_engagement_usd"],
            ),
        ),
    ]

    summary_rows: list[dict[str, Any]] = []
    curves: dict[str, list[dict[str, float]]] = {}
    for name, fn in effector_defs:
        pts: list[dict[str, float]] = []
        r_max_eff = 0.0
        best_pk = 0.0
        best_cost = 0.0
        for r_m in r_list:
            pk, cost = fn(r_m)
            pts.append({"range_m": r_m, "pk": round(pk, 4), "cost_usd": round(cost, 2)})
            if pk >= 0.70:
                r_max_eff = max(r_max_eff, r_m)
            if pk > best_pk:
                best_pk = pk
                best_cost = cost
        curves[name] = pts
        safe_corr = max(0.0, r_max_eff - r_min_safe)
        cpk = (best_cost / best_pk) if best_pk >= 0.15 else float("inf")
        summary_rows.append(
            {
                "effector": name,
                "peak_pk_pct": round(best_pk * 100.0, 1),
                "min_safe_range_m": round(r_min_safe, 1),
                "r_max_eff_m": round(r_max_eff, 1),
                "safe_corridor_m": round(safe_corr, 1),
                "cost_per_shot_usd": round(best_cost, 2),
                "cost_per_kill_usd": round(cpk, 2) if math.isfinite(cpk) else None,
                "cost_asymmetry_ratio": round(cpk / max(1.0, threat_cost), 3) if math.isfinite(cpk) else None,
            }
        )

    summary_rows.sort(
        key=lambda row: (row["safe_corridor_m"] > 0.0, row["peak_pk_pct"], -(row["cost_per_kill_usd"] or 1e9)),
        reverse=True,
    )
    return {
        "drone_model": key,
        "drone_name": spec["name"],
        "guidance_mode": g_mode,
        "weather": weather,
        "drone_speed_mps": round(spd, 1),
        "threat_unit_cost_usd": threat_cost,
        "min_safe_intercept_range_m": round(r_min_safe, 1),
        "warhead_blast_safe_radius_m": carry["warhead_blast_safe_radius_m"],
        "ranges_m": r_list,
        "curves": curves,
        "summary_table": summary_rows,
        "best_effector": summary_rows[0]["effector"] if summary_rows else "",
    }


def simulate_convoy_otm_engagement_mc(
    vehicle_speed_mps: float = 15.0,
    road_surface: str = "gravel",
    attack_geometry: str = "head_on",
    drone_model: str = "fpv_7in_18cm_pg7m",
    drone_speed_mps: float = 30.0,
    engagement_range_m: float = 45.0,
    n_barrels: int = 6,
    ammunition_preset: str = "12G_NO4_BUCK_C_UAS",
    turret_max_elev_deg: float = 78.0,
    stabilized_gimbal: bool = True,
    n_trials: int = 40,
    seed: int = 42,
) -> dict[str, Any]:
    """Simulate moving-convoy / vehicle-mounted C-UAS engagement including zenith blind cone."""
    rng = np.random.default_rng(seed)
    key, spec, _ = _resolve_drone_spec_and_meta(drone_model)
    v_veh = max(0.0, float(vehicle_speed_mps))
    v_drn = max(1.0, float(drone_speed_mps))
    r_eng = max(10.0, float(engagement_range_m))

    carrier_map = {
        "paved": "static_fixed_mount" if v_veh < 1.0 else "ugv_gravel_15kph",
        "gravel": "ugv_gravel_15kph",
        "offroad": "tactical_4x4_offroad_40kph",
        "maritime": "maritime_sea_state_3",
    }
    carrier = carrier_map.get(str(road_surface).lower(), "tactical_4x4_offroad_40kph")
    gyro = "tactical_fog_gyro" if stabilized_gimbal else "standard_mems_gyro"
    otm = evaluate_otm_stabilization_degradation(
        turret_config={"n_barrels": int(n_barrels), "ammunition_preset": ammunition_preset},
        carrier_profile=carrier,
        gyro_grade=gyro,
        drone_model=key,
        ranges_m=[r_eng],
    )
    otm_jitter_mrad = float(otm.get("residual_los_jitter_mrad", 2.2))

    geom = str(attack_geometry).lower()
    if geom == "head_on":
        closing_v = v_drn + v_veh
        elev_deg = 22.0
        dive_deg = 18.0
    elif geom == "overtaking_rear":
        closing_v = max(1.0, v_drn - v_veh)
        elev_deg = 20.0
        dive_deg = 15.0
    elif geom == "top_attack_dive":
        closing_v = v_drn + 0.35 * v_veh
        elev_deg = 82.0
        dive_deg = 65.0
    else:  # flank_ambush
        closing_v = math.hypot(v_drn, v_veh)
        elev_deg = 26.0
        dive_deg = 20.0

    zenith_blind = elev_deg > float(turret_max_elev_deg)
    carry = evaluate_dead_drone_carry(
        intercept_range_m=r_eng,
        intercept_altitude_m=max(4.0, r_eng * math.sin(math.radians(elev_deg))),
        approach_speed_mps=closing_v,
        dive_angle_deg=dive_deg,
        drone_model=key,
    )
    r_min_safe = float(carry["min_safe_intercept_range_m"])
    time_window_s = max(0.0, (r_eng - r_min_safe) / max(1.0, closing_v))

    sg_presets = get_shotgun_presets()
    sg = sg_presets.get(ammunition_preset, sg_presets["12G_NO4_BUCK_C_UAS"])
    asp_geom = compute_drone_projected_geometry(spec, aspect_mode="head_on_frontal")
    base_pk = _estimate_burst_pk_analytics(
        slant_range_m=r_eng,
        barrels_fired=min(2, max(1, int(n_barrels))),
        pellets_per_shot=int(sg["pellets_per_shot"]),
        pellet_diameter_mm=float(sg["pellet_diameter_mm"]),
        pellet_mass_g=float(sg["pellet_mass_g"]),
        v0_mps=float(sg["v0_mps"]),
        choke_name="Modified",
        drone_spec=spec,
        base_cd=float(sg.get("effective_cd", 0.46)),
        aspect_mode="head_on_frontal",
        aspect_geom=asp_geom,
    )
    jitter_pen = math.exp(-0.08 * max(0.0, otm_jitter_mrad - 0.5))
    eff_pk_1 = 0.0 if zenith_blind else max(0.02, min(0.98, float(base_pk) * jitter_pen))
    salvos = max(1, min(4, int(time_window_s / 0.55) + 1))

    kills, survs = 0, 0
    for _ in range(max(10, int(n_trials))):
        killed = False
        for _s in range(salvos):
            if float(rng.random()) < eff_pk_1:
                killed = True
                break
        if killed:
            kills += 1
            if bool(carry["asset_survived"]) and not zenith_blind:
                survs += 1

    n_t = max(10, int(n_trials))
    return {
        "drone_model": key,
        "attack_geometry": geom,
        "vehicle_speed_mps": round(v_veh, 1),
        "closing_speed_mps": round(closing_v, 1),
        "engagement_elevation_deg": round(elev_deg, 1),
        "zenith_blind_risk": bool(zenith_blind),
        "otm_jitter_mrad": round(otm_jitter_mrad, 2),
        "min_safe_intercept_range_m": round(r_min_safe, 1),
        "time_window_s": round(time_window_s, 2),
        "salvos_available": salvos,
        "pk_pct": round(100.0 * kills / n_t, 1),
        "asset_survival_pct": round(100.0 * survs / n_t, 1),
    }


def export_cuas_mission_cot_xml(
    mission_card: dict[str, Any],
    origin_lat: float = 32.9000,
    origin_lon: float = -106.4000,
    stale_minutes: int = 30,
) -> str:
    """Export well-formed ATAK / WinTAK Cursor-on-Target (CoT) XML event bundle."""
    now = datetime.now(timezone.utc)
    stale = now + timedelta(minutes=max(1, int(stale_minutes)))
    t_str = now.strftime("%Y-%m-%dT%H:%M:%SZ")
    s_str = stale.strftime("%Y-%m-%dT%H:%M:%SZ")

    root = ET.Element("events")
    verdict = str(mission_card.get("readiness_verdict", "AMBER"))
    r_min = float(mission_card.get("min_safe_intercept_range_m", 25.0))
    r_max = float(mission_card.get("r_max_effective_m", 55.0))
    asset_lbl = str(mission_card.get("asset_type", "fixed_site")).replace("_", " ").title()
    drone_lbl = str(mission_card.get("drone_name", mission_card.get("drone_model", "UAS")))
    primary = str(mission_card.get("recommended_primary", "12G Multi-Shotgun Array"))

    def _add_event(uid: str, cot_type: str, callsign: str, remarks: str, radius_m: float = 0.0, color: str = "-16711936") -> None:
        ev = ET.SubElement(
            root,
            "event",
            version="2.0",
            uid=uid,
            type=cot_type,
            how="m-g",
            time=t_str,
            start=t_str,
            stale=s_str,
        )
        ET.SubElement(ev, "point", lat=f"{origin_lat:.6f}", lon=f"{origin_lon:.6f}", hae="0.0", ce="5.0", le="5.0")
        det = ET.SubElement(ev, "detail")
        ET.SubElement(det, "contact", callsign=callsign)
        ET.SubElement(det, "remarks").text = remarks
        if radius_m > 0.0:
            shape = ET.SubElement(det, "shape")
            ET.SubElement(shape, "ellipse", major=f"{radius_m:.1f}", minor=f"{radius_m:.1f}", angle="0")
            ET.SubElement(det, "strokeColor", value=color)

    _add_event("cuas-protected-asset", "a-f-G-U-C", f"ASSET ({asset_lbl})", f"Verdict: {verdict} | Threat: {drone_lbl}")
    _add_event("cuas-primary-effector", "a-f-G-E-W-G", f"C-UAS: {primary}", f"Primary={primary} | Corridor={r_min:.0f}-{r_max:.0f}m")
    _add_event("cuas-rmin-keepout", "u-d-c-c", "R_min,safe (Dead-Drone Cutoff)", f"Blast/carry keepout radius {r_min:.1f} m", r_min, "-65536")
    if r_max > r_min:
        _add_event("cuas-rmax-intercept", "u-d-c-c", "R_max,eff (Safe Corridor)", f"Effective intercept radius {r_max:.1f} m", r_max, "-16711936")
    _add_event("cuas-sdz-fallout", "u-d-c-c", "SDZ Fallout Envelope", "Elevated shotgun/airburst fallout danger radius ~280 m", 280.0, "-256")

    return ET.tostring(root, encoding="unicode", xml_declaration=True)


def build_drone_defense_mission_card(
    asset_type: str = "fixed_site",
    drone_model: str = "fpv_7in_18cm_pg7m",
    guidance_mode: str | None = None,
    attack_profile: str = "head_on_fast",
    weather: str = "clear_day",
    urban_collateral_limit: str = "suburban",
    vehicle_speed_mps: float = 0.0,
    threat_altitude_m: float = 30.0,
    turret_max_elev_deg: float = 78.0,
    origin_lat: float = 32.9000,
    origin_lon: float = -106.4000,
    include_cot_xml: bool = True,
    include_convoy_mc: bool = True,
) -> dict[str, Any]:
    """Build a 1-screen unified Drone Defense Mission Card with ATAK CoT XML export."""
    from ammo_mc.cuas_mission import evaluate_sensor_physics_diagnostics

    key, spec, meta = _resolve_drone_spec_and_meta(drone_model)
    g_mode = str(guidance_mode if guidance_mode else meta["guidance_mode"])
    spd = float(meta["max_speed_mps"])
    dive_deg = 60.0 if attack_profile == "steep_top_attack" else (12.0 if attack_profile == "noe_low_pop" else 22.0)
    eff_alt_m = 6.0 if attack_profile == "noe_low_pop" else float(threat_altitude_m)

    carry = _cached_dead_drone_carry(45.0, float(eff_alt_m), spd, float(dive_deg), key, 5.0)
    suite = compare_cuas_effector_suite(
        drone_model=key,
        guidance_mode=g_mode,
        weather=weather,
        drone_speed_mps=spd,
        dive_angle_deg=dive_deg,
    )
    zenith_blind_r = eff_alt_m / max(0.05, math.tan(math.radians(min(89.0, float(turret_max_elev_deg)))))
    acoustic_sig = evaluate_drone_acoustic_signature(key, range_m=150.0)
    hel_atm = evaluate_hel_dwell_engagement(
        slant_range_m=350.0,
        drone_model=key,
        weather=weather,
        drone_speed_mps=spd,
        min_safe_range_m=float(carry["min_safe_intercept_range_m"]),
    )
    geom = compute_drone_projected_geometry(spec, aspect_mode="head_on_frontal")
    sensor_phys = evaluate_sensor_physics_diagnostics(
        presented_area_cm2=float(geom.get("presented_area_cm2", 250.0)),
        weather=weather,
        approach_altitude_m=eff_alt_m,
        range_m=250.0,
        asset_type=asset_type,
    )

    convoy_res = None
    if include_convoy_mc and (str(asset_type).lower() == "moving_convoy" or float(vehicle_speed_mps) > 0.5):
        convoy_res = simulate_convoy_otm_engagement_mc(
            vehicle_speed_mps=max(10.0, float(vehicle_speed_mps)),
            attack_geometry="top_attack_dive" if attack_profile == "steep_top_attack" else "head_on",
            drone_model=key,
            drone_speed_mps=spd,
            engagement_range_m=max(40.0, float(carry["min_safe_intercept_range_m"]) + 10.0),
            turret_max_elev_deg=turret_max_elev_deg,
            n_trials=30,
        )

    rows = suite["summary_table"]
    primary = rows[0] if rows else {"effector": "12G Multi-Shotgun Array", "safe_corridor_m": 0.0, "peak_pk_pct": 0.0, "cost_per_kill_usd": None, "r_max_eff_m": 0.0}
    backup = rows[1] if len(rows) > 1 else primary

    safe_corridor = float(primary["safe_corridor_m"])
    if safe_corridor >= 100.0 and attack_profile != "steep_top_attack":
        verdict = "GREEN"
    elif safe_corridor >= 15.0 or float(primary["peak_pk_pct"]) >= 65.0:
        verdict = "AMBER"
    else:
        verdict = "RED"

    bottlenecks: list[str] = []
    actions: list[str] = []
    if g_mode in ("fiber_optic", "terminal_ai_optical"):
        bottlenecks.append("RF/EW jammer ineffective against non-RF guidance")
        actions.append("Rely on kinetic/HEL tier instead of RF jamming")
    if weather == "heavy_fog_rain":
        bottlenecks.append("Fog/rain sharply attenuates EO/IR and HEL laser")
        actions.append("Pair radar cueing with kinetic effectors (shotgun / 30mm ABM)")
    if attack_profile == "steep_top_attack":
        bottlenecks.append(f"Zenith blind cone radius {zenith_blind_r:.1f} m overhead")
        actions.append("Add offset overlapping turret >= 25 m away to cover zenith")
    if urban_collateral_limit == "dense_urban":
        bottlenecks.append("Strict urban collateral limit constrains elevated shotgun/30mm SDZ")
        actions.append("Prioritize interceptor drone / HEL / low-fallout tungsten shot")
    if safe_corridor <= 0.0:
        bottlenecks.append("Dead-drone carry/blast R_min,safe exceeds primary R_max,eff")
        actions.append("Push outer kinetic tier past R_min,safe to stop warhead debris")
    if not bottlenecks:
        bottlenecks.append("Balanced corridor across sensors, effectors, and safety")
        actions.append("Maintain layered radar + EO/IR cueing with automated lead")

    card: dict[str, Any] = {
        "asset_type": str(asset_type),
        "drone_model": key,
        "drone_name": spec["name"],
        "guidance_mode": g_mode,
        "attack_profile": str(attack_profile),
        "weather": str(weather),
        "urban_collateral_limit": str(urban_collateral_limit),
        "readiness_verdict": verdict,
        "min_safe_intercept_range_m": float(carry["min_safe_intercept_range_m"]),
        "warhead_blast_safe_radius_m": float(carry["warhead_blast_safe_radius_m"]),
        "r_max_effective_m": float(primary["r_max_eff_m"]),
        "safe_corridor_m": round(safe_corridor, 1),
        "zenith_blind_radius_m": round(zenith_blind_r, 1),
        "recommended_primary": primary["effector"],
        "recommended_backup": backup["effector"],
        "primary_cost_per_kill_usd": primary["cost_per_kill_usd"],
        "primary_cost_asymmetry": primary["cost_asymmetry_ratio"],
        "threat_unit_cost_usd": suite["threat_unit_cost_usd"],
        "limiting_bottleneck": bottlenecks[0],
        "recommended_actions": actions,
        "dead_drone_carry": carry,
        "effector_suite": suite,
        "convoy_otm": convoy_res,
        "acoustic_signature": acoustic_sig,
        "hel_atmosphere": {
            "fried_r0_cm": hel_atm["fried_r0_cm"],
            "rytov_variance": hel_atm["rytov_variance"],
            "blooming_strehl": hel_atm["blooming_strehl"],
            "turbulence_cn2": hel_atm["turbulence_cn2"],
            "transmission": hel_atm["transmission"],
        },
        "sensor_physics": sensor_phys,
    }
    card["cot_xml"] = export_cuas_mission_cot_xml(card, origin_lat=origin_lat, origin_lon=origin_lon) if include_cot_xml else ""
    return card
