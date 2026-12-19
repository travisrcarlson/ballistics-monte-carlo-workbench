"""Recorded Drone-Track CSV / MAVLink Replay & Closed-Loop C-UAS Engagement Engine.

Parses real radar, EO/IR, or GPS/MAVLink telemetry logs into East-North-Up (ENU) kinematics
(instantaneous speed, lateral G-load, crossing angular rate, and 3D presentation aspect),
then replays candidate calibrated multi-barrel shotgun turrets against the measured paths.
"""

from __future__ import annotations

import csv
import io
import math
from typing import Any

import numpy as np

from ammo_mc.aero_sphere import exact_quadratic_drag_tof_and_velocity
from ammo_mc.cuas_adversarial import normalize_blue_config
from ammo_mc.cuas_defense import CUAS_SENSOR_PRESETS, _trapezoidal_slew_time
from ammo_mc.cuas_mission import CUAS_AMMO_ECONOMICS_CATALOG, _resolve_shotgun_ammo
from ammo_mc.gis import EARTH_RADIUS_M
from ammo_mc.small_arms import (
    compute_drone_projected_geometry,
    get_choke_definitions,
    get_drone_target_specs,
)


def generate_sample_drone_track_csv(scenario: str = "evasive_fpv_dive", seed: int = 42) -> str:
    """Generate realistic synthetic recorded telemetry logs (`track_id,t_s,x_m,y_m,z_m,drone_model`)."""
    rng = np.random.default_rng(seed)
    rows: list[str] = ["track_id,t_s,x_m,y_m,z_m,drone_model"]

    def _emit_track(
        tid: str,
        model: str,
        az_deg: float,
        r_start: float,
        r_end: float,
        spd_mps: float,
        z_start: float,
        z_end: float,
        amp_lat: float,
        amp_vert: float,
        freq_hz: float,
        t_offset: float = 0.0,
        dt: float = 0.20,
        popup_t: float | None = None,
    ) -> None:
        dur = max(1.0, (r_start - r_end) / max(spd_mps, 2.0))
        n_pts = int(round(dur / dt)) + 1
        az_r = math.radians(az_deg)
        ux, uy = math.cos(az_r), math.sin(az_r)
        lx, ly = -uy, ux
        phase = float(rng.uniform(0.0, math.pi))
        for k in range(n_pts):
            t_loc = k * dt
            frac = min(1.0, t_loc / dur)
            r_nom = r_start - (r_start - r_end) * frac
            w_lat = amp_lat * math.sin(2.0 * math.pi * freq_hz * t_loc + phase)
            w_vert = amp_vert * math.cos(2.0 * math.pi * freq_hz * 1.2 * t_loc)
            if popup_t is not None and t_loc > popup_t:
                w_vert += 8.0 * math.sin(min(1.0, (t_loc - popup_t) / 1.1) * math.pi * 0.5)
            x = r_nom * ux + w_lat * lx + float(rng.normal(0.0, 0.12))
            y = r_nom * uy + w_lat * ly + float(rng.normal(0.0, 0.12))
            z = max(2.5, z_start + (z_end - z_start) * frac + w_vert + float(rng.normal(0.0, 0.08)))
            rows.append(f"{tid},{t_offset + t_loc:.2f},{x:.3f},{y:.3f},{z:.3f},{model}")

    sc = str(scenario).strip().lower()
    if sc == "multi_drone_pincer":
        _emit_track("FPV-North", "fpv_quad_small", 42.0, 115.0, 9.0, 29.0, 28.0, 12.0, 4.5, 2.2, 0.55, t_offset=0.0)
        _emit_track("Quad-East", "commercial_quad_medium", 118.0, 125.0, 10.0, 23.0, 32.0, 14.0, 3.2, 1.5, 0.42, t_offset=0.6)
        _emit_track("Wing-West", "fixed_wing_loitering", 235.0, 140.0, 11.0, 34.0, 42.0, 16.0, 2.8, 3.0, 0.35, t_offset=1.0)
    elif sc == "low_altitude_terrain_pop":
        _emit_track("Ridge-FPV-1", "fpv_quad_small", 55.0, 110.0, 10.0, 27.0, 5.5, 22.0, 3.0, 1.0, 0.45, popup_t=2.0)
        _emit_track("Ridge-FPV-2", "fpv_quad_small", 68.0, 122.0, 10.0, 28.0, 6.0, 24.0, 3.8, 1.4, 0.50, t_offset=1.1, popup_t=2.1)
    else:
        _emit_track("Evasive-FPV-01", "fpv_quad_small", 35.0, 118.0, 9.0, 28.0, 34.0, 11.0, 5.8, 3.2, 0.62, popup_t=2.4)

    return "\n".join(rows) + "\n"


def _classify_aspect_from_vel(pos: np.ndarray, vel: np.ndarray) -> str:
    spd = float(np.linalg.norm(vel))
    r_mag = float(np.linalg.norm(pos))
    if spd < 1e-3 or r_mag < 1e-3:
        return "head_on_frontal"
    # Vector from drone to turret vs drone velocity vector
    u_to_turret = -pos / r_mag
    u_vel = vel / spd
    cos_head = float(np.clip(np.dot(u_vel, u_to_turret), -1.0, 1.0))
    elev_deg = math.degrees(math.asin(float(np.clip(pos[2] / r_mag, -1.0, 1.0))))
    if abs(elev_deg) > 62.0:
        return "planform_top"
    if cos_head > 0.78:
        return "head_on_frontal"
    if cos_head > 0.35:
        return "oblique_quartering"
    return "flank_side"


def parse_drone_track_csv(
    csv_text: str,
    origin_lat: float | None = None,
    origin_lon: float | None = None,
    turret_alt_m: float = 0.0,
) -> dict[str, Any]:
    """Parse local ENU or GPS/MAVLink drone telemetry CSV into sorted multi-track kinematics."""
    reader = csv.DictReader(io.StringIO(csv_text.strip()))
    if not reader.fieldnames:
        raise ValueError("Track CSV has no header row.")
    fmap = {f.strip().lower(): f for f in reader.fieldnames}

    t_col = next((fmap[c] for c in ("t_s", "time_s", "timestamp", "time") if c in fmap), None)
    if t_col is None:
        raise ValueError("Track CSV requires a time column (`t_s`, `time_s`, or `timestamp`).")

    id_col = next((fmap[c] for c in ("track_id", "drone_id", "id", "target_id") if c in fmap), None)
    mod_col = next((fmap[c] for c in ("drone_model", "model", "airframe") if c in fmap), None)

    x_col = next((fmap[c] for c in ("x_m", "east_m", "x") if c in fmap), None)
    y_col = next((fmap[c] for c in ("y_m", "north_m", "y") if c in fmap), None)
    z_col = next((fmap[c] for c in ("z_m", "alt_m", "altitude_m", "z") if c in fmap), None)

    lat_col = next((fmap[c] for c in ("lat_deg", "lat", "latitude") if c in fmap), None)
    lon_col = next((fmap[c] for c in ("lon_deg", "lon", "longitude") if c in fmap), None)

    is_gps = (x_col is None or y_col is None) and (lat_col is not None and lon_col is not None)
    if (x_col is None or y_col is None) and not is_gps:
        raise ValueError(
            "Track CSV requires local (`x_m`, `y_m`, `z_m`) or GPS (`lat`/`lat_deg`, `lon`/`lon_deg`, `alt_m`) columns."
        )

    raw_rows = list(reader)
    if len(raw_rows) < 2:
        raise ValueError("Track CSV requires at least 2 telemetry samples.")

    grouped_raw: dict[str, list[tuple[float, float, float, float, str]]] = {}
    if is_gps:
        lats: list[float] = []
        lons: list[float] = []
        for row in raw_rows:
            try:
                lats.append(float(row[lat_col]))  # type: ignore[index]
                lons.append(float(row[lon_col]))  # type: ignore[index]
            except (TypeError, ValueError):
                continue
        if not lats:
            raise ValueError("No valid GPS latitude/longitude rows parsed.")
        lat0 = float(origin_lat) if origin_lat is not None else float(lats[-1])
        lon0 = float(origin_lon) if origin_lon is not None else float(lons[-1])
        cos_lat = max(0.05, math.cos(math.radians(lat0)))
        for row in raw_rows:
            try:
                tv = float(row[t_col])
                lat_v = float(row[lat_col])  # type: ignore[index]
                lon_v = float(row[lon_col])  # type: ignore[index]
                alt_v = float(row[z_col]) - float(turret_alt_m) if z_col else 20.0
                xm = math.radians(lon_v - lon0) * EARTH_RADIUS_M * cos_lat
                ym = math.radians(lat_v - lat0) * EARTH_RADIUS_M
                tid = str(row[id_col]).strip() if (id_col and str(row[id_col]).strip()) else "Track-1"
                dmod = str(row[mod_col]).strip() if (mod_col and str(row[mod_col]).strip()) else "fpv_quad_small"
                if all(math.isfinite(v) for v in (tv, xm, ym, alt_v)):
                    grouped_raw.setdefault(tid, []).append((tv, xm, ym, alt_v, dmod))
            except (TypeError, ValueError):
                continue
    else:
        for row in raw_rows:
            try:
                tv = float(row[t_col])
                xm = float(row[x_col])  # type: ignore[index]
                ym = float(row[y_col])  # type: ignore[index]
                zm = float(row[z_col]) - float(turret_alt_m) if z_col else 20.0
                tid = str(row[id_col]).strip() if (id_col and str(row[id_col]).strip()) else "Track-1"
                dmod = str(row[mod_col]).strip() if (mod_col and str(row[mod_col]).strip()) else "fpv_quad_small"
                if all(math.isfinite(v) for v in (tv, xm, ym, zm)):
                    grouped_raw.setdefault(tid, []).append((tv, xm, ym, zm, dmod))
            except (TypeError, ValueError):
                continue

    if not grouped_raw:
        raise ValueError("No valid finite trajectory points found in CSV.")

    tracks: dict[str, dict[str, Any]] = {}
    min_t_global = float("inf")
    max_t_global = float("-inf")
    for tid, pts in grouped_raw.items():
        pts.sort(key=lambda item: item[0])
        if len(pts) < 2:
            continue
        ts = np.array([p[0] for p in pts], dtype=np.float64)
        pos = np.array([[p[1], p[2], p[3]] for p in pts], dtype=np.float64)
        min_t_global = min(min_t_global, float(ts[0]))
        max_t_global = max(max_t_global, float(ts[-1]))

        vel = np.zeros_like(pos)
        acc = np.zeros_like(pos)
        for j in range(3):
            vel[:, j] = np.gradient(pos[:, j], ts, edge_order=1)
            if len(ts) >= 3:
                acc[:, j] = np.gradient(vel[:, j], ts, edge_order=1)

        rngs = np.linalg.norm(pos, axis=1)
        spds = np.linalg.norm(vel, axis=1)
        azs = np.degrees(np.arctan2(pos[:, 1], pos[:, 0])) % 360.0
        horiz = np.hypot(pos[:, 0], pos[:, 1])
        els = np.degrees(np.arctan2(pos[:, 2], np.maximum(horiz, 1e-4)))

        lat_g = np.zeros(len(ts), dtype=np.float64)
        omega_deg_s = np.zeros(len(ts), dtype=np.float64)
        aspects: list[str] = []
        for k in range(len(ts)):
            aspects.append(_classify_aspect_from_vel(pos[k], vel[k]))
            v_k = vel[k]
            s_k = max(float(spds[k]), 1e-3)
            u_v = v_k / s_k
            a_k = acc[k]
            a_lat_vec = a_k - float(np.dot(a_k, u_v)) * u_v
            lat_g[k] = float(np.linalg.norm(a_lat_vec)) / 9.80665
            r_k = max(float(rngs[k]), 1.0)
            v_tang = float(np.linalg.norm(v_k - float(np.dot(v_k, pos[k] / r_k)) * (pos[k] / r_k)))
            omega_deg_s[k] = math.degrees(v_tang / r_k)

        tracks[tid] = {
            "track_id": tid,
            "drone_model": pts[0][4],
            "t_s": ts,
            "pos_m": pos,
            "vel_mps": vel,
            "acc_mps2": acc,
            "range_m": rngs,
            "speed_mps": spds,
            "az_deg": azs,
            "el_deg": els,
            "lat_g": lat_g,
            "omega_deg_s": omega_deg_s,
            "aspects": aspects,
        }

    if not tracks:
        raise ValueError("All parsed tracks contained fewer than 2 distinct samples.")

    return {
        "coord_mode": "gps_enu" if is_gps else "local_enu",
        "n_tracks": len(tracks),
        "t_min_s": round(min_t_global, 3),
        "t_max_s": round(max_t_global, 3),
        "tracks": tracks,
    }


def simulate_recorded_track_engagement_mc(
    csv_text_or_parsed: str | dict[str, Any],
    turret_config: dict[str, Any] | None = None,
    calibration_profile: dict[str, Any] | None = None,
    breach_radius_m: float = 12.0,
    n_mc_trials: int = 40,
    seed: int = 42,
    physics_fidelity: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Simulate a configured/calibrated C-UAS shotgun turret engaging recorded drone flight tracks."""
    parsed = (
        parse_drone_track_csv(csv_text_or_parsed)
        if isinstance(csv_text_or_parsed, str)
        else csv_text_or_parsed
    )
    blue_n = normalize_blue_config(turret_config or {})
    cal = dict(calibration_profile or {})
    pf = dict(physics_fidelity) if isinstance(physics_fidelity, dict) else (
        dict(cal["_physics_fidelity"]) if isinstance(cal.get("_physics_fidelity"), dict) else None
    )

    spread_factor = float(cal.get("spread_factor", 1.0))
    aim_bias_mrad = float(cal.get("aim_bias_mrad", 0.0))
    mv_scale = float(cal.get("mv_scale", 1.0))
    dv_dt = float(cal.get("dv_dt_mps_per_c", 0.72))
    ambient_temp_c = float(cal.get("ambient_temp_c", 21.1))
    mv_sd_mps = float(cal.get("mv_sd_mps", 0.0))

    choke_defs = get_choke_definitions()
    drone_specs = get_drone_target_specs()
    sensor = CUAS_SENSOR_PRESETS.get(blue_n["sensor_preset"], CUAS_SENSOR_PRESETS["Sensor_Fused_Radar_EOIR"])
    sigma_az_rad = float(sensor["sigma_az_mrad"]) / 1000.0
    t_lat = float(sensor["fcs_latency_ms"]) / 1000.0
    slew_rad_s = math.radians(blue_n["slew_rate_deg_s"])
    rho_air = 1.225

    def _ring_const(ammo_k: str, choke_k: str) -> dict[str, float]:
        _, a_spec = _resolve_shotgun_ammo(ammo_k)
        ec_spec = CUAS_AMMO_ECONOMICS_CATALOG.get(ammo_k, CUAS_AMMO_ECONOMICS_CATALOG["12G_NO4_BUCK_C_UAS"])
        d_m = float(a_spec["pellet_diameter_mm"]) / 1000.0
        m_kg = float(a_spec["pellet_mass_g"]) / 1000.0
        cd_v = float(a_spec.get("effective_cd", 0.47))
        area_p = math.pi * 0.25 * (d_m ** 2)
        c_inf = choke_defs.get(choke_k, choke_defs["Modified"])
        sigma_ref = 0.381 / math.sqrt(-2.0 * math.log(1.0 - float(c_inf["benchmark_40yd_30in_pct"])))
        return {
            "unit_cost_usd": float(ec_spec["unit_cost_usd"]),
            "pellets": float(a_spec["pellets_per_shot"]),
            "m_kg": m_kg,
            "v0": float(a_spec["v0_mps"]),
            "kappa": (rho_air * cd_v * area_p) / (2.0 * max(m_kg, 1e-6)),
            "theta_choke": sigma_ref / 36.58,
        }

    outer_r = _ring_const(blue_n["ammunition_preset"], blue_n["choke"])
    is_hybrid = bool(blue_n.get("hybrid_mode", False))
    inner_r = _ring_const(blue_n["inner_ammunition_preset"], blue_n["inner_choke"]) if is_hybrid else outer_r
    n_barrels = int(blue_n["n_barrels"])
    if is_hybrid:
        n_inner = max(1, min(n_barrels - 1, round(n_barrels * float(blue_n["inner_barrel_fraction"]))))
        n_outer = n_barrels - n_inner
    else:
        n_inner = 0
        n_outer = n_barrels
    bpb = int(blue_n["barrels_per_burst"])
    rel_t = float(blue_n["reload_time_s"])
    slew_rate = float(blue_n["slew_rate_deg_s"])
    slew_accel = max(420.0, slew_rate * 4.0)
    engage_max = float(blue_n["max_engagement_range_m"])

    # Precompute track geometry lookups & time-indexed kinematic interpolations
    tracks_raw = parsed["tracks"]
    t0_glob = float(parsed["t_min_s"])
    t1_glob = float(parsed["t_max_s"])
    track_meta: dict[str, dict[str, Any]] = {}
    for tid, tr in tracks_raw.items():
        d_mod = tr["drone_model"]
        d_sp = drone_specs.get(d_mod, drone_specs["fpv_quad_small"])
        asp_areas: dict[str, float] = {}
        for asp in ("head_on_frontal", "oblique_quartering", "flank_side", "planform_top"):
            g_res = compute_drone_projected_geometry(d_sp, aspect_mode=asp)
            asp_areas[asp] = float(g_res.get("presented_area_m2", 0.02))
        track_meta[tid] = {
            "spec": d_sp,
            "asp_areas": asp_areas,
            "e_rotor": float(d_sp.get("lethal_energy_rotor_j", 8.0)),
            "e_core": float(d_sp.get("lethal_energy_core_j", 24.0)),
            "n_crit": int(d_sp.get("critical_hits_for_kill", 3)),
        }

    def _state_at(tr: dict[str, Any], t_q: float) -> dict[str, Any] | None:
        ts = tr["t_s"]
        if t_q < float(ts[0]) - 1e-6 or t_q > float(ts[-1]) + 1e-6:
            return None
        idx = int(np.searchsorted(ts, t_q, side="left"))
        idx = max(0, min(len(ts) - 1, idx))
        if idx > 0 and idx < len(ts):
            w = float((t_q - ts[idx - 1]) / max(ts[idx] - ts[idx - 1], 1e-6))
            w = max(0.0, min(1.0, w))
            pos = (1.0 - w) * tr["pos_m"][idx - 1] + w * tr["pos_m"][idx]
            spd = float((1.0 - w) * tr["speed_mps"][idx - 1] + w * tr["speed_mps"][idx])
            lat_g = float((1.0 - w) * tr["lat_g"][idx - 1] + w * tr["lat_g"][idx])
            omega_ds = float((1.0 - w) * tr["omega_deg_s"][idx - 1] + w * tr["omega_deg_s"][idx])
        else:
            pos = tr["pos_m"][idx]
            spd = float(tr["speed_mps"][idx])
            lat_g = float(tr["lat_g"][idx])
            omega_ds = float(tr["omega_deg_s"][idx])
        rng_m = float(np.linalg.norm(pos))
        az_d = math.degrees(math.atan2(float(pos[1]), float(pos[0]))) % 360.0
        el_d = math.degrees(math.atan2(float(pos[2]), max(math.hypot(float(pos[0]), float(pos[1])), 1e-4)))
        return {
            "x_m": float(pos[0]),
            "y_m": float(pos[1]),
            "z_m": float(pos[2]),
            "range_m": rng_m,
            "speed_mps": spd,
            "lat_g": lat_g,
            "omega_deg_s": omega_ds,
            "az_deg": az_d,
            "el_deg": el_d,
            "aspect": tr["aspects"][idx],
        }

    def _eval_shot_pk(
        st: dict[str, Any],
        meta: dict[str, Any],
        ring_p: dict[str, float],
        n_bbls: int,
        ray_draw: float,
        mv_delta: float,
    ) -> float:
        R = max(float(st["range_m"]), float(breach_radius_m))
        v0_eff = max(180.0, ring_p["v0"] * mv_scale + dv_dt * (ambient_temp_c - 21.1) + mv_delta)
        t_tof, v_imp = exact_quadratic_drag_tof_and_velocity(R, v0_eff, ring_p["kappa"])
        ke_j = 0.5 * ring_p["m_kg"] * (v_imp ** 2)
        if ke_j < meta["e_rotor"]:
            return 0.0
        t_eff = t_tof + t_lat
        a_eff = min(6.0, float(st["lat_g"])) * 9.80665
        e_maneuver = (0.24 if blue_n["predictor_mode"] == "kalman_alpha_beta_gamma" else 0.52) * a_eff * (t_eff ** 2)
        omega_req = math.radians(float(st["omega_deg_s"]))
        servo_lag_m = max(0.0, omega_req - slew_rad_s) * t_eff * R
        sigma_meas = max(0.02, sigma_az_rad * R * 1.15)
        bias_m = (aim_bias_mrad / 1000.0) * R
        e_lead_tot = e_maneuver + servo_lag_m + ray_draw * sigma_meas + 0.35 * bias_m

        cup_sep_m = float((pf or {}).get("shot_cup_separation_m", cal.get("shot_cup_separation_m", 0.0)) or 0.0)
        R_spr = max(0.5, R - min(cup_sep_m, 0.65 * R)) if cup_sep_m > 0.0 else R
        sigma_r = (0.00463 + ring_p["theta_choke"] * R_spr * ((R_spr / 36.58) ** 0.15)) * spread_factor
        if blue_n["pointing_mode"] == "divergent_curtain":
            sigma_eff = math.hypot(sigma_r, 0.58 * (float(blue_n["splay_angle_mrad"]) / 1000.0) * R)
        elif blue_n["pointing_mode"] == "staggered_tiling":
            sigma_eff = 1.24 * sigma_r
        else:
            sigma_eff = sigma_r

        sigma_eff_sq = max(sigma_eff ** 2, 1e-6)
        r_eq_sq = (meta["asp_areas"].get(st["aspect"], 0.02) / math.pi) * (0.68 if (pf and bool(pf.get("use_rotor_solidity", False))) else 1.0)
        p_pel_c = 1.0 - math.exp(-r_eq_sq / (2.0 * sigma_eff_sq))
        off_ax = math.exp(-(e_lead_tot ** 2) / (2.0 * sigma_eff_sq))
        p_pel = p_pel_c * off_ax * (0.45 + 0.55 * (sigma_r / max(sigma_eff, sigma_r)))
        if pf and bool(pf.get("use_v50_ballistic_limit", False)):
            from ammo_mc.small_arms import compute_component_v50_perforation

            v50_res = compute_component_v50_perforation(
                "fuselage_core",
                pellet_velocity_mps=v_imp,
                pellet_mass_kg=ring_p["m_kg"],
                pellet_diameter_m=math.sqrt((ring_p["m_kg"] / 11300.0) * 6.0 / math.pi),
                enable_ricochet=bool(pf.get("use_oblique_ricochet", False)),
            )
            energy_fac = 0.30 + 0.70 * float(v50_res["p_perforation"])
        else:
            energy_fac = 0.55 + 0.45 * min(1.0, max(0.0, ke_j - meta["e_rotor"]) / max(meta["e_core"] - meta["e_rotor"], 1.0))
        fly_m = (1.0 - 0.55 * float(pf.get("flyer_fraction", 0.12))) if (pf and str(pf.get("pattern_distribution", "gaussian")) != "gaussian") else 1.0
        shld_m = 0.90 if (pf and bool(pf.get("enable_ray_shielding", False))) else 1.0
        lam = min(60.0, n_bbls * ring_p["pellets"] * p_pel * 0.80 * energy_fac * fly_m * shld_m)
        p_surv = 0.0
        term = math.exp(-lam)
        for k in range(meta["n_crit"]):
            p_surv += term
            term *= lam / float(k + 1)
        return float(max(0.0, min(1.0, 1.0 - p_surv)))

    rng = np.random.default_rng(seed)
    n_trials = max(1, int(n_mc_trials))
    track_ids = list(tracks_raw.keys())
    track_kill_acc = {tid: 0 for tid in track_ids}
    track_int_ranges: dict[str, list[float]] = {tid: [] for tid in track_ids}
    zero_breach_trials = 0
    rounds_list: list[int] = []
    costs_list: list[float] = []
    sample_events: list[dict[str, Any]] = []
    dt = 0.10

    for ep in range(n_trials):
        alive = {tid: True for tid in track_ids}
        breached = {tid: False for tid in track_ids}
        t_now = t0_glob
        tur_az = float(tracks_raw[track_ids[0]]["az_deg"][0])
        tur_el = float(tracks_raw[track_ids[0]]["el_deg"][0])
        inner_ready = n_inner
        outer_ready = n_outer
        b_ready = n_barrels
        busy_until = t0_glob
        ep_rounds = 0
        ep_cost = 0.0
        mv_delta = float(rng.normal(0.0, mv_sd_mps)) if mv_sd_mps > 0.0 else 0.0

        while t_now <= t1_glob + 1e-6:
            cands: list[tuple[float, str, dict[str, Any]]] = []
            for tid in track_ids:
                if not alive[tid]:
                    continue
                st = _state_at(tracks_raw[tid], t_now)
                if st is None:
                    continue
                if st["range_m"] <= breach_radius_m:
                    alive[tid] = False
                    breached[tid] = True
                    continue
                if st["range_m"] <= engage_max:
                    ttb = max(0.0, st["range_m"] - breach_radius_m) / max(st["speed_mps"], 1.0)
                    cands.append((ttb, tid, st))

            if not any(alive.values()):
                break

            if t_now >= busy_until:
                if b_ready <= 0:
                    busy_until = t_now + rel_t
                    inner_ready = n_inner
                    outer_ready = n_outer
                    b_ready = n_barrels
                elif cands:
                    cands.sort(key=lambda item: item[0])
                    _, tgt_id, tgt_st = cands[0]
                    d_az = abs(((tgt_st["az_deg"] - tur_az + 180.0) % 360.0) - 180.0)
                    d_el = abs(tgt_st["el_deg"] - tur_el)
                    t_slew = _trapezoidal_slew_time(math.hypot(d_az, d_el), slew_rate, slew_accel)
                    if t_slew > 0.12:
                        tur_az, tur_el = tgt_st["az_deg"], tgt_st["el_deg"]
                        busy_until = t_now + t_slew
                    else:
                        if is_hybrid:
                            use_in = (tgt_st["range_m"] > float(blue_n["hybrid_switch_range_m"]) and inner_ready > 0) or (outer_ready <= 0)
                            if use_in:
                                r_shot = min(inner_ready, bpb)
                                inner_ready -= r_shot
                                ring_sel = inner_r
                            else:
                                r_shot = min(outer_ready, bpb)
                                outer_ready -= r_shot
                                ring_sel = outer_r
                            b_ready = inner_ready + outer_ready
                            n_bbls_eff = r_shot
                        else:
                            r_shot = min(b_ready, bpb)
                            b_ready -= r_shot
                            ring_sel = outer_r
                            n_bbls_eff = bpb

                        ep_rounds += r_shot
                        ep_cost += r_shot * ring_sel["unit_cost_usd"]
                        pk_shot = _eval_shot_pk(tgt_st, track_meta[tgt_id], ring_sel, n_bbls_eff, float(rng.rayleigh(1.0)), mv_delta)
                        killed = float(rng.random()) < pk_shot
                        settle = 0.25 + float(blue_n["ripple_delay_ms"]) * max(0, r_shot - 1) / 1000.0
                        busy_until = t_now + settle
                        tur_az, tur_el = tgt_st["az_deg"], tgt_st["el_deg"]
                        if ep == 0:
                            sample_events.append(
                                {
                                    "t_s": round(t_now, 2),
                                    "track_id": tgt_id,
                                    "x_m": round(tgt_st["x_m"], 2),
                                    "y_m": round(tgt_st["y_m"], 2),
                                    "z_m": round(tgt_st["z_m"], 2),
                                    "range_m": round(tgt_st["range_m"], 1),
                                    "burst_pk_pct": round(100.0 * pk_shot, 1),
                                    "killed": killed,
                                }
                            )
                        if killed:
                            alive[tgt_id] = False
                            track_kill_acc[tgt_id] += 1
                            track_int_ranges[tgt_id].append(tgt_st["range_m"])

            t_now += dt

        for tid in track_ids:
            if alive[tid]:
                # Check if trajectory ended inside or clipped keepout radius
                min_r = float(np.min(tracks_raw[tid]["range_m"]))
                if min_r <= breach_radius_m + 0.5:
                    breached[tid] = True

        if not any(breached.values()):
            zero_breach_trials += 1
        rounds_list.append(ep_rounds)
        costs_list.append(ep_cost)

    # Analytical P_kill time series over primary track for clean inspection plots
    prim_tid = track_ids[0]
    prim_tr = tracks_raw[prim_tid]
    prim_meta = track_meta[prim_tid]
    time_series: list[dict[str, Any]] = []
    for k in range(len(prim_tr["t_s"])):
        r_k = float(prim_tr["range_m"][k])
        st_k = {
            "range_m": r_k,
            "speed_mps": float(prim_tr["speed_mps"][k]),
            "lat_g": float(prim_tr["lat_g"][k]),
            "omega_deg_s": float(prim_tr["omega_deg_s"][k]),
            "aspect": prim_tr["aspects"][k],
        }
        ring_k = inner_r if (is_hybrid and r_k > float(blue_n["hybrid_switch_range_m"])) else outer_r
        pk_k = _eval_shot_pk(st_k, prim_meta, ring_k, bpb, 0.85, 0.0) if r_k <= engage_max else 0.0
        time_series.append(
            {
                "t_s": round(float(prim_tr["t_s"][k]), 2),
                "range_m": round(r_k, 1),
                "speed_mps": round(float(prim_tr["speed_mps"][k]), 1),
                "lat_g": round(float(prim_tr["lat_g"][k]), 2),
                "omega_deg_s": round(float(prim_tr["omega_deg_s"][k]), 1),
                "aspect": prim_tr["aspects"][k],
                "inst_burst_pk_pct": round(100.0 * pk_k, 1),
                "x_m": round(float(prim_tr["pos_m"][k, 0]), 2),
                "y_m": round(float(prim_tr["pos_m"][k, 1]), 2),
                "z_m": round(float(prim_tr["pos_m"][k, 2]), 2),
            }
        )

    track_rows = [
        {
            "track_id": tid,
            "drone_model": tracks_raw[tid]["drone_model"],
            "n_samples": int(len(tracks_raw[tid]["t_s"])),
            "peak_speed_mps": round(float(np.max(tracks_raw[tid]["speed_mps"])), 1),
            "peak_lat_g": round(float(np.max(tracks_raw[tid]["lat_g"])), 2),
            "min_range_m": round(float(np.min(tracks_raw[tid]["range_m"])), 1),
            "kill_rate_pct": round(100.0 * track_kill_acc[tid] / n_trials, 1),
            "mean_intercept_range_m": round(float(np.mean(track_int_ranges[tid])), 1) if track_int_ranges[tid] else 0.0,
        }
        for tid in track_ids
    ]

    mean_kr = float(np.mean([r["kill_rate_pct"] for r in track_rows])) if track_rows else 0.0
    all_int_r = [r for sub in track_int_ranges.values() for r in sub]

    # Build v2.7 Engagement Opportunity Timeline with coupled dynamic attitude & dead-drone cutoff
    from ammo_mc.cuas_drone_ops import compute_coupled_drone_attitude, evaluate_dead_drone_carry

    opportunity_timelines: dict[str, list[dict[str, Any]]] = {}
    for tid, tr in tracks_raw.items():
        d_sp = track_meta[tid]["spec"]
        pos = tr["pos_m"]
        ts = tr["t_s"]
        vel = tr["vel_m"] if "vel_m" in tr else np.gradient(pos, ts, axis=0)
        acc = np.gradient(vel, ts, axis=0) if len(ts) >= 3 else np.zeros_like(vel)
        tl: list[dict[str, Any]] = []
        # Sample up to 40 evenly spaced points for crisp timeline display
        idxs = np.linspace(0, len(ts) - 1, min(40, len(ts)), dtype=int)
        for k in idxs:
            p = pos[k]
            v = vel[k]
            a = acc[k]
            rng_m = float(np.linalg.norm(p))
            spd_k = float(np.linalg.norm(v))
            el_deg = math.degrees(math.atan2(float(p[2]), max(1e-4, math.hypot(float(p[0]), float(p[1])))))
            att = compute_coupled_drone_attitude(
                float(v[0]), float(v[1]), float(v[2]),
                float(a[0]), float(a[1]), float(a[2]),
                drone_type=str(d_sp.get("drone_type", "quadcopter")),
                mass_kg=float(d_sp.get("mass_kg", 2.0)),
                drag_area_m2=float(d_sp.get("drag_area_m2", 0.045)),
            )
            carry = evaluate_dead_drone_carry(
                intercept_range_m=max(5.0, rng_m),
                intercept_altitude_m=max(2.0, float(p[2])),
                approach_speed_mps=spd_k,
                dive_angle_deg=max(5.0, abs(min(0.0, math.degrees(math.atan2(float(v[2]), max(0.5, math.hypot(float(v[0]), float(v[1])))))))),
                drone_model=tr["drone_model"],
            )
            r_min_s = float(carry["min_safe_intercept_range_m"])
            if rng_m > max(engage_max * 2.2, 180.0):
                zone = "beyond_sensor"
            elif el_deg > 78.0:
                zone = "zenith_blind_cone"
            elif rng_m < r_min_s:
                zone = "inside_dead_drone_cutoff"
            elif rng_m <= engage_max:
                zone = "safe_intercept_window"
            else:
                zone = "tracking_pre_fire"
            tl.append(
                {
                    "t_s": round(float(ts[k]), 2),
                    "slant_range_m": round(rng_m, 1),
                    "elevation_deg": round(el_deg, 1),
                    "dynamic_pitch_deg": att["pitch_deg"],
                    "dynamic_roll_deg": att["roll_deg"],
                    "min_safe_range_m": round(r_min_s, 1),
                    "zone": zone,
                }
            )
        opportunity_timelines[tid] = tl

    for row in track_rows:
        tl = opportunity_timelines.get(row["track_id"], [])
        row["safe_window_samples"] = sum(1 for item in tl if item["zone"] == "safe_intercept_window")
        row["zenith_blind_samples"] = sum(1 for item in tl if item["zone"] == "zenith_blind_cone")
        row["cutoff_samples"] = sum(1 for item in tl if item["zone"] == "inside_dead_drone_cutoff")

    return {
        "summary": {
            "coord_mode": parsed["coord_mode"],
            "n_tracks": parsed["n_tracks"],
            "turret_name": blue_n["name"],
            "zero_breach_pct": round(100.0 * zero_breach_trials / n_trials, 1),
            "mean_kill_rate_pct": round(mean_kr, 1),
            "mean_intercept_range_m": round(float(np.mean(all_int_r)), 1) if all_int_r else 0.0,
            "mean_rounds_expended": round(float(np.mean(rounds_list)), 1),
            "mean_ammo_cost_usd": round(float(np.mean(costs_list)), 2),
            "peak_lat_g": round(max(r["peak_lat_g"] for r in track_rows), 2),
            "peak_speed_mps": round(max(r["peak_speed_mps"] for r in track_rows), 1),
            "calibrated_twin_active": bool(calibration_profile),
            "physics_fidelity_mode": "high_fidelity" if pf else "standard",
        },
        "tracks": track_rows,
        "engagement_opportunity_timelines": opportunity_timelines,
        "track_paths": {
            tid: {
                "x_m": [round(float(v), 2) for v in tr["pos_m"][:, 0]],
                "y_m": [round(float(v), 2) for v in tr["pos_m"][:, 1]],
                "z_m": [round(float(v), 2) for v in tr["pos_m"][:, 2]],
                "t_s": [round(float(v), 2) for v in tr["t_s"]],
            }
            for tid, tr in tracks_raw.items()
        },
        "time_series": time_series,
        "sample_events": sample_events,
    }


def generate_sample_px4_flight_csv(scenario: str = "evasive_fpv_dive", seed: int = 42) -> str:
    """Synthesize a PX4 ULog-style NED CSV flight log (`timestamp,x,y,z`) with microsecond timestamps."""
    base_csv = generate_sample_drone_track_csv(scenario=scenario, seed=seed)
    reader = csv.DictReader(io.StringIO(base_csv))
    lines = ["timestamp,x,y,z,drone_id"]
    for row in reader:
        t_s = float(row.get("t_s") or row.get("time_s") or 0.0)
        t_us = int(round(t_s * 1_000_000))
        e_m = float(row.get("x_m") or row.get("east_m") or 0.0)
        n_m = float(row.get("y_m") or row.get("north_m") or 0.0)
        u_m = float(row.get("z_m") or row.get("up_m") or 0.0)
        d_m = -u_m
        lines.append(f"{t_us},{n_m:.3f},{e_m:.3f},{d_m:.3f},{row.get('track_id', 'PX4-01')}")
    return "\n".join(lines) + "\n"


def parse_ardupilot_px4_flight_log(csv_text: str) -> dict[str, Any]:
    """Parse PX4 ULog CSV (`timestamp,x,y,z` NED) or ArduPilot POS/GPS CSV into ENU track CSV."""
    reader = csv.DictReader(io.StringIO(csv_text.strip()))
    if not reader.fieldnames:
        raise ValueError("Flight log CSV has no header row.")
    flds = [str(f).strip().lower() for f in reader.fieldnames]
    rows = [{str(k).strip().lower(): v for k, v in r.items() if k is not None} for r in reader]
    if not rows:
        raise ValueError("Flight log CSV has no data rows.")

    out_lines = ["track_id,t_s,x_m,y_m,z_m,drone_model"]
    t0_s: float | None = None
    lat0: float | None = None
    lon0: float | None = None
    fmt_tag = "px4_ned"

    for row in rows:
        if "timestamp" in flds and "x" in flds and "y" in flds and "z" in flds:
            fmt_tag = "px4_ulog_ned"
            t_raw = float(row["timestamp"])
            t_s = t_raw / 1_000_000.0 if t_raw > 1e4 else t_raw
            if t0_s is None:
                t0_s = t_s
            tid = str(row.get("drone_id", row.get("track_id", "PX4-01")))
            north_m = float(row["x"])
            east_m = float(row["y"])
            up_m = -float(row["z"])
            out_lines.append(f"{tid},{t_s - t0_s:.3f},{east_m:.3f},{north_m:.3f},{up_m:.3f},fpv_quad_small")
        elif ("timeus" in flds or "time_ms" in flds) and "lat" in flds and ("lng" in flds or "lon" in flds):
            fmt_tag = "ardupilot_gps"
            t_raw = float(row.get("timeus") or row.get("time_ms") or 0.0)
            t_s = t_raw / 1_000_000.0 if "timeus" in flds else t_raw / 1000.0
            if t0_s is None:
                t0_s = t_s
            lat = float(row["lat"])
            lon = float(row.get("lng", row.get("lon", 0.0)))
            alt = float(row.get("alt", row.get("relalt", 15.0)))
            if lat > 1e5:
                lat /= 1e7
            if abs(lon) > 1e5:
                lon /= 1e7
            if lat0 is None:
                lat0, lon0 = lat, lon
            north_m = (lat - lat0) * 111132.0
            east_m = (lon - float(lon0)) * 111320.0 * math.cos(math.radians(lat0))
            out_lines.append(f"APM-01,{t_s - t0_s:.3f},{east_m:.3f},{north_m:.3f},{alt:.3f},fpv_quad_small")
        else:
            raise ValueError("Unsupported PX4/ArduPilot flight log schema (expected PX4 timestamp/x/y/z or ArduPilot TimeUS/Lat/Lng/Alt).")

    track_csv = "\n".join(out_lines) + "\n"
    n_pts = len(out_lines) - 1
    parsed_enu = parse_drone_track_csv(track_csv)
    return {
        "format": fmt_tag,
        "n_points": n_pts,
        "n_tracks": int(parsed_enu["n_tracks"]),
        "duration_s": round(float(parsed_enu["t_max_s"]) - float(parsed_enu["t_min_s"]), 2),
        "track_csv": track_csv,
        "enu_csv": track_csv,
    }


def generate_sample_dji_flight_csv(seed: int = 42) -> str:
    """Synthesize a DJI FlightRecord-style CSV (`OSD.flyTime [s]`, `OSD.latitude`, `OSD.longitude`, `OSD.altitude`)."""
    rng = np.random.default_rng(seed)
    lat0, lon0 = 32.9000, -106.4000
    cos_lat = math.cos(math.radians(lat0))
    lines = ["OSD.flyTime [s],OSD.latitude,OSD.longitude,OSD.altitude [m]"]
    n_pts = 30
    for k in range(n_pts):
        t_s = k * 0.25
        east_m = 115.0 - 3.6 * k + 3.0 * math.sin(0.55 * t_s) + float(rng.normal(0.0, 0.1))
        north_m = 45.0 - 1.4 * k + 2.5 * math.cos(0.45 * t_s) + float(rng.normal(0.0, 0.1))
        alt_m = max(6.0, 32.0 - 0.65 * k)
        lat = lat0 + math.degrees(north_m / EARTH_RADIUS_M)
        lon = lon0 + math.degrees(east_m / (EARTH_RADIUS_M * cos_lat))
        lines.append(f"{t_s:.2f},{lat:.7f},{lon:.7f},{alt_m:.2f}")
    return "\n".join(lines) + "\n"


def generate_sample_kml_track() -> str:
    """Synthesize a valid KML LineString flight path approaching local ENU origin."""
    lat0, lon0 = 32.9000, -106.4000
    cos_lat = math.cos(math.radians(lat0))
    coords: list[str] = []
    for k in range(25):
        east_m = 120.0 - 4.4 * k
        north_m = 30.0 * math.sin(k * 0.18)
        alt_m = max(5.0, 36.0 - 1.0 * k)
        lat = lat0 + math.degrees(north_m / EARTH_RADIUS_M)
        lon = lon0 + math.degrees(east_m / (EARTH_RADIUS_M * cos_lat))
        coords.append(f"{lon:.7f},{lat:.7f},{alt_m:.2f}")
    coord_str = " ".join(coords)
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<kml xmlns="http://www.opengis.net/kml/2.2">'
        "<Document><Placemark><name>KML-UAS-01</name>"
        f"<LineString><altitudeMode>relativeToGround</altitudeMode><coordinates>{coord_str}</coordinates></LineString>"
        "</Placemark></Document></kml>"
    )


def parse_dji_or_kml_flight_track(
    raw_text: str,
    origin_lat: float | None = None,
    origin_lon: float | None = None,
    turret_alt_m: float = 0.0,
) -> dict[str, Any]:
    """Parse KML LineString, DJI FlightRecord CSV, or standard ENU/GPS drone-track CSV."""
    import xml.etree.ElementTree as ET

    text = str(raw_text or "").strip()
    if not text:
        raise ValueError("Flight track text is empty.")

    # 1. KML LineString detection
    if "<kml" in text.lower() or "<coordinates>" in text.lower():
        root = ET.fromstring(text)
        coord_text = ""
        for elem in root.iter():
            tag = elem.tag.split("}")[-1].lower()
            if tag == "coordinates" and elem.text and elem.text.strip():
                coord_text = elem.text.strip()
                break
        if not coord_text:
            raise ValueError("KML file contains no <coordinates> element.")
        pts: list[tuple[float, float, float]] = []
        for token in coord_text.replace("\n", " ").split():
            parts = token.split(",")
            if len(parts) >= 2:
                lon_v = float(parts[0])
                lat_v = float(parts[1])
                alt_v = float(parts[2]) if len(parts) >= 3 else 25.0
                pts.append((lon_v, lat_v, alt_v))
        if len(pts) < 2:
            raise ValueError("KML <coordinates> must include at least 2 waypoints.")
        lat0 = float(origin_lat) if origin_lat is not None else pts[-1][1]
        lon0 = float(origin_lon) if origin_lon is not None else pts[-1][0]
        cos_lat = max(0.05, math.cos(math.radians(lat0)))
        lines = ["track_id,t_s,x_m,y_m,z_m,drone_model"]
        for i, (lon_v, lat_v, alt_v) in enumerate(pts):
            e_m = math.radians(lon_v - lon0) * EARTH_RADIUS_M * cos_lat
            n_m = math.radians(lat_v - lat0) * EARTH_RADIUS_M
            lines.append(f"KML-01,{i * 0.25:.2f},{e_m:.3f},{n_m:.3f},{max(1.0, alt_v - float(turret_alt_m)):.3f},fpv_7in_18cm_pg7m")
        enu_csv = "\n".join(lines) + "\n"
        parsed = parse_drone_track_csv(enu_csv)
        parsed["source_format"] = "kml"
        parsed["enu_csv"] = enu_csv
        return parsed

    # 2. DJI FlightRecord CSV detection
    reader = csv.DictReader(io.StringIO(text))
    if reader.fieldnames:
        low_map = {f.strip().lower(): f for f in reader.fieldnames}
        lat_k = next((low_map[k] for k in ("osd.latitude", "latitude_dji", "osd_lat") if k in low_map), None)
        lon_k = next((low_map[k] for k in ("osd.longitude", "longitude_dji", "osd_lon") if k in low_map), None)
        if lat_k and lon_k:
            alt_k = next((low_map[k] for k in ("osd.altitude [m]", "osd.altitude", "osd.height [m]", "osd.alt") if k in low_map), None)
            t_k = next((low_map[k] for k in ("osd.flytime [s]", "osd.flytime", "flytime", "t_s", "time_s") if k in low_map), None)
            raw_rows = list(reader)
            lats: list[float] = []
            lons: list[float] = []
            alts: list[float] = []
            ts_list: list[float] = []
            for idx, r in enumerate(raw_rows):
                try:
                    lats.append(float(r[lat_k]))
                    lons.append(float(r[lon_k]))
                    alts.append(float(r[alt_k]) if alt_k else 25.0)
                    ts_list.append(float(r[t_k]) if t_k else idx * 0.25)
                except (TypeError, ValueError):
                    continue
            if len(lats) < 2:
                raise ValueError("DJI CSV has fewer than 2 valid coordinate rows.")
            lat0 = float(origin_lat) if origin_lat is not None else lats[-1]
            lon0 = float(origin_lon) if origin_lon is not None else lons[-1]
            cos_lat = max(0.05, math.cos(math.radians(lat0)))
            t0 = ts_list[0]
            lines = ["track_id,t_s,x_m,y_m,z_m,drone_model"]
            for tv, lat_v, lon_v, alt_v in zip(ts_list, lats, lons, alts):
                e_m = math.radians(lon_v - lon0) * EARTH_RADIUS_M * cos_lat
                n_m = math.radians(lat_v - lat0) * EARTH_RADIUS_M
                lines.append(f"DJI-01,{tv - t0:.2f},{e_m:.3f},{n_m:.3f},{max(1.0, alt_v - float(turret_alt_m)):.3f},commercial_quad_medium")
            enu_csv = "\n".join(lines) + "\n"
            parsed = parse_drone_track_csv(enu_csv)
            parsed["source_format"] = "dji_csv"
            parsed["enu_csv"] = enu_csv
            return parsed

    # 3. Fallback to standard ENU/GPS CSV
    parsed = parse_drone_track_csv(text, origin_lat=origin_lat, origin_lon=origin_lon, turret_alt_m=turret_alt_m)
    parsed["source_format"] = parsed.get("coord_mode", "enu_csv")
    parsed["enu_csv"] = text
    return parsed
