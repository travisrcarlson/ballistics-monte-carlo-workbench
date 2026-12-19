"""Interactive 'How It Works' Ballistics Visual Explainer & Storyboard Exporter.

Renders high-contrast Monochrome + Crimson-Red 3D/2D physics isolators driven
directly by the core simulation solvers (`exterior.py`, `cuas_ballistics_v2.py`,
`aero_sphere.py`, and `small_arms.py`), plus offline HTML5 interactive players
and looping animated GIF storyboards in 16:9 widescreen or 9:16 vertical formats.

Zero UI imports: callable cleanly from Streamlit, FastAPI, CLI, or tests.
"""

from __future__ import annotations

import html
import io
import json
import math
from typing import Any

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Circle, FancyArrowPatch
import numpy as np
from PIL import Image
import plotly.graph_objects as go

from ammo_mc.aero_sphere import sphere_drag_singh_2020_array
from ammo_mc.cuas_ballistics_v2 import (
    integrate_pellet_trajectory_rk4,
    sphere_drag_loth_2008_array,
    wen_2000_frp_ballistic_limit,
)
from ammo_mc.terminal_blast import evaluate_airburst_mach_stem_blast
from ammo_mc.environment import AtmosphereEnvironment
from ammo_mc.exterior import (
    BatchTrajectoryConfig,
    integrate_trajectories_batch,
    simulate_mpm_vs_3dof_trajectory,
)
from ammo_mc.presets import get_preset
from ammo_mc.small_arms import get_choke_definitions, get_shotgun_presets

EXPLAINER_MODES: tuple[str, ...] = ("eotvos", "coriolis", "magnus", "cuas_lead", "transonic_shock", "mach_stem", "6dof_epicyclic", "drone_intercept_killchain")
_BG_DARK = "#0B0F17"
_PANEL_DARK = "#111827"
_GRID_GRAY = "#334155"
_BASE_GRAY = "#94A3B8"
_CRIMSON = "#EF4444"
_CRIMSON_DARK = "#B91C1C"
_BLUE_ACCENT = "#38BDF8"
_AMBER = "#F59E0B"
_CAPTION_YELLOW = "#FACC15"


def _resample_path(path: dict[str, list[float]], n_pts: int = 80) -> dict[str, list[float]]:
    """Resample solver sample_path onto uniform normalized flight fraction tau in [0, 1]."""
    t = np.asarray(path["t"], dtype=np.float64)
    x = np.asarray(path["range_m"], dtype=np.float64)
    y = np.asarray(path["deflection_m"], dtype=np.float64)
    z = np.asarray(path["alt_m"], dtype=np.float64)
    v = np.asarray(path["speed_mps"], dtype=np.float64)
    if t.size < 2:
        t = np.array([0.0, 1.0])
        x = np.array([0.0, float(x[-1]) if x.size else 1.0])
        y = np.array([0.0, float(y[-1]) if y.size else 0.0])
        z = np.array([0.0, float(z[-1]) if z.size else 0.0])
        v = np.array([float(v[0]) if v.size else 100.0, float(v[-1]) if v.size else 100.0])
    tau_src = np.linspace(0.0, 1.0, t.size)
    tau = np.linspace(0.0, 1.0, n_pts)
    return {
        "tau": [round(float(val), 4) for val in tau],
        "t_s": [round(float(val), 4) for val in np.interp(tau, tau_src, t)],
        "x_m": [round(float(val), 3) for val in np.interp(tau, tau_src, x)],
        "y_m": [round(float(val), 4) for val in np.interp(tau, tau_src, y)],
        "z_m": [round(float(val), 3) for val in np.interp(tau, tau_src, z)],
        "v_mps": [round(float(val), 2) for val in np.interp(tau, tau_src, v)],
    }


def _apply_exaggeration(
    base_curve: dict[str, list[float]],
    active_curve: dict[str, list[float]],
    exag: float,
    floor_z: bool = True,
) -> dict[str, list[float]]:
    """Scale trajectory delta vs baseline by `exag` for clear visual comparison."""
    ex = max(1.0, float(exag))
    bx = np.asarray(base_curve["x_m"], dtype=np.float64)
    by = np.asarray(base_curve["y_m"], dtype=np.float64)
    bz = np.asarray(base_curve["z_m"], dtype=np.float64)
    ax = np.asarray(active_curve["x_m"], dtype=np.float64)
    ay = np.asarray(active_curve["y_m"], dtype=np.float64)
    az = np.asarray(active_curve["z_m"], dtype=np.float64)

    vx = bx + ex * (ax - bx)
    vy = by + ex * (ay - by)
    vz = bz + ex * (az - bz)
    if floor_z:
        vz = np.maximum(0.0, vz)
    return {
        "tau": list(active_curve["tau"]),
        "t_s": list(active_curve["t_s"]),
        "x_m": [round(float(u), 3) for u in vx],
        "y_m": [round(float(u), 4) for u in vy],
        "z_m": [round(float(u), 3) for u in vz],
        "v_mps": list(active_curve["v_mps"]),
    }


def _run_l1_shot(
    *,
    preset_id: str,
    v0_mps: float,
    elev_deg: float,
    latitude_deg: float,
    az_deg: float,
    include_coriolis: bool,
) -> dict[str, Any]:
    """Run one deterministic L1 3-DoF trajectory returning impact metrics & sample path."""
    ammo, _ = get_preset(preset_id)
    qe_rad = math.radians(float(elev_deg))
    state0 = np.array([[0.0, 0.0, 0.0, float(v0_mps) * math.cos(qe_rad), 0.0, float(v0_mps) * math.sin(qe_rad)]], dtype=np.float64)
    env = AtmosphereEnvironment()
    cfg = BatchTrajectoryConfig(
        calibre_m=float(ammo.calibre_m),
        drag_ref=str(ammo.aero.drag_ref),
        fidelity="L1",
        lat_rad=math.radians(float(latitude_deg)),
        az_rad=math.radians(float(az_deg)),
        include_coriolis=bool(include_coriolis),
        dt=0.02,
        max_time_s=150.0,
    )
    res = integrate_trajectories_batch(
        state0,
        np.array([float(ammo.mass_kg)], dtype=np.float64),
        np.array([float(ammo.aero.form_factor.mu)], dtype=np.float64),
        env,
        cfg,
        record_single_path=True,
    )
    path = _resample_path(res["sample_path"])
    return {
        "range_m": float(res["range_m"][0]),
        "deflection_m": float(res["deflection_m"][0]),
        "tof_s": float(res["tof_s"][0]),
        "apex_m": float(max(path["z_m"])),
        "path": path,
    }


def run_eotvos_duel_explainer(
    v0_mps: float = 850.0,
    elev_deg: float = 20.0,
    latitude_deg: float = 45.0,
    preset_id: str = "NOTIONAL-AR-01",
    visual_exaggeration: float = 15.0,
) -> dict[str, Any]:
    """Isolate the Eotvos effect by firing identical East (90 deg) vs West (270 deg) trajectories."""
    exag = max(1.0, float(visual_exaggeration))
    lat = max(-85.0, min(85.0, float(latitude_deg)))
    base = _run_l1_shot(preset_id=preset_id, v0_mps=v0_mps, elev_deg=elev_deg, latitude_deg=lat, az_deg=90.0, include_coriolis=False)
    east = _run_l1_shot(preset_id=preset_id, v0_mps=v0_mps, elev_deg=elev_deg, latitude_deg=lat, az_deg=90.0, include_coriolis=True)
    west = _run_l1_shot(preset_id=preset_id, v0_mps=v0_mps, elev_deg=elev_deg, latitude_deg=lat, az_deg=270.0, include_coriolis=True)

    d_range = east["range_m"] - west["range_m"]
    d_apex = east["apex_m"] - west["apex_m"]
    earth_kmh = 1674.4 * math.cos(math.radians(abs(lat)))

    east_vis = _apply_exaggeration(base["path"], east["path"], exag)
    west_vis = _apply_exaggeration(base["path"], west["path"], exag)

    return {
        "mode": "eotvos",
        "title": "THE EÖTVÖS EFFECT — FIRING EAST VS. WEST ON A SPINNING EARTH",
        "subtitle": f"Preset {preset_id} | v0={v0_mps:.0f} m/s | QE={elev_deg:.1f} deg | Lat={lat:+.1f} deg | Visual Exag {exag:.0f}x",
        "visual_exaggeration": exag,
        "parameters": {
            "v0_mps": float(v0_mps),
            "elev_deg": float(elev_deg),
            "latitude_deg": lat,
            "preset_id": preset_id,
        },
        "metrics": {
            "baseline_range_m": round(base["range_m"], 2),
            "east_range_m": round(east["range_m"], 2),
            "west_range_m": round(west["range_m"], 2),
            "east_minus_west_range_m": round(d_range, 3),
            "east_apex_m": round(east["apex_m"], 2),
            "west_apex_m": round(west["apex_m"], 2),
            "east_minus_west_apex_m": round(d_apex, 3),
            "earth_surface_speed_kmh": round(earth_kmh, 1),
            "tof_s": round(east["tof_s"], 2),
        },
        "trajectories": [
            {"id": "baseline", "label": "Non-Rotating Earth (Baseline)", "style": "baseline", "points": base["path"]},
            {"id": "east", "label": "Fired East (090 deg — Higher / Longer)", "style": "crimson", "points": east_vis},
            {"id": "west", "label": "Fired West (270 deg — Lower / Shorter)", "style": "amber", "points": west_vis},
        ],
        "diagram": {
            "kind": "earth_eotvos",
            "latitude_deg": lat,
            "earth_kmh": round(earth_kmh, 1),
            "east_delta_m": round(d_range, 2),
            "apex_delta_m": round(d_apex, 2),
        },
        "captions": [
            {"tau_start": 0.00, "tau_end": 0.25, "text": "THE EÖTVÖS EFFECT"},
            {"tau_start": 0.25, "tau_end": 0.55, "text": f"EARTH SPINS EAST AT {earth_kmh:,.0f} KM/H"},
            {"tau_start": 0.55, "tau_end": 0.80, "text": "EASTWARD SHOTS GET EXTRA LIFT"},
            {"tau_start": 0.80, "tau_end": 1.00, "text": f"EAST HITS +{d_range:.1f} M FURTHER THAN WEST"},
        ],
    }


def run_coriolis_hemisphere_explainer(
    v0_mps: float = 827.0,
    elev_deg: float = 25.0,
    latitude_deg: float = 45.0,
    az_deg: float = 0.0,
    preset_id: str = "NOTIONAL-AR-01",
    visual_exaggeration: float = 15.0,
) -> dict[str, Any]:
    """Isolate lateral Coriolis deflection across Northern vs Southern hemispheres."""
    exag = max(1.0, float(visual_exaggeration))
    lat_mag = max(5.0, min(85.0, abs(float(latitude_deg))))

    base = _run_l1_shot(preset_id=preset_id, v0_mps=v0_mps, elev_deg=elev_deg, latitude_deg=lat_mag, az_deg=az_deg, include_coriolis=False)
    north = _run_l1_shot(preset_id=preset_id, v0_mps=v0_mps, elev_deg=elev_deg, latitude_deg=+lat_mag, az_deg=az_deg, include_coriolis=True)
    south = _run_l1_shot(preset_id=preset_id, v0_mps=v0_mps, elev_deg=elev_deg, latitude_deg=-lat_mag, az_deg=az_deg, include_coriolis=True)

    return {
        "mode": "coriolis",
        "title": "THE CORIOLIS EFFECT — NORTHERN VS. SOUTHERN HEMISPHERE",
        "subtitle": f"Preset {preset_id} | Azimuth {az_deg:.0f} deg | +/-{lat_mag:.1f} deg Lat | Visual Exag {exag:.0f}x",
        "visual_exaggeration": exag,
        "parameters": {
            "v0_mps": float(v0_mps),
            "elev_deg": float(elev_deg),
            "latitude_deg": lat_mag,
            "az_deg": float(az_deg),
            "preset_id": preset_id,
        },
        "metrics": {
            "baseline_range_m": round(base["range_m"], 2),
            "north_right_drift_m": round(north["deflection_m"], 3),
            "south_right_drift_m": round(south["deflection_m"], 3),
            "hemisphere_split_m": round(north["deflection_m"] - south["deflection_m"], 3),
            "tof_s": round(north["tof_s"], 2),
        },
        "trajectories": [
            {"id": "baseline", "label": "Zero-Rotation Frame (Straight)", "style": "baseline", "points": base["path"]},
            {"id": "north", "label": f"Northern Hem (+{lat_mag:.0f} deg — Drifts Right)", "style": "crimson", "points": _apply_exaggeration(base["path"], north["path"], exag)},
            {"id": "south", "label": f"Southern Hem (-{lat_mag:.0f} deg — Drifts Left)", "style": "blue", "points": _apply_exaggeration(base["path"], south["path"], exag)},
        ],
        "diagram": {
            "kind": "earth_coriolis",
            "latitude_deg": lat_mag,
            "north_drift_m": round(north["deflection_m"], 2),
            "south_drift_m": round(south["deflection_m"], 2),
        },
        "captions": [
            {"tau_start": 0.00, "tau_end": 0.25, "text": "THE CORIOLIS EFFECT"},
            {"tau_start": 0.25, "tau_end": 0.55, "text": "GROUND ROTATES BENEATH THE FLIGHT PATH"},
            {"tau_start": 0.55, "tau_end": 0.80, "text": "DEFLECTS RIGHT IN NORTH, LEFT IN SOUTH"},
            {"tau_start": 0.80, "tau_end": 1.00, "text": f"SPLIT: {north['deflection_m']:+.1f} M vs {south['deflection_m']:+.1f} M"},
        ],
    }


def run_magnus_spin_drift_explainer(
    v0_mps: float = 827.0,
    elev_deg: float = 25.0,
    latitude_deg: float = 45.0,
    twist_direction: str = "RH",
    preset_id: str = "NOTIONAL-AR-01",
    visual_exaggeration: float = 12.0,
) -> dict[str, Any]:
    """Isolate STANAG 4355 yaw-of-repose, Magnus & gyroscopic spin drift (L2 vs L1)."""
    exag = max(1.0, float(visual_exaggeration))
    ammo, _ = get_preset(preset_id)
    twist_dir = "LH" if str(twist_direction).upper().strip() == "LH" else "RH"
    sign = -1.0 if twist_dir == "LH" else 1.0
    mpm = ammo.aero.mpm_coeffs

    cmp_res = simulate_mpm_vs_3dof_trajectory(
        v0_mps=float(v0_mps),
        qe_deg=float(elev_deg),
        calibre_m=float(ammo.calibre_m),
        mass_kg=float(ammo.mass_kg),
        twist_cal_per_turn=20.0,
        form_factor=float(ammo.aero.form_factor.mu),
        drag_ref=str(ammo.aero.drag_ref),
        lat_deg=float(latitude_deg),
        az_deg=0.0,
        include_coriolis=False,
        c_ma=float(mpm.c_ma) if mpm else 2.8,
        c_la=float(mpm.c_la) if mpm else 2.2,
        c_mag=float(mpm.c_mag) if mpm else 0.25,
        c_spin=float(mpm.c_spin) if mpm else -0.015,
    )

    p1 = _resample_path(cmp_res["path_l1"])
    p2 = _resample_path(cmp_res["path_l2"])
    # Apply twist handedness to isolated spin drift vs non-spinning L1
    p2_signed = dict(p2)
    p2_signed["y_m"] = [round(p1["y_m"][i] + sign * (p2["y_m"][i] - p1["y_m"][i]), 4) for i in range(len(p1["y_m"]))]
    p2_vis = _apply_exaggeration(p1, p2_signed, exag)
    drift_term = sign * float(cmp_res["terminal_spin_drift_m"])

    return {
        "mode": "magnus",
        "title": "MAGNUS & GYROSCOPIC SPIN DRIFT (STANAG 4355 MPM)",
        "subtitle": f"Preset {preset_id} | {twist_dir} Rifling Twist | L2 MPM vs L1 3-DoF | Visual Exag {exag:.0f}x",
        "visual_exaggeration": exag,
        "parameters": {
            "v0_mps": float(v0_mps),
            "elev_deg": float(elev_deg),
            "latitude_deg": float(latitude_deg),
            "twist_direction": twist_dir,
            "preset_id": preset_id,
        },
        "metrics": {
            "l1_range_m": round(float(cmp_res["l1_range_m"]), 2),
            "l2_range_m": round(float(cmp_res["l2_range_m"]), 2),
            "spin_drift_terminal_m": round(drift_term, 3),
            "peak_yaw_mrad": round(float(cmp_res["alpha_e_peak_mrad"]), 3),
            "muzzle_spin_rad_s": round(float(cmp_res["p0_spin_rad_s"]), 1),
            "sg_muzzle": round(float(cmp_res["sg_muzzle"]), 2),
            "tof_s": round(float(cmp_res["tof_l2_s"]), 2),
        },
        "trajectories": [
            {"id": "baseline", "label": "Non-Spinning L1 Point Mass (No Drift)", "style": "baseline", "points": p1},
            {"id": "magnus", "label": f"Spin-Stabilized L2 MPM ({twist_dir} Spin Drift)", "style": "crimson", "points": p2_vis},
        ],
        "diagram": {
            "kind": "magnus_spin",
            "twist_direction": twist_dir,
            "spin_drift_m": round(drift_term, 2),
            "peak_yaw_mrad": round(float(cmp_res["alpha_e_peak_mrad"]), 2),
        },
        "captions": [
            {"tau_start": 0.00, "tau_end": 0.25, "text": "SPIN DRIFT & THE MAGNUS EFFECT"},
            {"tau_start": 0.25, "tau_end": 0.55, "text": "TRAJECTORY CURVES WHILE SPIN AXIS LAGS (YAW OF REPOSE)"},
            {"tau_start": 0.55, "tau_end": 0.80, "text": f"ASYMMETRIC AIRFLOW PUSHES {('RIGHT' if drift_term >= 0 else 'LEFT')}"},
            {"tau_start": 0.80, "tau_end": 1.00, "text": f"TERMINAL SPIN DRIFT: {drift_term:+.2f} M"},
        ],
    }


def run_cuas_lead_shotcloud_explainer(
    ammo_preset: str = "12G_NO4_BUCK_C_UAS",
    choke: str = "Modified",
    range_m: float = 45.0,
    drone_speed_mps: float = 20.0,
    impact_obliquity_deg: float = 35.0,
    cfrp_thickness_mm: float = 2.5,
    drag_law: str = "singh_2020",
    n_pellets_vis: int = 41,
    seed: int = 42,
) -> dict[str, Any]:
    """Explain C-UAS shotgun lead angle, dispersion cone, and oblique CFRP V50 cutoff."""
    shots = get_shotgun_presets()
    ammo_key = ammo_preset if ammo_preset in shots else "12G_NO4_BUCK_C_UAS"
    ammo = shots[ammo_key]
    chokes = get_choke_definitions()
    choke_key = choke if choke in chokes else "Modified"
    p_40 = max(0.15, min(0.99, float(chokes[choke_key]["benchmark_40yd_30in_pct"])))
    sigma_40yd = 0.381 / math.sqrt(-2.0 * math.log(1.0 - p_40))
    spread_rad = sigma_40yd / 36.576

    rng_len = max(15.0, float(range_m))
    v0 = float(ammo["v0_mps"])
    d_mm = float(ammo["pellet_diameter_mm"])
    m_g = float(ammo["pellet_mass_g"])
    rho_p = float(ammo.get("pellet_density_kg_m3", 11200.0))

    rk = integrate_pellet_trajectory_rk4(
        v0_mps=v0,
        diam_mm=d_mm,
        density_kg_m3=rho_p,
        range_m=rng_len,
        drag_law=drag_law,
        pellet_mass_g=m_g,
    )
    tof_s = float(rk["tof_s"])
    v_ret = float(rk["v_retained_mps"])
    e_j = float(rk["energy_j"])

    wen = wen_2000_frp_ballistic_limit(
        pellet_mass_kg=m_g / 1000.0,
        pellet_diam_m=d_mm / 1000.0,
        thickness_m=max(0.5, float(cfrp_thickness_mm)) / 1000.0,
        rho_target_kg_m3=1550.0,
    )
    v50_norm = float(wen["v_bl_mps"])
    obliq_rad = math.radians(max(0.0, min(80.0, float(impact_obliquity_deg))))
    v50_obliq = v50_norm / max(math.cos(obliq_rad), 0.15)

    zero_lead_miss_m = float(drone_speed_mps) * tof_s
    lead_deg = math.degrees(math.atan2(zero_lead_miss_m, rng_len))
    sigma_r = spread_rad * rng_len

    # Generate deterministic sample pellets around the lead-point (x=rng_len, y=zero_lead_miss_m)
    rng = np.random.default_rng(int(seed))
    n_vis = max(9, min(64, int(n_pellets_vis)))
    dy = rng.normal(0.0, sigma_r, size=n_vis)
    dz = rng.normal(0.0, sigma_r, size=n_vis)
    v_jit = v_ret * rng.uniform(0.92, 1.08, size=n_vis)
    target_radius_m = 0.28  # Nominal micro-UAV envelope radius (~0.25 m^2 area)

    pellets: list[dict[str, Any]] = []
    n_perf = 0
    n_rico = 0
    for i in range(n_vis):
        py = zero_lead_miss_m + float(dy[i])
        pz = 10.0 + float(dz[i])
        r_err = math.hypot(float(dy[i]), float(dz[i]))
        hit = r_err <= target_radius_m
        if hit and v_jit[i] >= v50_obliq:
            outcome = "perforate"
            n_perf += 1
        elif hit:
            outcome = "ricochet"
            n_rico += 1
        else:
            outcome = "miss"
        pellets.append({
            "x_end": round(rng_len, 3),
            "y_end": round(py, 3),
            "z_end": round(pz, 3),
            "v_imp_mps": round(float(v_jit[i]), 1),
            "outcome": outcome,
        })

    # Add baseline "Zero-Lead Miss" vs "Iterative Lead Centerline" trajectories
    tau = np.linspace(0.0, 1.0, 40)
    t_arr = tau * tof_s
    zero_path = {
        "tau": [round(float(u), 4) for u in tau],
        "t_s": [round(float(u), 4) for u in t_arr],
        "x_m": [round(float(rng_len * u), 3) for u in tau],
        "y_m": [0.0 for _ in tau],
        "z_m": [round(float(10.0 - 0.5 * 9.81 * ((u * tof_s) ** 2)), 3) for u in tau],
        "v_mps": [round(float(v0 + (v_ret - v0) * u), 1) for u in tau],
    }
    lead_path = {
        "tau": zero_path["tau"],
        "t_s": zero_path["t_s"],
        "x_m": zero_path["x_m"],
        "y_m": [round(float(zero_lead_miss_m * u), 3) for u in tau],
        "z_m": zero_path["z_m"],
        "v_mps": zero_path["v_mps"],
    }

    return {
        "mode": "cuas_lead",
        "title": "C-UAS LEAD TRIANGLE, SHOT-CLOUD & OBLIQUE CFRP RICOCHET",
        "subtitle": f"{ammo_key} ({choke_key}) | {rng_len:.0f} m | Drone {drone_speed_mps:.0f} m/s | {cfrp_thickness_mm:.1f} mm CFRP @ {impact_obliquity_deg:.0f} deg | {drag_law}",
        "visual_exaggeration": 1.0,
        "parameters": {
            "ammo_preset": ammo_key,
            "choke": choke_key,
            "range_m": rng_len,
            "drone_speed_mps": float(drone_speed_mps),
            "impact_obliquity_deg": float(impact_obliquity_deg),
            "cfrp_thickness_mm": float(cfrp_thickness_mm),
            "drag_law": str(drag_law),
        },
        "metrics": {
            "tof_s": round(tof_s, 4),
            "v_retained_mps": round(v_ret, 1),
            "pellet_energy_j": round(e_j, 2),
            "zero_lead_miss_m": round(zero_lead_miss_m, 2),
            "lead_angle_deg": round(lead_deg, 2),
            "cloud_sigma_m": round(sigma_r, 3),
            "v50_normal_mps": round(v50_norm, 1),
            "v50_oblique_mps": round(v50_obliq, 1),
            "pellets_perforated": n_perf,
            "pellets_ricocheted": n_rico,
        },
        "trajectories": [
            {"id": "zero_lead", "label": "Zero-Lead Aim (Misses Behind Drone)", "style": "baseline", "points": zero_path},
            {"id": "lead_center", "label": f"3D Lead Vector (+{lead_deg:.1f} deg)", "style": "crimson", "points": lead_path},
        ],
        "pellets": pellets,
        "diagram": {
            "kind": "cuas_intercept",
            "range_m": rng_len,
            "zero_lead_miss_m": round(zero_lead_miss_m, 2),
            "lead_deg": round(lead_deg, 2),
            "v_ret_mps": round(v_ret, 1),
            "v50_normal_mps": round(v50_norm, 1),
            "v50_oblique_mps": round(v50_obliq, 1),
            "perforated": n_perf,
            "ricocheted": n_rico,
        },
        "captions": [
            {"tau_start": 0.00, "tau_end": 0.25, "text": "C-UAS LEAD & DISPERSION CLOUD"},
            {"tau_start": 0.25, "tau_end": 0.55, "text": f"ZERO-LEAD MISSES BY {zero_lead_miss_m:.1f} M BEHIND TARGET"},
            {"tau_start": 0.55, "tau_end": 0.80, "text": f"+{lead_deg:.1f} DEG LEAD CLOSES THE INTERCEPT CONE"},
            {"tau_start": 0.80, "tau_end": 1.00, "text": f"V_RET {v_ret:.0f} M/S VS OBLIQUE V50 {v50_obliq:.0f} M/S ({n_perf} PERF / {n_rico} RICO)"},
        ],
    }


def run_transonic_shock_explainer(
    re: float = 10_000.0,
    mach_max: float = 2.6,
    pellet_diam_mm: float = 3.5,
    v0_mps: float = 820.0,
) -> dict[str, Any]:
    """Explain transonic bow-shock wave-drag wall using Singh et al. (2020) & Loth (2008)."""
    re_val = max(50.0, float(re))
    m_top = max(1.2, min(4.5, float(mach_max)))
    mach_arr = np.linspace(0.30, m_top, 60)
    re_arr = np.full_like(mach_arr, re_val)

    cd_singh = sphere_drag_singh_2020_array(re_arr, mach_arr)
    cd_loth = sphere_drag_loth_2008_array(mach_arr, re_arr)
    cd_base = np.full_like(mach_arr, float(cd_singh[1]))

    tau = np.linspace(0.0, 1.0, len(mach_arr))
    mu_deg = math.degrees(math.asin(1.0 / max(m_top, 1.01)))
    cd_sub = float(cd_singh[2])
    cd_peak = float(np.max(cd_singh))
    jump_pct = 100.0 * (cd_peak - cd_sub) / max(cd_sub, 1e-6)

    def _curve(vals: np.ndarray) -> dict[str, list[float]]:
        return {
            "tau": [round(float(u), 4) for u in tau],
            "t_s": [round(float(m), 3) for m in mach_arr],
            "x_m": [round(float(m), 3) for m in mach_arr],
            "y_m": [0.0 for _ in mach_arr],
            "z_m": [round(float(v), 4) for v in vals],
            "v_mps": [round(float(m * 340.3), 1) for m in mach_arr],
        }

    return {
        "mode": "transonic_shock",
        "title": "TRANSONIC BOW-SHOCK & THE WAVE-DRAG WALL (SINGH 2020)",
        "subtitle": f"Re={int(re_val):,} | Mach 0.30..{m_top:.1f} | Diam={pellet_diam_mm:.1f} mm @ v0={v0_mps:.0f} m/s",
        "visual_exaggeration": 1.0,
        "parameters": {"re": re_val, "mach_max": m_top, "pellet_diam_mm": float(pellet_diam_mm), "v0_mps": float(v0_mps)},
        "metrics": {
            "cd_subsonic_m04": round(cd_sub, 4),
            "cd_peak_supersonic": round(cd_peak, 4),
            "transonic_drag_jump_pct": round(jump_pct, 1),
            "mach_cone_deg_at_max": round(mu_deg, 2),
            "singh_global_l2_error": 7.6,
            "loth_global_l2_error": 12.1,
        },
        "trajectories": [
            {"id": "subsonic_flat", "label": "Constant Subsonic Baseline (No Shock)", "style": "baseline", "points": _curve(cd_base)},
            {"id": "singh_2020", "label": "Singh et al. (2020) Bow-Shock Cd(M, Re)", "style": "crimson", "points": _curve(cd_singh)},
            {"id": "loth_2008", "label": "Loth (2008) Compressible Cd(M, Re)", "style": "blue", "points": _curve(cd_loth)},
        ],
        "diagram": {
            "kind": "transonic_shock",
            "mach_max": round(m_top, 2),
            "mach_cone_deg": round(mu_deg, 2),
            "drag_jump_pct": round(jump_pct, 1),
        },
        "captions": [
            {"tau_start": 0.00, "tau_end": 0.25, "text": "TRANSONIC WAVE-DRAG WALL"},
            {"tau_start": 0.25, "tau_end": 0.55, "text": "AIR CANNOT CLEAR AHEAD NEAR MACH 1.0"},
            {"tau_start": 0.55, "tau_end": 0.80, "text": f"BOW SHOCK MULTIPLIES DRAG BY +{jump_pct:.0f}%"},
            {"tau_start": 0.80, "tau_end": 1.00, "text": f"MACH CONE ANGLE {mu_deg:.1f} DEG (SINGH L2=7.6)"},
        ],
    }


def run_mach_stem_explainer(
    w_tnt_kg: float = 25.0,
    hob_m: float = 8.0,
    max_range_m: float = 65.0,
    target_height_m: float = 1.5,
) -> dict[str, Any]:
    """Explain airburst shock coalescence and Mach-stem pressure amplification."""
    w_eff = max(0.5, float(w_tnt_kg))
    h_eff = max(1.0, float(hob_m))
    r_top = max(20.0, float(max_range_m))
    r_grid = np.linspace(2.0, r_top, 60)

    ps_free: list[float] = []
    ps_mach: list[float] = []
    h_tp_list: list[float] = []
    onset_r = float(r_top)

    for r_val in r_grid:
        ev = evaluate_airburst_mach_stem_blast(float(r_val), h_eff, w_eff, target_height_m=float(target_height_m))
        ps_free.append(float(ev["ps_free_air_kPa"]))
        ps_mach.append(float(ev["ps_mach_stem_kPa"]))
        h_tp_list.append(min(float(ev["triple_point_height_m"]), h_eff * 1.4))
        if bool(ev["in_mach_stem"]) and onset_r >= r_top and float(r_val) > 2.0:
            onset_r = float(r_val)

    tau = np.linspace(0.0, 1.0, len(r_grid))
    ratios = [pm / max(pf, 1e-6) for pm, pf in zip(ps_mach, ps_free)]
    peak_amp = max(ratios)
    ev_25 = evaluate_airburst_mach_stem_blast(min(25.0, r_top), h_eff, w_eff, target_height_m=float(target_height_m))

    def _blast_curve(z_vals: list[float]) -> dict[str, list[float]]:
        return {
            "tau": [round(float(u), 4) for u in tau],
            "t_s": [round(float(u * 0.15), 4) for u in tau],
            "x_m": [round(float(r), 2) for r in r_grid],
            "y_m": [0.0 for _ in r_grid],
            "z_m": [round(float(v), 3) for v in z_vals],
            "v_mps": [340.3 for _ in r_grid],
        }

    return {
        "mode": "mach_stem",
        "title": "AIRBURST MACH-STEM & TRIPLE-POINT SHOCK COALESCENCE",
        "subtitle": f"W={w_eff:.1f} kg TNT | HOB={h_eff:.1f} m | Target Height={target_height_m:.1f} m | Range 2..{r_top:.0f} m",
        "visual_exaggeration": 1.0,
        "parameters": {"w_tnt_kg": w_eff, "hob_m": h_eff, "max_range_m": r_top, "target_height_m": float(target_height_m)},
        "metrics": {
            "mach_stem_onset_range_m": round(onset_r, 1),
            "peak_amplification_ratio": round(peak_amp, 2),
            "ps_at_25m_free_kpa": round(float(ev_25["ps_free_air_kPa"]), 2),
            "ps_at_25m_mach_kpa": round(float(ev_25["ps_mach_stem_kPa"]), 2),
            "triple_point_at_max_m": round(h_tp_list[-1], 2),
        },
        "trajectories": [
            {"id": "free_air", "label": "Free-Air Spherical Incident Ps (kPa)", "style": "baseline", "points": _blast_curve(ps_free)},
            {"id": "mach_stem", "label": "Ground Mach-Stem Coalesced Ps (kPa)", "style": "crimson", "points": _blast_curve(ps_mach)},
            {"id": "triple_point", "label": "Triple-Point Height Track (x10 scale m)", "style": "amber", "points": _blast_curve([h * 10.0 for h in h_tp_list])},
        ],
        "diagram": {
            "kind": "mach_stem",
            "hob_m": h_eff,
            "onset_r_m": round(onset_r, 1),
            "triple_point_max_m": round(h_tp_list[-1], 2),
            "peak_amp": round(peak_amp, 2),
        },
        "captions": [
            {"tau_start": 0.00, "tau_end": 0.25, "text": "AIRBURST INCIDENT + REFLECTED SHOCK"},
            {"tau_start": 0.25, "tau_end": 0.55, "text": f"MACH STEM FORMS AT {onset_r:.1f} M GROUND RANGE"},
            {"tau_start": 0.55, "tau_end": 0.80, "text": "TRIPLE POINT RISES BEHIND MERGED SHOCK FRONT"},
            {"tau_start": 0.80, "tau_end": 1.00, "text": f"PEAK MACH-STEM AMPLIFICATION: {peak_amp:.2f}X"},
        ],
    }


def run_6dof_epicyclic_explainer(
    v0_mps: float = 827.0,
    elev_deg: float = 20.0,
    stable_twist_cal: float = 20.0,
    unstable_twist_cal: float = 42.0,
    max_t_s: float = 4.0,
) -> dict[str, Any]:
    """Compare gyroscopically stable (Sg > 1.3) vs under-spun tumbling (Sg < 1) 6-DoF flights."""
    from ammo_mc.six_dof import simulate_6dof_trajectory

    sim_s = simulate_6dof_trajectory(
        v0_mps=v0_mps,
        elev_deg=elev_deg,
        twist_cal_per_turn=stable_twist_cal,
        initial_yaw_rate_rad_s=0.05,
        initial_pitch_rate_rad_s=0.02,
        dt_s=0.004,
        max_t_s=max_t_s,
    )
    sim_u = simulate_6dof_trajectory(
        v0_mps=v0_mps,
        elev_deg=elev_deg,
        twist_cal_per_turn=unstable_twist_cal,
        initial_yaw_rate_rad_s=0.05,
        initial_pitch_rate_rad_s=0.02,
        dt_s=0.004,
        max_t_s=max_t_s,
    )

    def _resample_6dof(hist: dict[str, list[float]], n_pts: int = 80) -> dict[str, list[float]]:
        t = np.asarray(hist["t_s"], dtype=np.float64)
        tau = np.linspace(0.0, 1.0, n_pts)
        t_norm = (t - t[0]) / max(t[-1] - t[0], 1e-6)
        out: dict[str, list[float]] = {"tau": tau.tolist()}
        for k_src, k_dst in (("x_m", "x_m"), ("y_m", "y_m"), ("z_m", "z_m"), ("v_mps", "v_mps")):
            arr = np.asarray(hist[k_src], dtype=np.float64)
            out[k_dst] = np.interp(tau, t_norm, arr).tolist()
        out["t_s"] = np.interp(tau, t_norm, t).tolist()
        return out

    hs = sim_s["history"]
    hu = sim_u["history"]
    range_loss_m = float(sim_s["final_range_m"] - sim_u["final_range_m"])
    return {
        "mode": "6dof_epicyclic",
        "title": "6-DoF Epicyclic Nutation & Spin Stability (STANAG 4355)",
        "subtitle": f"155mm rigid-body RK4 | Twist 1:{stable_twist_cal:.0f} (Sg={sim_s['muzzle_sg']:.2f}) vs 1:{unstable_twist_cal:.0f} (Sg={sim_u['muzzle_sg']:.2f})",
        "metrics": {
            "stable_muzzle_sg": round(float(sim_s["muzzle_sg"]), 2),
            "unstable_muzzle_sg": round(float(sim_u["muzzle_sg"]), 2),
            "stable_max_aoa_deg": round(float(sim_s["max_total_aoa_deg"]), 2),
            "unstable_max_aoa_deg": round(float(sim_u["max_total_aoa_deg"]), 2),
            "range_loss_m": round(range_loss_m, 1),
        },
        "trajectories": [
            {"id": "stable", "label": f"Stable 1:{stable_twist_cal:.0f} (Sg={sim_s['muzzle_sg']:.2f})", "style": "blue", "points": _resample_6dof(hs)},
            {"id": "unstable", "label": f"Under-Spun 1:{unstable_twist_cal:.0f} (Sg={sim_u['muzzle_sg']:.2f})", "style": "crimson", "points": _resample_6dof(hu)},
        ],
        "diagram": {
            "kind": "epicyclic",
            "stable_alpha_deg": [round(float(v), 3) for v in hs["alpha_deg"][:100]],
            "stable_beta_deg": [round(float(v), 3) for v in hs["beta_deg"][:100]],
            "unstable_alpha_deg": [round(float(v), 3) for v in hu["alpha_deg"][:100]],
            "unstable_beta_deg": [round(float(v), 3) for v in hu["beta_deg"][:100]],
        },
        "captions": [
            {"tau_start": 0.00, "tau_end": 0.25, "text": "MUZZLE TIP-OFF INDUCES NUTATION & PRECESSION"},
            {"tau_start": 0.25, "tau_end": 0.55, "text": f"STABLE 1:{stable_twist_cal:.0f} (Sg={sim_s['muzzle_sg']:.2f}) DAMPS TO REPOSE"},
            {"tau_start": 0.55, "tau_end": 0.80, "text": f"UNDER-SPUN 1:{unstable_twist_cal:.0f} (Sg={sim_u['muzzle_sg']:.2f}) DIVERGES"},
            {"tau_start": 0.80, "tau_end": 1.00, "text": f"HIGH-YAW DRAG LOSS: {abs(range_loss_m):.1f} M IN {max_t_s:.1f} S"},
        ],
    }


def run_drone_intercept_killchain_explainer(
    drone_model: str = "fpv_7in_18cm_pg7m",
    approach_speed_mps: float = 32.0,
    dive_angle_deg: float = 25.0,
    intercept_range_m: float = 48.0,
    intercept_altitude_m: float = 22.0,
    weapon_type: str = "12g_shotgun_array",
) -> dict[str, Any]:
    """Contrast safe early intercept vs late dead-drone ballistic carry into a protected asset."""
    from ammo_mc.cuas_drone_ops import compute_coupled_drone_attitude, evaluate_dead_drone_carry

    safe_carry = evaluate_dead_drone_carry(
        intercept_range_m=intercept_range_m,
        intercept_altitude_m=intercept_altitude_m,
        approach_speed_mps=approach_speed_mps,
        dive_angle_deg=dive_angle_deg,
        drone_model=drone_model,
    )
    r_min_safe = float(safe_carry["min_safe_intercept_range_m"])
    late_r = max(8.0, min(r_min_safe * 0.52, intercept_range_m * 0.45))
    late_z = max(4.0, late_r * math.tan(math.radians(max(5.0, dive_angle_deg))))
    late_carry = evaluate_dead_drone_carry(
        intercept_range_m=late_r,
        intercept_altitude_m=late_z,
        approach_speed_mps=approach_speed_mps,
        dive_angle_deg=dive_angle_deg,
        drone_model=drone_model,
    )

    vx = -float(approach_speed_mps) * math.cos(math.radians(dive_angle_deg))
    vz = -float(approach_speed_mps) * math.sin(math.radians(dive_angle_deg))
    att = compute_coupled_drone_attitude(vx, 0.0, vz, ax_mps2=-3.0, ay_mps2=0.0, az_mps2=0.0)

    def _to_pts(xs: list[float], zs: list[float], ts: list[float]) -> dict[str, list[float]]:
        n = max(2, len(xs))
        src = np.linspace(0.0, 1.0, n)
        tau = np.linspace(0.0, 1.0, 60)
        return {
            "tau": [round(float(u), 4) for u in tau],
            "t_s": [round(float(u), 4) for u in np.interp(tau, src, ts)],
            "x_m": [round(float(u), 3) for u in np.interp(tau, src, xs)],
            "y_m": [0.0 for _ in tau],
            "z_m": [round(float(max(0.0, u)), 3) for u in np.interp(tau, src, zs)],
            "v_mps": [round(float(approach_speed_mps), 2) for _ in tau],
        }

    dive_rad = math.radians(max(5.0, dive_angle_deg))
    r_start = max(intercept_range_m + 30.0, r_min_safe + 35.0)
    inc_x = np.linspace(r_start, 0.0, 40).tolist()
    inc_z = [max(0.0, x * math.tan(dive_rad)) for x in inc_x]
    inc_t = np.linspace(0.0, r_start / max(1.0, approach_speed_mps), 40).tolist()

    return {
        "mode": "drone_intercept_killchain",
        "title": "Drone Intercept Kill Chain & Dead-Drone Carry Cutoff",
        "subtitle": f"{drone_model} | {approach_speed_mps:.0f} m/s @ {dive_angle_deg:.0f}° dive | R_min,safe = {r_min_safe:.1f} m",
        "metrics": {
            "r_min_safe_m": round(r_min_safe, 1),
            "safe_carry_m": round(float(safe_carry["carry_ground_distance_m"]), 1),
            "blast_standoff_m": round(float(safe_carry["warhead_blast_safe_radius_m"]), 1),
            "coupled_pitch_deg": round(float(att["pitch_deg"]), 1),
            "late_kill_survives": "YES" if late_carry["asset_survived"] else "NO (DEBRIS/BLAST HIT)",
        },
        "trajectories": [
            {"id": "incoming", "label": "Incoming FPV Dive Path", "style": "baseline", "points": _to_pts(inc_x, inc_z, inc_t)},
            {"id": "safe_carry", "label": f"Safe Early Kill ({intercept_range_m:.0f}m — Clears Asset)", "style": "blue", "points": _to_pts(safe_carry["trajectory"]["x_m"], safe_carry["trajectory"]["z_m"], safe_carry["trajectory"]["t_s"])},
            {"id": "late_carry", "label": f"Late Kill ({late_r:.0f}m — Carry Hits Asset)", "style": "crimson", "points": _to_pts(late_carry["trajectory"]["x_m"], late_carry["trajectory"]["z_m"], late_carry["trajectory"]["t_s"])},
        ],
        "diagram": {
            "r_min_safe_m": r_min_safe,
            "r_max_eff_m": 65.0 if weapon_type == "12g_shotgun_array" else 350.0,
            "blast_r_m": float(safe_carry["warhead_blast_safe_radius_m"]),
            "safe_x_m": safe_carry["trajectory"]["x_m"],
            "safe_z_m": safe_carry["trajectory"]["z_m"],
            "late_x_m": late_carry["trajectory"]["x_m"],
            "late_z_m": late_carry["trajectory"]["z_m"],
        },
        "captions": [
            {"tau_start": 0.00, "tau_end": 0.28, "text": f"FAST FPV DIVING @ {approach_speed_mps:.0f} m/s (PITCH {att['pitch_deg']:.0f}°)"},
            {"tau_start": 0.28, "tau_end": 0.56, "text": f"DEAD-DRONE CARRY + BLAST CUTOFF = {r_min_safe:.1f} M"},
            {"tau_start": 0.56, "tau_end": 0.80, "text": f"KILL AT {intercept_range_m:.0f} M: {'CLEARS ASSET' if safe_carry['asset_survived'] else 'CLOSE MARGIN'}"},
            {"tau_start": 0.80, "tau_end": 1.00, "text": f"KILL AT {late_r:.0f} M: DEAD WARHEAD STILL HITS TARGET"},
        ],
    }


def run_physics_explainer(mode: str = "eotvos", **kwargs: Any) -> dict[str, Any]:
    """Dispatch to one of the eight solver-grounded visual explainers."""
    m = str(mode).strip().lower()
    if m == "eotvos":
        return run_eotvos_duel_explainer(**kwargs)
    if m == "coriolis":
        return run_coriolis_hemisphere_explainer(**kwargs)
    if m == "magnus":
        return run_magnus_spin_drift_explainer(**kwargs)
    if m in ("cuas_lead", "cuas"):
        return run_cuas_lead_shotcloud_explainer(**kwargs)
    if m in ("transonic_shock", "shock"):
        return run_transonic_shock_explainer(**kwargs)
    if m in ("mach_stem", "airburst"):
        return run_mach_stem_explainer(**kwargs)
    if m in ("6dof_epicyclic", "epicyclic", "6dof"):
        return run_6dof_epicyclic_explainer(**kwargs)
    if m in ("drone_intercept_killchain", "killchain", "dead_drone"):
        return run_drone_intercept_killchain_explainer(**kwargs)
    raise ValueError(f"Unknown explainer mode '{mode}'. Valid modes: {EXPLAINER_MODES}")


def _add_earth_diagram_plotly(fig: go.Figure, diag: dict[str, Any], is_eotvos: bool) -> None:
    """Populate a high-contrast 2D rotating Earth latitude schematic."""
    theta = np.linspace(0.0, 2.0 * np.pi, 120)
    fig.add_trace(go.Scatter(x=np.cos(theta), y=np.sin(theta), mode="lines", line=dict(color="#E2E8F0", width=2.2), showlegend=False))
    for lat in (-60, -30, 0, 30, 60):
        y_l = math.sin(math.radians(lat))
        x_w = math.cos(math.radians(lat))
        spd = round(1674.4 * x_w)
        fig.add_trace(go.Scatter(x=[-x_w, x_w], y=[y_l, y_l], mode="lines", line=dict(color="#475569", width=1, dash="dot"), showlegend=False))
        fig.add_annotation(x=0.0, y=y_l + 0.04, text=f"{spd:,} km/h", showarrow=False, font=dict(color="#CBD5E1", size=10))

    lat_cur = float(diag.get("latitude_deg", 45.0))
    y_cur = math.sin(math.radians(lat_cur))
    x_cur = math.cos(math.radians(lat_cur))
    fig.add_trace(go.Scatter(x=[-x_cur, x_cur], y=[y_cur, y_cur], mode="lines", line=dict(color="#38BDF8", width=2.5), showlegend=False))
    if is_eotvos:
        fig.add_annotation(x=x_cur * 0.72, y=y_cur + 0.14, ax=0.0, ay=y_cur, xref="x", yref="y", axref="x", ayref="y", arrowcolor=_CRIMSON, arrowwidth=2.5, text=f"EAST (+{diag.get('east_delta_m', 0):+.1f} m)", font=dict(color=_CRIMSON, size=11))
        fig.add_annotation(x=-x_cur * 0.72, y=y_cur - 0.14, ax=0.0, ay=y_cur, xref="x", yref="y", axref="x", ayref="y", arrowcolor=_AMBER, arrowwidth=2.0, text="WEST (shorter)", font=dict(color=_AMBER, size=11))
    else:
        fig.add_annotation(x=0.45, y=y_cur + 0.15, ax=0.0, ay=y_cur, xref="x", yref="y", axref="x", ayref="y", arrowcolor=_CRIMSON, arrowwidth=2.5, text=f"North ({diag.get('north_drift_m', 0):+.1f} m)", font=dict(color=_CRIMSON, size=11))
        fig.add_annotation(x=-0.45, y=-y_cur + 0.15, ax=0.0, ay=-y_cur, xref="x", yref="y", axref="x", ayref="y", arrowcolor=_BLUE_ACCENT, arrowwidth=2.5, text=f"South ({diag.get('south_drift_m', 0):+.1f} m)", font=dict(color=_BLUE_ACCENT, size=11))

    fig.update_layout(
        title="2D Physical Mechanism: Rotating Reference Frame",
        xaxis=dict(visible=False, range=[-1.45, 1.45]),
        yaxis=dict(visible=False, range=[-1.25, 1.25], scaleanchor="x"),
        paper_bgcolor=_PANEL_DARK,
        plot_bgcolor=_BG_DARK,
        font=dict(color="#F8FAFC"),
        height=380,
        margin=dict(l=10, r=10, t=42, b=10),
    )


def build_explainer_plotly_figures(result: dict[str, Any]) -> dict[str, go.Figure]:
    """Build synchronized Monochrome + Crimson-Red 3D trajectory & 2D physics diagram figures."""
    mode = result["mode"]
    fig3d = go.Figure()

    all_x: list[float] = []
    all_y: list[float] = []
    style_map = {
        "baseline": dict(color=_BASE_GRAY, width=3, dash="dash"),
        "crimson": dict(color=_CRIMSON, width=6, dash="solid"),
        "amber": dict(color=_AMBER, width=4.5, dash="solid"),
        "blue": dict(color=_BLUE_ACCENT, width=4.5, dash="solid"),
    }
    for tr in result["trajectories"]:
        pts = tr["points"]
        all_x.extend(pts["x_m"])
        all_y.extend(pts["y_m"])
        st_cfg = style_map.get(tr["style"], style_map["crimson"])
        fig3d.add_trace(
            go.Scatter3d(
                x=pts["x_m"],
                y=pts["y_m"],
                z=pts["z_m"],
                mode="lines",
                name=tr["label"],
                line=st_cfg,
            )
        )
        fig3d.add_trace(
            go.Scatter3d(
                x=[pts["x_m"][-1]],
                y=[pts["y_m"][-1]],
                z=[pts["z_m"][-1]],
                mode="markers",
                name=f"{tr['id']} impact",
                showlegend=False,
                marker=dict(size=5.5, color=st_cfg["color"]),
            )
        )

    if mode == "cuas_lead" and result.get("pellets"):
        for outcome, col, lbl in (
            ("perforate", _CRIMSON, "Pellets Perforating CFRP"),
            ("ricochet", _AMBER, "Pellets Ricocheting (<V50)"),
            ("miss", "#475569", "Pattern Spread Misses"),
        ):
            sub = [p for p in result["pellets"] if p["outcome"] == outcome]
            if sub:
                rx: list[float | None] = []
                ry: list[float | None] = []
                rz: list[float | None] = []
                for p in sub:
                    rx.extend([0.0, p["x_end"], None])
                    ry.extend([0.0, p["y_end"], None])
                    rz.extend([10.0, p["z_end"], None])
                fig3d.add_trace(
                    go.Scatter3d(
                        x=rx,
                        y=ry,
                        z=rz,
                        mode="lines",
                        name=lbl,
                        line=dict(color=col, width=2.2 if outcome == "miss" else 3.5),
                    )
                )

    x_max = max(max(all_x, default=100.0), 10.0)
    y_span = max(max((abs(y) for y in all_y), default=1.0) * 1.3, x_max * 0.12)
    gx = np.linspace(0.0, x_max, 10)
    gy = np.linspace(-y_span, y_span, 10)
    gxx, gyy = np.meshgrid(gx, gy)
    fig3d.add_trace(
        go.Surface(
            x=gxx,
            y=gyy,
            z=np.zeros_like(gxx),
            showscale=False,
            opacity=0.22,
            colorscale=[[0, "#1E293B"], [1, "#334155"]],
            name="Ground Grid",
        )
    )

    fig3d.update_layout(
        title=result["title"],
        paper_bgcolor=_BG_DARK,
        plot_bgcolor=_BG_DARK,
        font=dict(color="#F8FAFC"),
        height=460,
        margin=dict(l=0, r=0, t=42, b=0),
        legend=dict(orientation="h", yanchor="bottom", y=0.01, bgcolor="rgba(15,23,42,0.7)"),
        scene=dict(
            bgcolor=_BG_DARK,
            xaxis=dict(title="Downrange (m)", gridcolor=_GRID_GRAY, backgroundcolor=_BG_DARK),
            yaxis=dict(title="Crossrange Right+ (m)", gridcolor=_GRID_GRAY, backgroundcolor=_BG_DARK),
            zaxis=dict(title="Altitude (m)", gridcolor=_GRID_GRAY, backgroundcolor=_BG_DARK),
        ),
    )

    fig2d = go.Figure()
    diag = result["diagram"]
    if mode in ("eotvos", "coriolis"):
        _add_earth_diagram_plotly(fig2d, diag, is_eotvos=(mode == "eotvos"))
    elif mode == "magnus":
        th = np.linspace(0.0, 2.0 * np.pi, 80)
        fig2d.add_trace(go.Scatter(x=0.35 * np.cos(th), y=0.35 * np.sin(th), mode="lines", fill="toself", fillcolor="#1E293B", line=dict(color="#F8FAFC", width=2.5), name="Spinning Projectile"))
        for y_off, col in ((-0.7, "#94A3B8"), (-0.5, "#94A3B8"), (0.5, _CRIMSON), (0.7, _CRIMSON)):
            xs = np.linspace(-1.4, 1.4, 40)
            ys = y_off - 0.14 * np.exp(-2.5 * xs * xs) * np.sign(y_off)
            fig2d.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=col, width=2), showlegend=False))
        sign = 1.0 if diag.get("twist_direction", "RH") == "RH" else -1.0
        fig2d.add_annotation(x=0.0, y=-0.95 * sign, ax=0.0, ay=0.0, xref="x", yref="y", axref="x", ayref="y", arrowcolor=_CRIMSON, arrowwidth=3.5, text=f"Magnus + Yaw Lift -> {diag.get('spin_drift_m', 0):+.2f} m", font=dict(color=_CRIMSON, size=12))
        fig2d.update_layout(
            title="2D Physical Mechanism: Asymmetric Airflow & Magnus",
            xaxis=dict(visible=False, range=[-1.5, 1.5]),
            yaxis=dict(visible=False, range=[-1.2, 1.2], scaleanchor="x"),
            paper_bgcolor=_PANEL_DARK,
            plot_bgcolor=_BG_DARK,
            font=dict(color="#F8FAFC"),
            height=380,
            margin=dict(l=10, r=10, t=42, b=10),
        )
    elif mode == "transonic_shock":
        m_val = max(1.05, float(diag.get("mach_max", 2.4)))
        mu_rad = math.asin(1.0 / m_val)
        ray_x = np.linspace(0.0, 1.4, 30)
        fig2d.add_trace(go.Scatter(x=[0.0], y=[0.0], mode="markers", marker=dict(size=12, color="#F8FAFC"), name="Sphere Nose"))
        fig2d.add_trace(go.Scatter(x=ray_x, y=ray_x * math.tan(mu_rad), mode="lines", line=dict(color=_CRIMSON, width=3), name=f"Mach Cone (+{diag.get('mach_cone_deg', 25):.1f} deg)"))
        fig2d.add_trace(go.Scatter(x=ray_x, y=-ray_x * math.tan(mu_rad), mode="lines", line=dict(color=_CRIMSON, width=3), showlegend=False))
        fig2d.add_annotation(x=0.75, y=0.0, ax=0.1, ay=0.0, xref="x", yref="y", axref="x", ayref="y", arrowcolor=_BLUE_ACCENT, text=f"M = {m_val:.1f} (+{diag.get('drag_jump_pct', 0):.0f}% Cd)", font=dict(color=_BLUE_ACCENT, size=11))
        fig2d.update_layout(
            title="2D Shock Geometry: Mach Cone mu = arcsin(1/M)",
            xaxis=dict(visible=False, range=[-0.2, 1.5]),
            yaxis=dict(visible=False, range=[-1.0, 1.0], scaleanchor="x"),
            paper_bgcolor=_PANEL_DARK,
            plot_bgcolor=_BG_DARK,
            font=dict(color="#F8FAFC"),
            height=380,
            margin=dict(l=10, r=10, t=42, b=10),
        )
    elif mode == "mach_stem":
        hob = float(diag.get("hob_m", 8.0))
        r_on = float(diag.get("onset_r_m", 10.0))
        h_tp = float(diag.get("triple_point_max_m", 4.0))
        fig2d.add_trace(go.Scatter(x=[0.0], y=[hob], mode="markers", marker=dict(size=12, color=_CRIMSON), name="Airburst (HOB)"))
        fig2d.add_trace(go.Scatter(x=[0.0, r_on], y=[hob, 0.0], mode="lines", line=dict(color=_BASE_GRAY, width=2, dash="dot"), name="Incident Wave"))
        fig2d.add_trace(go.Scatter(x=[r_on, r_on * 2.4], y=[0.0, h_tp], mode="lines+markers", line=dict(color=_AMBER, width=3), name="Triple Point Path"))
        fig2d.add_trace(go.Scatter(x=[r_on * 2.4, r_on * 2.4], y=[0.0, h_tp], mode="lines", line=dict(color=_CRIMSON, width=4.5), name=f"Mach Stem ({diag.get('peak_amp', 1.8):.2f}x Ps)"))
        fig2d.update_layout(
            title="2D Shock Geometry: Ground Mach-Stem Coalescence",
            xaxis=dict(title="Ground Range (m)", gridcolor=_GRID_GRAY),
            yaxis=dict(title="Height Above Ground (m)", gridcolor=_GRID_GRAY),
            paper_bgcolor=_PANEL_DARK,
            plot_bgcolor=_BG_DARK,
            font=dict(color="#F8FAFC"),
            height=380,
            margin=dict(l=40, r=15, t=42, b=35),
        )
    elif mode == "6dof_epicyclic":
        fig2d.add_trace(go.Scatter(x=diag.get("stable_beta_deg", []), y=diag.get("stable_alpha_deg", []), mode="lines", line=dict(color=_BLUE_ACCENT, width=2.5), name="Stable (Sg > 1)"))
        fig2d.add_trace(go.Scatter(x=diag.get("unstable_beta_deg", []), y=diag.get("unstable_alpha_deg", []), mode="lines", line=dict(color=_CRIMSON, width=2.5), name="Under-Spun (Sg < 1)"))
        fig2d.update_layout(
            title="2D Epicyclic Pitch (α) vs. Yaw (β) Nutation Rosette",
            xaxis=dict(title="Sideslip / Yaw Angle β (deg)", gridcolor=_GRID_GRAY),
            yaxis=dict(title="Angle of Attack α (deg)", gridcolor=_GRID_GRAY),
            paper_bgcolor=_PANEL_DARK,
            plot_bgcolor=_BG_DARK,
            font=dict(color="#F8FAFC"),
            height=380,
            margin=dict(l=40, r=15, t=42, b=35),
        )
    elif mode == "drone_intercept_killchain":
        r_min = float(diag.get("r_min_safe_m", 25.0))
        r_max = float(diag.get("r_max_eff_m", 65.0))
        fig2d.add_vrect(x0=0.0, x1=r_min, fillcolor="rgba(239,68,68,0.22)", line_width=0, annotation_text="R_min,safe Cutoff", annotation_position="top left")
        fig2d.add_vrect(x0=r_min, x1=max(r_min + 5.0, r_max), fillcolor="rgba(56,189,248,0.12)", line_width=0, annotation_text="Safe Intercept Corridor", annotation_position="top right")
        fig2d.add_trace(go.Scatter(x=diag.get("safe_x_m", []), y=diag.get("safe_z_m", []), mode="lines", line=dict(color=_BLUE_ACCENT, width=3.0), name="Safe Early Kill Carry"))
        fig2d.add_trace(go.Scatter(x=diag.get("late_x_m", []), y=diag.get("late_z_m", []), mode="lines", line=dict(color=_CRIMSON, width=3.0), name="Late Kill (Hits Asset)"))
        fig2d.update_layout(
            title=f"Range vs Altitude: Dead-Drone Carry Cutoff (R_min,safe = {r_min:.1f} m)",
            xaxis=dict(title="Distance From Protected Asset (m)", gridcolor=_GRID_GRAY),
            yaxis=dict(title="Altitude AGL (m)", gridcolor=_GRID_GRAY),
            paper_bgcolor=_PANEL_DARK,
            plot_bgcolor=_BG_DARK,
            font=dict(color="#F8FAFC"),
            height=380,
            margin=dict(l=40, r=15, t=42, b=35),
        )
    else:
        r_m = float(diag["range_m"])
        miss_m = float(diag["zero_lead_miss_m"])
        fig2d.add_trace(go.Scatter(x=[0.0, r_m], y=[0.0, 0.0], mode="lines+markers", name="Zero-Lead Aim (Miss)", line=dict(color=_BASE_GRAY, width=2.5, dash="dash")))
        fig2d.add_trace(go.Scatter(x=[0.0, r_m], y=[0.0, miss_m], mode="lines+markers", name="Lead Vector (Hit)", line=dict(color=_CRIMSON, width=3.5)))
        fig2d.add_trace(go.Scatter(x=[r_m, r_m], y=[0.0, miss_m], mode="lines+markers", name="Drone Motion During TOF", line=dict(color=_AMBER, width=3.0)))
        fig2d.update_layout(
            title=f"Top-Down Intercept Triangle (Lead +{diag['lead_deg']:.1f} deg)",
            xaxis=dict(title="Range (m)", gridcolor=_GRID_GRAY),
            yaxis=dict(title="Lateral Drone Motion (m)", gridcolor=_GRID_GRAY),
            paper_bgcolor=_PANEL_DARK,
            plot_bgcolor=_BG_DARK,
            font=dict(color="#F8FAFC"),
            height=380,
            margin=dict(l=40, r=15, t=42, b=35),
        )

    return {"main_3d": fig3d, "inset_2d": fig2d}


def export_explainer_html(result: dict[str, Any], aspect: str = "16:9") -> str:
    """Export a zero-CDN interactive HTML5 canvas animation with Ballistic.exe aesthetics."""
    asp = "9:16" if str(aspect).strip() == "9:16" else "16:9"
    cw, ch = (480, 854) if asp == "9:16" else (960, 540)
    payload_json = json.dumps(
        {
            "title": result["title"],
            "subtitle": result["subtitle"],
            "mode": result["mode"],
            "metrics": result["metrics"],
            "trajectories": result["trajectories"],
            "captions": result["captions"],
            "diagram": result["diagram"],
        }
    )
    title_esc = html.escape(str(result["title"]))
    sub_esc = html.escape(str(result["subtitle"]))
    kpi_items = "".join(
        f"<div class='kpi'><span>{html.escape(str(k))}</span><b>{html.escape(str(v))}</b></div>"
        for k, v in list(result["metrics"].items())[:4]
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>{title_esc}</title>
<style>
  :root {{ --bg:#070a10; --card:#101622; --ink:#f8fafc; --muted:#94a3b8; --crimson:#ef4444; --yellow:#facc15; --line:#1e293b; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; padding:14px; background:var(--bg); color:var(--ink); font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; display:flex; flex-direction:column; align-items:center; }}
  .frame {{ width:100%; max-width:{cw}px; background:var(--card); border:1px solid var(--line); border-radius:12px; overflow:hidden; box-shadow:0 20px 50px rgba(0,0,0,0.65); }}
  .hdr {{ padding:10px 14px; border-bottom:1px solid var(--line); display:flex; justify-content:space-between; align-items:center; gap:8px; flex-wrap:wrap; }}
  .hdr h1 {{ margin:0; font-size:0.95rem; letter-spacing:0.04em; color:#f8fafc; }}
  .hdr small {{ color:var(--muted); font-size:0.75rem; }}
  canvas {{ width:100%; height:auto; display:block; background:#090d14; }}
  .hud {{ display:flex; align-items:center; gap:10px; padding:10px 14px; border-top:1px solid var(--line); background:#0b101b; }}
  button {{ background:#1e293b; color:#f8fafc; border:1px solid #334155; padding:5px 11px; border-radius:6px; cursor:pointer; font-size:0.78rem; font-weight:600; }}
  button:hover {{ border-color:var(--crimson); color:#fff; }}
  .track {{ flex:1; position:relative; height:22px; display:flex; align-items:center; }}
  input[type=range] {{ width:100%; accent-color:var(--crimson); cursor:pointer; }}
  .kpis {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(130px,1fr)); gap:6px; padding:8px 14px 12px; background:#0b101b; border-top:1px solid var(--line); }}
  .kpi {{ background:#111827; border:1px solid #1f2937; border-radius:6px; padding:6px 8px; }}
  .kpi span {{ display:block; font-size:0.65rem; color:var(--muted); text-transform:uppercase; }}
  .kpi b {{ font-size:0.86rem; color:#f8fafc; }}
</style>
</head>
<body>
<div class="frame">
  <div class="hdr">
    <div><h1>{title_esc}</h1><small>{sub_esc}</small></div>
    <small>ammo-mc Visual Explainer ({asp})</small>
  </div>
  <canvas id="stage" width="{cw}" height="{ch}"></canvas>
  <div class="hud">
    <button id="playBtn">Pause</button>
    <button id="restartBtn">Restart</button>
    <button id="recBtn" title="Record one 5.5s cycle locally via MediaRecorder">Record .webm</button>
    <span style="color:#ef4444;font-size:0.85rem;">&#9670;</span>
    <div class="track"><input id="scrubber" type="range" min="0" max="1000" value="0" /></div>
    <span style="color:#94a3b8;font-size:0.85rem;">&#9671;</span>
    <small id="tauLbl" style="color:#cbd5e1;min-width:44px;text-align:right;">0%</small>
  </div>
  <div class="kpis">{kpi_items}</div>
</div>
<script>
const DATA = {payload_json};
const canvas = document.getElementById('stage');
const ctx = canvas.getContext('2d');
const scrubber = document.getElementById('scrubber');
const playBtn = document.getElementById('playBtn');
const restartBtn = document.getElementById('restartBtn');
const recBtn = document.getElementById('recBtn');
const tauLbl = document.getElementById('tauLbl');

let tau = 0.0, playing = true, lastTs = null;
const colors = {{ baseline: '#94a3b8', crimson: '#ef4444', amber: '#f59e0b', blue: '#38bdf8' }};

let xMin = 0, xMax = 1, yAbs = 1, zMin = 0, zMax = 1;
for (const tr of DATA.trajectories) {{
  for (let i = 0; i < tr.points.x_m.length; i++) {{
    xMax = Math.max(xMax, tr.points.x_m[i]);
    yAbs = Math.max(yAbs, Math.abs(tr.points.y_m[i]));
    zMax = Math.max(zMax, tr.points.z_m[i]);
  }}
}}

function proj(x, y, z) {{
  const W = canvas.width, H = canvas.height;
  const padX = W * 0.10, padY = H * 0.22;
  const u = (x - xMin) / Math.max(xMax - xMin, 1);
  const latShift = (y / Math.max(yAbs, 1e-3)) * 0.14;
  const px = padX + u * (W - 2 * padX) + latShift * W * 0.35;
  const py = (H - padY) - (z / Math.max(zMax, 1)) * (H * 0.50) + (y / Math.max(yAbs, 1e-3)) * (H * 0.08);
  return [px, py];
}}

function drawInset() {{
  const W = canvas.width, H = canvas.height;
  const r = Math.min(W, H) * 0.11;
  const cx = W - r - 24, cy = r + 24;
  ctx.save();
  ctx.fillStyle = 'rgba(15,23,42,0.88)';
  ctx.strokeStyle = '#334155';
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.arc(cx, cy, r + 10, 0, Math.PI * 2);
  ctx.fill(); ctx.stroke();
  ctx.strokeStyle = '#e2e8f0';
  ctx.beginPath(); ctx.arc(cx, cy, r * 0.78, 0, Math.PI * 2); ctx.stroke();
  ctx.strokeStyle = '#ef4444'; ctx.lineWidth = 2.5;
  ctx.beginPath(); ctx.moveTo(cx - r * 0.45, cy); ctx.lineTo(cx + r * 0.55, cy - r * 0.22); ctx.stroke();
  ctx.fillStyle = '#cbd5e1'; ctx.font = 'bold 10px sans-serif'; ctx.textAlign = 'center';
  ctx.fillText(DATA.mode.toUpperCase() + ' VECTOR', cx, cy + r + 4);
  ctx.restore();
}}

function render() {{
  const W = canvas.width, H = canvas.height;
  ctx.fillStyle = '#090d14';
  ctx.fillRect(0, 0, W, H);

  // Monochrome stippled/perspective ground lines
  ctx.strokeStyle = '#1e293b';
  ctx.lineWidth = 1;
  for (let i = 0; i <= 10; i++) {{
    const p1 = proj((xMax * i) / 10, -yAbs, 0), p2 = proj((xMax * i) / 10, yAbs, 0);
    ctx.beginPath(); ctx.moveTo(p1[0], p1[1]); ctx.lineTo(p2[0], p2[1]); ctx.stroke();
  }}
  for (let j = -2; j <= 2; j++) {{
    const p1 = proj(0, (yAbs * j) / 2, 0), p2 = proj(xMax, (yAbs * j) / 2, 0);
    ctx.beginPath(); ctx.moveTo(p1[0], p1[1]); ctx.lineTo(p2[0], p2[1]); ctx.stroke();
  }}

  for (const tr of DATA.trajectories) {{
    const pts = tr.points;
    const nCut = Math.max(2, Math.floor(tau * (pts.x_m.length - 1)) + 1);
    ctx.save();
    ctx.strokeStyle = colors[tr.style] || '#ef4444';
    ctx.lineWidth = tr.style === 'crimson' ? 4.2 : (tr.style === 'baseline' ? 2.0 : 3.0);
    if (tr.style === 'baseline') ctx.setLineDash([6, 5]);
    ctx.beginPath();
    for (let i = 0; i < nCut; i++) {{
      const p = proj(pts.x_m[i], pts.y_m[i], pts.z_m[i]);
      if (i === 0) ctx.moveTo(p[0], p[1]); else ctx.lineTo(p[0], p[1]);
    }}
    ctx.stroke();
    const tip = proj(pts.x_m[nCut - 1], pts.y_m[nCut - 1], pts.z_m[nCut - 1]);
    ctx.fillStyle = colors[tr.style] || '#ef4444';
    ctx.beginPath(); ctx.arc(tip[0], tip[1], tr.style === 'crimson' ? 5.5 : 4, 0, Math.PI * 2); ctx.fill();
    ctx.restore();
  }}

  drawInset();

  // Centered bold yellow Ballistic.exe caption with black outline
  let cap = DATA.captions[0]?.text || '';
  for (const c of DATA.captions) {{
    if (tau >= c.tau_start && tau <= c.tau_end + 1e-6) cap = c.text;
  }}
  ctx.save();
  ctx.font = `900 ${{Math.round(W * 0.036)}}px sans-serif`;
  ctx.textAlign = 'center';
  ctx.lineWidth = 6;
  ctx.strokeStyle = '#000000';
  ctx.strokeText(cap, W / 2, H * 0.14);
  ctx.fillStyle = '#facc15';
  ctx.fillText(cap, W / 2, H * 0.14);
  ctx.restore();
}}

function step(ts) {{
  if (lastTs === null) lastTs = ts;
  const dt = (ts - lastTs) / 1000.0;
  lastTs = ts;
  if (playing) {{
    tau += dt / 5.5;
    if (tau > 1.0) tau = 0.0;
    scrubber.value = Math.round(tau * 1000);
  }}
  tauLbl.textContent = `${{Math.round(tau * 100)}}%`;
  render();
  requestAnimationFrame(step);
}}

playBtn.onclick = () => {{ playing = !playing; playBtn.textContent = playing ? 'Pause' : 'Play'; }};
restartBtn.onclick = () => {{ tau = 0.0; playing = true; playBtn.textContent = 'Pause'; }};
recBtn.onclick = () => {{
  if (!canvas.captureStream || typeof MediaRecorder === 'undefined') {{
    recBtn.textContent = 'WebM Unsupported';
    return;
  }}
  try {{
    const stream = canvas.captureStream(30);
    const mime = MediaRecorder.isTypeSupported('video/webm;codecs=vp9') ? 'video/webm;codecs=vp9' : 'video/webm';
    const recorder = new MediaRecorder(stream, {{ mimeType: mime }});
    const chunks = [];
    recorder.ondataavailable = (ev) => {{ if (ev.data && ev.data.size > 0) chunks.push(ev.data); }};
    recorder.onstop = () => {{
      const blob = new Blob(chunks, {{ type: 'video/webm' }});
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = 'ammo_mc_' + DATA.mode + '.webm';
      a.click();
      URL.revokeObjectURL(url);
      recBtn.textContent = 'Record .webm';
      recBtn.disabled = false;
    }};
    tau = 0.0;
    playing = true;
    playBtn.textContent = 'Pause';
    recBtn.disabled = true;
    recBtn.textContent = 'Recording 5.5s...';
    recorder.start();
    setTimeout(() => recorder.stop(), 5500);
  }} catch (err) {{
    recBtn.textContent = 'Record Failed';
    recBtn.disabled = false;
  }}
}};
scrubber.oninput = (e) => {{ playing = false; playBtn.textContent = 'Play'; tau = Number(e.target.value) / 1000.0; }};
requestAnimationFrame(step);
</script>
</body>
</html>"""


def export_explainer_gif(
    result: dict[str, Any],
    aspect: str = "16:9",
    n_frames: int = 24,
    fps: int = 10,
    dpi: int = 90,
) -> bytes:
    """Render an animated Monochrome + Crimson-Red GIF storyboard directly from solver paths."""
    asp = "9:16" if str(aspect).strip() == "9:16" else "16:9"
    figsize = (4.5, 8.0) if asp == "9:16" else (8.0, 4.5)
    dpi_val = max(60, min(150, int(dpi)))
    frames_count = max(6, int(n_frames))
    duration_ms = max(40, int(round(1000.0 / max(2, int(fps)))))

    trajectories = result["trajectories"]
    x_max = max(max(tr["points"]["x_m"]) for tr in trajectories)
    z_max = max(max(max(tr["points"]["z_m"]) for tr in trajectories), 1.0)
    y_abs = max(max(max(abs(y) for y in tr["points"]["y_m"]) for tr in trajectories), 1.0)

    pil_frames: list[Image.Image] = []
    style_colors = {"baseline": _BASE_GRAY, "crimson": _CRIMSON, "amber": _AMBER, "blue": _BLUE_ACCENT}

    for f_idx in range(frames_count):
        tau = (f_idx + 1) / frames_count
        fig = Figure(figsize=figsize, dpi=dpi_val, facecolor=_BG_DARK)
        canvas = FigureCanvasAgg(fig)
        ax = fig.add_axes([0.08, 0.14, 0.86, 0.72], facecolor=_BG_DARK)
        ax.set_xlim(0.0, max(x_max * 1.05, 1.0))
        ax.set_ylim(-0.08 * z_max, z_max * 1.18)
        ax.grid(color=_GRID_GRAY, linestyle=":", linewidth=0.7, alpha=0.6)
        ax.tick_params(colors="#94A3B8", labelsize=8)
        ax.set_xlabel("Range (m)", color="#CBD5E1", fontsize=9)
        ax.set_ylabel("Altitude / Offset (m)", color="#CBD5E1", fontsize=9)

        for tr in trajectories:
            pts = tr["points"]
            n_cut = max(2, int(round(tau * (len(pts["x_m"]) - 1))) + 1)
            col = style_colors.get(tr["style"], _CRIMSON)
            ls = "--" if tr["style"] == "baseline" else "-"
            lw = 2.8 if tr["style"] == "crimson" else 1.8
            xs = pts["x_m"][:n_cut]
            zs = [pts["z_m"][i] + (0.04 * z_max * pts["y_m"][i] / y_abs if result["mode"] in ("coriolis", "magnus") else 0.0) for i in range(n_cut)]
            ax.plot(xs, zs, color=col, linestyle=ls, linewidth=lw, label=tr["label"])
            ax.scatter([xs[-1]], [zs[-1]], color=col, s=36 if tr["style"] == "crimson" else 18, zorder=5)

        ax.legend(loc="upper right", fontsize=7.5, facecolor=_PANEL_DARK, edgecolor=_GRID_GRAY, labelcolor="#E2E8F0")

        # Small 2D monochrome+crimson physics badge inset
        inset = fig.add_axes([0.11, 0.63, 0.22, 0.22], facecolor=_PANEL_DARK)
        inset.set_xlim(-1.2, 1.2)
        inset.set_ylim(-1.2, 1.2)
        inset.axis("off")
        inset.add_patch(Circle((0, 0), 0.9, fill=False, edgecolor="#E2E8F0", linewidth=1.4))
        inset.add_patch(FancyArrowPatch((-0.4, 0.0), (0.55, 0.35), color=_CRIMSON, arrowstyle="->", mutation_scale=11, linewidth=2.0))

        # Centered bold yellow caption banner
        cap_txt = result["captions"][0]["text"]
        for c in result["captions"]:
            if c["tau_start"] <= tau <= c["tau_end"] + 1e-6:
                cap_txt = c["text"]
        fig.text(0.5, 0.92, cap_txt, ha="center", va="center", color=_CAPTION_YELLOW, fontsize=11, fontweight="bold")
        fig.text(0.5, 0.03, result["subtitle"], ha="center", va="center", color="#94A3B8", fontsize=7.5)

        canvas.draw()
        rgba = np.asarray(canvas.buffer_rgba())
        pil_frames.append(Image.fromarray(rgba).convert("RGB"))

    buf = io.BytesIO()
    pil_frames[0].save(
        buf,
        format="GIF",
        save_all=True,
        append_images=pil_frames[1:],
        duration=duration_ms,
        loop=0,
    )
    return buf.getvalue()
