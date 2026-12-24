"""Defence Research & Systems Engineering Suite (v2.9.0).

Pure-Python, zero-UI-dependency kernels supporting standards-aligned engineering
trade studies, uncertainty quantification, risk management, and validation pedigree:
  - Live-solver Monte Carlo propagation through post-kill dead-drone carry ODEs
  - Live central finite-difference JCGM 100 (GUM) sensitivity coefficients & error
    budgets (both C-UAS mission and exterior ballistics vectorized RK4 pipeline)
  - Multi-criteria TOPSIS (Hwang & Yoon) system architecture trade-off with exact
    Pareto-optimality screening across 5 operational weighting profiles
  - Quantitative FMEA & ALARP Safety Case hazard register (pre/post-mitigation RPN)
  - ASME V&V 20 model credibility & experimental validation pedigree (E-01..E-06)
"""

from __future__ import annotations

from functools import lru_cache
import math
from typing import Any

import numpy as np

from ammo_mc.cuas_drone_ops import (
    _resolve_drone_spec_and_meta,
    build_drone_defense_mission_card,
    evaluate_dead_drone_carry,
)
from ammo_mc.cuas_hardware import estimate_turret_swap_c
from ammo_mc.cuas_mission import simulate_cuas_sustained_logistics_mc
from ammo_mc.cuas_scientific_vv import run_experimental_validation_benchmarks
from ammo_mc.data import get_kb
from ammo_mc.environment import AtmosphereEnvironment
from ammo_mc.exterior import BatchTrajectoryConfig, integrate_trajectories_batch
from ammo_mc.launch import RAD_PER_NATO_MIL
from ammo_mc.schemas import AmmoDefinition, Scenario, SimulationResult


# -------------------------------------------------------------------------
# 1. LIVE-SOLVER MONTE CARLO PROPAGATION (DEAD-DRONE CARRY)
# -------------------------------------------------------------------------


def propagate_dead_drone_carry_mc(
    drone_model: str = "fpv_7in_18cm_pg7m",
    intercept_range_m: float = 55.0,
    intercept_altitude_m: float = 25.0,
    approach_speed_mps: float = 32.0,
    dive_angle_deg: float = 15.0,
    asset_radius_m: float = 5.0,
    overpressure_threshold_kpa: float = 14.0,
    n_samples: int = 120,
    seed: int = 42,
    input_uncertainties: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Propagate physical input uncertainties directly through `evaluate_dead_drone_carry`."""
    key, _spec, meta = _resolve_drone_spec_and_meta(drone_model)
    m0 = float(meta["mass_kg"])
    cda0 = float(meta["drag_area_m2"])
    v0 = max(6.0, float(approach_speed_mps))
    ang0 = max(3.0, min(65.0, float(dive_angle_deg)))
    alt0 = max(5.0, float(intercept_altitude_m))
    rho0 = 1.225

    u_ov = input_uncertainties or {}
    sig_v = max(0.1, float(u_ov.get("approach_speed_mps", max(1.5, 0.08 * v0))))
    sig_ang = max(0.2, float(u_ov.get("dive_angle_deg", 3.0)))
    sig_alt = max(0.2, float(u_ov.get("intercept_altitude_m", 2.0)))
    sig_cda = max(0.001, float(u_ov.get("drag_area_m2", (0.20 * cda0) / math.sqrt(3.0))))
    sig_m = max(0.02, float(u_ov.get("drone_mass_kg", 0.06 * m0)))
    sig_rho = max(0.005, float(u_ov.get("rho_kg_m3", 0.035)))

    # Uniform half-width matching requested std uncertainty
    half_cda = sig_cda * math.sqrt(3.0)
    rng = np.random.default_rng(int(seed))
    n_s = max(12, min(500, int(n_samples)))

    v_arr = np.clip(rng.normal(v0, sig_v, size=n_s), 5.0, 120.0)
    ang_arr = np.clip(rng.normal(ang0, sig_ang, size=n_s), 2.0, 70.0)
    alt_arr = np.clip(rng.normal(alt0, sig_alt, size=n_s), 4.0, 180.0)
    cda_arr = np.clip(rng.uniform(max(0.005, cda0 - half_cda), cda0 + half_cda, size=n_s), 0.005, 2.0)
    m_arr = np.clip(rng.normal(m0, sig_m, size=n_s), 0.15, 500.0)
    rho_arr = np.clip(rng.normal(rho0, sig_rho, size=n_s), 0.85, 1.45)

    min_safe_samples: list[float] = []
    carry_samples: list[float] = []
    survived = 0

    for i in range(n_s):
        res = evaluate_dead_drone_carry(
            intercept_range_m=float(intercept_range_m),
            intercept_altitude_m=float(alt_arr[i]),
            approach_speed_mps=float(v_arr[i]),
            dive_angle_deg=float(ang_arr[i]),
            drone_model=key,
            drone_mass_kg=float(m_arr[i]),
            drag_area_m2=float(cda_arr[i]),
            asset_radius_m=float(asset_radius_m),
            overpressure_threshold_kpa=float(overpressure_threshold_kpa),
            rho_kg_m3=float(rho_arr[i]),
            dt_s=0.025,
        )
        min_safe_samples.append(float(res["min_safe_intercept_range_m"]))
        carry_samples.append(float(res["carry_ground_distance_m"]))
        if res.get("asset_survived", False):
            survived += 1

    return {
        "drone_model": key,
        "n_samples": n_s,
        "min_safe_samples": min_safe_samples,
        "carry_samples": carry_samples,
        "asset_survival_rate_pct": round(100.0 * survived / n_s, 1),
        "nominal_inputs": {
            "approach_speed_mps": round(v0, 3),
            "dive_angle_deg": round(ang0, 3),
            "intercept_altitude_m": round(alt0, 3),
            "drag_area_m2": round(cda0, 5),
            "drone_mass_kg": round(m0, 3),
            "rho_kg_m3": round(rho0, 4),
        },
        "std_uncertainties": {
            "approach_speed_mps": round(sig_v, 4),
            "dive_angle_deg": round(sig_ang, 4),
            "intercept_altitude_m": round(sig_alt, 4),
            "drag_area_m2": round(sig_cda, 5),
            "drone_mass_kg": round(sig_m, 4),
            "rho_kg_m3": round(sig_rho, 4),
        },
    }


# -------------------------------------------------------------------------
# 2. LIVE CENTRAL FINITE-DIFFERENCE JCGM 100 (GUM) ERROR BUDGET
# -------------------------------------------------------------------------


def _rollup_gum_budget(
    components: list[dict[str, Any]],
    coverage_k: float = 1.96,
    unit: str = "m",
    method: str = "live_central_finite_difference",
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    sum_sq_a = 0.0
    sum_sq_b = 0.0
    ws_denom = 0.0

    for item in components:
        u_i = max(0.0, float(item.get("std_uncertainty", 0.0)))
        c_i = float(item.get("sensitivity_coeff", 1.0))
        contrib = abs(c_i * u_i)
        dof = max(1.0, float(item.get("dof", 30.0)))
        cat = str(item.get("category", "Type B (Epistemic)"))
        if "type a" in cat.lower() or "aleatory" in cat.lower():
            sum_sq_a += contrib * contrib
            cat_norm = "Type A (Aleatory)"
        else:
            sum_sq_b += contrib * contrib
            cat_norm = "Type B (Epistemic)"
        ws_denom += (contrib ** 4) / dof
        rows.append(
            {
                "name": str(item.get("name", "Component")),
                "param_key": str(item.get("param_key", "")),
                "category": cat_norm,
                "input_unit": str(item.get("input_unit", "-")),
                "nominal_value": round(float(item.get("nominal_value", 0.0)), 4),
                "std_uncertainty": round(u_i, 4),
                "sensitivity_coeff": round(c_i, 4),
                "contribution": round(contrib, 4),
                "variance": contrib * contrib,
                "dof": int(round(dof)),
                "distribution": str(item.get("distribution", "normal")),
                "notes": str(item.get("notes", "")),
            }
        )

    tot_var = sum_sq_a + sum_sq_b
    u_a = math.sqrt(sum_sq_a)
    u_b = math.sqrt(sum_sq_b)
    u_c = math.sqrt(tot_var)
    k = max(1.0, float(coverage_k))
    u_exp = k * u_c
    nu_eff = (u_c ** 4) / ws_denom if ws_denom > 1e-18 else 1e6
    nu_eff_capped = min(1e6, nu_eff)
    from ammo_mc.equations_library import vv_13_gum_student_t_coverage

    st_t = vv_13_gum_student_t_coverage(u_combined=u_c, nu_eff=nu_eff_capped, confidence=0.95)

    for r in rows:
        share = (100.0 * r["variance"] / tot_var) if tot_var > 1e-18 else 0.0
        r["variance_share_pct"] = round(share, 2)
        r.pop("variance", None)

    rows.sort(key=lambda x: x["variance_share_pct"], reverse=True)
    cum = 0.0
    for r in rows:
        cum += r["variance_share_pct"]
        r["cumulative_share_pct"] = round(min(100.0, cum), 2)

    return {
        "unit": str(unit),
        "propagation_method": method,
        "coverage_k": round(k, 3),
        "u_type_a": round(u_a, 4),
        "u_type_b": round(u_b, 4),
        "u_combined": round(u_c, 4),
        "u_expanded": round(u_exp, 4),
        "k_student_t95": round(float(st_t["k_student_t"]), 4),
        "u_expanded_t95": round(float(st_t["u_expanded_t"]), 4),
        "nu_eff": round(nu_eff_capped, 1),
        "type_a_share_pct": round((100.0 * sum_sq_a / tot_var) if tot_var > 1e-18 else 0.0, 1),
        "type_b_share_pct": round((100.0 * sum_sq_b / tot_var) if tot_var > 1e-18 else 0.0, 1),
        "dominant_source": rows[0]["name"] if rows else "",
        "dominant_share_pct": rows[0]["variance_share_pct"] if rows else 0.0,
        "components": rows,
    }


def _build_ballistics_batch_cfg(ammo: AmmoDefinition, scenario: Scenario, dt_override: float | None = None) -> BatchTrajectoryConfig:
    default_dt = 0.005 if ammo.calibre_m < 0.04 else 0.015
    dt = float(dt_override) if dt_override is not None else (float(scenario.dt_s) if scenario.dt_s is not None else default_dt)
    traj_fid = "L2" if scenario.fidelity == "L2" else "L1"
    if scenario.fidelity == "L3" and ammo.inertia.ix > 0 and ammo.launch.twist_cal != 0:
        traj_fid = "L2"
    mpm = ammo.aero.mpm_coeffs
    return BatchTrajectoryConfig(
        calibre_m=ammo.calibre_m,
        drag_ref=ammo.aero.drag_ref,
        custom_cd_table=ammo.aero.cd_table,
        fidelity=traj_fid,
        ix_kg_m2=ammo.inertia.ix,
        iy_kg_m2=ammo.inertia.iy,
        twist_cal_per_turn=ammo.launch.twist_cal,
        c_da2=mpm.c_da2,
        c_la=mpm.c_la,
        c_ma=mpm.c_ma,
        c_mag=mpm.c_mag,
        c_spin=mpm.c_spin,
        lat_rad=math.radians(scenario.weapon_location.lat),
        az_rad=scenario.aim.az_rad,
        include_coriolis=scenario.include_coriolis,
        vacuum=scenario.vacuum,
        base_bleed_burn_time_s=ammo.launch.base_bleed_burn_s,
        base_bleed_dcd=ammo.launch.base_bleed_dcd,
        rocket_burn_time_s=ammo.launch.rocket_burn_s,
        rocket_mdot_kg_s=ammo.launch.rocket_mdot_kg_s,
        rocket_ve_mps=ammo.launch.rocket_ve_mps,
        dt=dt,
        max_time_s=240.0,
        integrator=scenario.integrator,
    )


def compute_live_gum_error_budget(
    domain: str = "cuas_mission",
    drone_model: str = "fpv_7in_18cm_pg7m",
    intercept_range_m: float = 55.0,
    intercept_altitude_m: float = 25.0,
    approach_speed_mps: float = 32.0,
    dive_angle_deg: float = 15.0,
    asset_radius_m: float = 5.0,
    overpressure_threshold_kpa: float = 14.0,
    ammo: AmmoDefinition | None = None,
    scn: Scenario | None = None,
    sim: SimulationResult | None = None,
    coverage_k: float = 1.96,
    input_uncertainties: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Compute live central finite-difference JCGM 100 (GUM) error budget on physics solvers."""
    u_ov = input_uncertainties or {}
    dom = str(domain).strip().lower()

    if dom == "ballistics_pipeline" and ammo is not None and scn is not None:
        env = AtmosphereEnvironment(
            dT_K=float(scn.met.deviations.dT_K),
            p_sl_Pa=float(scn.met.deviations.p_sl_Pa),
            constant_wind_mps=(float(scn.met.wind_range_mps), -float(scn.met.wind_cross_right_mps), 0.0),
            wind_bands=list(scn.met.wind_profile),
        )
        cfg = _build_ballistics_batch_cfg(ammo, scn)
        qe_rad = float(
            (sim.solved_qe_rad if sim is not None and sim.solved_qe_rad is not None else None)
            or (scn.aim.qe_rad if scn.aim.qe_rad is not None else 0.35)
        )
        v0_nom = float(ammo.launch.mv.mu)
        ff_nom = float(ammo.aero.form_factor.mu)
        m_nom = float(ammo.mass_kg)

        # Uncertainties matching Scenario / Ammo specs (overrideable)
        u_v0 = max(0.05, float(u_ov.get("v0_mps", math.hypot(ammo.launch.mv.sigma_rr, ammo.launch.mv.sigma_lot))))
        u_qe_mrad = max(
            0.05,
            float(
                u_ov.get(
                    "qe_mrad",
                    math.sqrt(
                        scn.errors.bias.aim_qe_bias_sigma_mils ** 2
                        + scn.errors.random.aim_qe_rand_sigma_mils ** 2
                        + scn.errors.random.jump_qe_sigma_mils ** 2
                    )
                    * RAD_PER_NATO_MIL
                    * 1000.0,
                )
            ),
        )
        u_wind = max(0.1, float(u_ov.get("wind_range_mps", max(0.5, scn.errors.bias.wind_range_bias_sigma_mps))))
        u_ff = max(0.001, float(u_ov.get("form_factor", max(0.01, ammo.aero.form_factor.sigma))))
        u_dt = max(0.1, float(u_ov.get("temp_dT_K", max(1.0, scn.errors.bias.temp_bias_sigma_K))))

        dv0 = max(1.0, 0.5 * u_v0)
        dqe = max(0.0005, 0.5 * u_qe_mrad * 1e-3)
        dw = max(0.5, 0.5 * u_wind)
        dff = max(0.005, 0.5 * u_ff)
        ddt = max(0.5, 0.5 * u_dt)

        # Single vectorized 11-trajectory call: [nom, v0+, v0-, qe+, qe-, w+, w-, ff+, ff-, dT+, dT-]
        v0s = np.full(11, v0_nom, dtype=np.float64)
        qes = np.full(11, qe_rad, dtype=np.float64)
        ffs = np.full(11, ff_nom, dtype=np.float64)
        w_off = np.zeros((11, 3), dtype=np.float64)
        dt_off = np.zeros(11, dtype=np.float64)

        v0s[1], v0s[2] = v0_nom + dv0, max(50.0, v0_nom - dv0)
        qes[3], qes[4] = qe_rad + dqe, max(0.01, qe_rad - dqe)
        w_off[5, 0], w_off[6, 0] = dw, -dw
        ffs[7], ffs[8] = ff_nom + dff, max(0.1, ff_nom - dff)
        dt_off[9], dt_off[10] = ddt, -ddt

        init = np.zeros((11, 6), dtype=np.float64)
        init[:, 3] = v0s * np.cos(qes)
        init[:, 5] = v0s * np.sin(qes)

        res = integrate_trajectories_batch(
            initial_states=init,
            masses_kg=np.full(11, m_nom, dtype=np.float64),
            form_factors=ffs,
            env=env,
            cfg=cfg,
            trial_wind_offset=w_off,
            trial_dT_offset=dt_off,
        )
        rngs = np.asarray(res["range_m"], dtype=np.float64)

        # Live RK4 step-size discretization error (dt vs dt/2)
        cfg_fine = _build_ballistics_batch_cfg(ammo, scn, dt_override=0.5 * cfg.dt)
        res_fine = integrate_trajectories_batch(
            initial_states=init[:1],
            masses_kg=np.array([m_nom], dtype=np.float64),
            form_factors=np.array([ff_nom], dtype=np.float64),
            env=env,
            cfg=cfg_fine,
        )
        u_num = abs(float(rngs[0]) - float(res_fine["range_m"][0]))

        comps = [
            {
                "name": "Muzzle Velocity (MV)",
                "param_key": "v0_mps",
                "category": "Type A (Aleatory)",
                "input_unit": "m/s",
                "nominal_value": v0_nom,
                "std_uncertainty": u_v0,
                "sensitivity_coeff": float((rngs[1] - rngs[2]) / (v0s[1] - v0s[2])),
                "dof": 40,
                "distribution": "normal",
                "notes": "Live RK4 central FD (lot + round-to-round MV)",
            },
            {
                "name": "Quadrant Elevation (QE)",
                "param_key": "qe_mrad",
                "category": "Type A (Aleatory)",
                "input_unit": "mrad",
                "nominal_value": qe_rad * 1000.0,
                "std_uncertainty": u_qe_mrad,
                "sensitivity_coeff": float((rngs[3] - rngs[4]) / ((qes[3] - qes[4]) * 1000.0)),
                "dof": 60,
                "distribution": "normal",
                "notes": "Live RK4 central FD (aim bias + rand + jump)",
            },
            {
                "name": "Range Wind Component",
                "param_key": "wind_range_mps",
                "category": "Type A (Aleatory)",
                "input_unit": "m/s",
                "nominal_value": float(scn.met.wind_range_mps),
                "std_uncertainty": u_wind,
                "sensitivity_coeff": float((rngs[5] - rngs[6]) / (2.0 * dw)),
                "dof": 50,
                "distribution": "normal",
                "notes": "Live RK4 central FD (head/tailwind shear)",
            },
            {
                "name": "Aero Drag Form Factor (i)",
                "param_key": "form_factor",
                "category": "Type B (Epistemic)",
                "input_unit": "-",
                "nominal_value": ff_nom,
                "std_uncertainty": u_ff,
                "sensitivity_coeff": float((rngs[7] - rngs[8]) / (ffs[7] - ffs[8])),
                "dof": 25,
                "distribution": "uniform",
                "notes": "Live RK4 central FD (Cd(M) model uncertainty)",
            },
            {
                "name": "Air Temperature (dT)",
                "param_key": "temp_dT_K",
                "category": "Type B (Epistemic)",
                "input_unit": "K",
                "nominal_value": float(scn.met.deviations.dT_K),
                "std_uncertainty": u_dt,
                "sensitivity_coeff": float((rngs[9] - rngs[10]) / (2.0 * ddt)),
                "dof": 30,
                "distribution": "triangular",
                "notes": "Live RK4 central FD (met sounding density/sound)",
            },
            {
                "name": "Numerical Integration (RK4)",
                "param_key": "u_num_rk4",
                "category": "Type B (Epistemic)",
                "input_unit": "m",
                "nominal_value": float(cfg.dt),
                "std_uncertainty": max(0.01, u_num),
                "sensitivity_coeff": 1.0,
                "dof": 100,
                "distribution": "uniform",
                "notes": f"Live grid refinement |R(dt={cfg.dt:.3f}) - R(dt/2={0.5 * cfg.dt:.4f})|",
            },
        ]
        return _rollup_gum_budget(comps, coverage_k=coverage_k, unit="m", method="live_central_finite_difference_rk4")

    # Default: C-UAS dead-drone carry live central finite-difference GUM budget
    key, _spec, meta = _resolve_drone_spec_and_meta(drone_model)
    m0 = float(meta["mass_kg"])
    cda0 = float(meta["drag_area_m2"])
    v0 = max(6.0, float(approach_speed_mps))
    ang0 = max(3.0, min(65.0, float(dive_angle_deg)))
    alt0 = max(5.0, float(intercept_altitude_m))
    rho0 = 1.225

    def _eval_carry(
        *,
        v: float = v0,
        ang: float = ang0,
        alt: float = alt0,
        cda: float = cda0,
        mass: float = m0,
        rho: float = rho0,
        dt: float = 0.02,
    ) -> float:
        return float(
            evaluate_dead_drone_carry(
                intercept_range_m=float(intercept_range_m),
                intercept_altitude_m=float(alt),
                approach_speed_mps=float(v),
                dive_angle_deg=float(ang),
                drone_model=key,
                drone_mass_kg=float(mass),
                drag_area_m2=float(cda),
                asset_radius_m=float(asset_radius_m),
                overpressure_threshold_kpa=float(overpressure_threshold_kpa),
                rho_kg_m3=float(rho),
                dt_s=float(dt),
            )["min_safe_intercept_range_m"]
        )

    u_v = max(0.1, float(u_ov.get("approach_speed_mps", max(1.5, 0.08 * v0))))
    u_ang = max(0.2, float(u_ov.get("dive_angle_deg", 3.0)))
    u_alt = max(0.2, float(u_ov.get("intercept_altitude_m", 2.0)))
    u_cda = max(0.001, float(u_ov.get("drag_area_m2", (0.20 * cda0) / math.sqrt(3.0))))
    u_m = max(0.02, float(u_ov.get("drone_mass_kg", 0.06 * m0)))
    u_rho = max(0.005, float(u_ov.get("rho_kg_m3", 0.035)))

    dv = max(0.5, 0.05 * v0)
    dang = 1.5
    dalt = max(0.5, 0.05 * alt0)
    dcda = max(0.002, 0.08 * cda0)
    dm = max(0.05, 0.05 * m0)
    drho = 0.04

    y_coarse = _eval_carry(dt=0.02)
    y_fine = _eval_carry(dt=0.01)
    u_num = abs(y_coarse - y_fine)

    comps = [
        {
            "name": "Approach Speed (v0)",
            "param_key": "approach_speed_mps",
            "category": "Type A (Aleatory)",
            "input_unit": "m/s",
            "nominal_value": v0,
            "std_uncertainty": u_v,
            "sensitivity_coeff": (_eval_carry(v=v0 + dv) - _eval_carry(v=max(4.0, v0 - dv))) / ((v0 + dv) - max(4.0, v0 - dv)),
            "dof": 50,
            "distribution": "normal",
            "notes": "Live ODE central FD on dead-drone R_min,safe",
        },
        {
            "name": "Dive Angle (gamma)",
            "param_key": "dive_angle_deg",
            "category": "Type A (Aleatory)",
            "input_unit": "deg",
            "nominal_value": ang0,
            "std_uncertainty": u_ang,
            "sensitivity_coeff": (_eval_carry(ang=min(75.0, ang0 + dang)) - _eval_carry(ang=max(1.0, ang0 - dang)))
            / (min(75.0, ang0 + dang) - max(1.0, ang0 - dang)),
            "dof": 40,
            "distribution": "normal",
            "notes": "Live ODE central FD on terminal attack geometry",
        },
        {
            "name": "Intercept Altitude (h)",
            "param_key": "intercept_altitude_m",
            "category": "Type A (Aleatory)",
            "input_unit": "m",
            "nominal_value": alt0,
            "std_uncertainty": u_alt,
            "sensitivity_coeff": (_eval_carry(alt=alt0 + dalt) - _eval_carry(alt=max(3.0, alt0 - dalt)))
            / ((alt0 + dalt) - max(3.0, alt0 - dalt)),
            "dof": 60,
            "distribution": "normal",
            "notes": "Live ODE central FD (sensor track elevation noise)",
        },
        {
            "name": "Tumbling Drag Area (CdA)",
            "param_key": "drag_area_m2",
            "category": "Type B (Epistemic)",
            "input_unit": "m^2",
            "nominal_value": cda0,
            "std_uncertainty": u_cda,
            "sensitivity_coeff": (_eval_carry(cda=cda0 + dcda) - _eval_carry(cda=max(0.005, cda0 - dcda)))
            / ((cda0 + dcda) - max(0.005, cda0 - dcda)),
            "dof": 18,
            "distribution": "uniform",
            "notes": "Live ODE central FD (damaged airframe tumbling CdA)",
        },
        {
            "name": "Drone Mass (m)",
            "param_key": "drone_mass_kg",
            "category": "Type B (Epistemic)",
            "input_unit": "kg",
            "nominal_value": m0,
            "std_uncertainty": u_m,
            "sensitivity_coeff": (_eval_carry(mass=m0 + dm) - _eval_carry(mass=max(0.15, m0 - dm)))
            / ((m0 + dm) - max(0.15, m0 - dm)),
            "dof": 20,
            "distribution": "normal",
            "notes": "Live ODE central FD (payload & battery mass variance)",
        },
        {
            "name": "Air Density (rho)",
            "param_key": "rho_kg_m3",
            "category": "Type B (Epistemic)",
            "input_unit": "kg/m^3",
            "nominal_value": rho0,
            "std_uncertainty": u_rho,
            "sensitivity_coeff": (_eval_carry(rho=rho0 + drho) - _eval_carry(rho=max(0.75, rho0 - drho)))
            / ((rho0 + drho) - max(0.75, rho0 - drho)),
            "dof": 30,
            "distribution": "triangular",
            "notes": "Live ODE central FD (ISA altitude / temperature shift)",
        },
        {
            "name": "Numerical Time-Step (dt)",
            "param_key": "u_num_ode",
            "category": "Type B (Epistemic)",
            "input_unit": "m",
            "nominal_value": 0.02,
            "std_uncertainty": max(0.01, u_num),
            "sensitivity_coeff": 1.0,
            "dof": 100,
            "distribution": "uniform",
            "notes": "Live grid refinement |Y(dt=0.02 s) - Y(dt=0.01 s)|",
        },
    ]
    return _rollup_gum_budget(comps, coverage_k=coverage_k, unit="m", method="live_central_finite_difference_ode")


# -------------------------------------------------------------------------
# 3. TOPSIS MULTI-CRITERIA ARCHITECTURE TRADE-OFF + PARETO DOMINANCE
# -------------------------------------------------------------------------

TOPSIS_WEIGHT_PROFILES: dict[str, dict[str, float]] = {
    "balanced": {
        "safe_corridor_m": 0.20,
        "peak_pk_pct": 0.20,
        "turret_mass_kg": 0.12,
        "peak_recoil_kn": 0.10,
        "cost_per_kill_usd": 0.13,
        "thermal_margin_c": 0.10,
        "all_weather_ew_resilience": 0.15,
    },
    "lethality_first": {
        "safe_corridor_m": 0.30,
        "peak_pk_pct": 0.34,
        "turret_mass_kg": 0.05,
        "peak_recoil_kn": 0.04,
        "cost_per_kill_usd": 0.07,
        "thermal_margin_c": 0.08,
        "all_weather_ew_resilience": 0.12,
    },
    "swap_constrained": {
        "safe_corridor_m": 0.12,
        "peak_pk_pct": 0.14,
        "turret_mass_kg": 0.28,
        "peak_recoil_kn": 0.20,
        "cost_per_kill_usd": 0.10,
        "thermal_margin_c": 0.08,
        "all_weather_ew_resilience": 0.08,
    },
    "low_collateral_urban": {
        "safe_corridor_m": 0.26,
        "peak_pk_pct": 0.18,
        "turret_mass_kg": 0.10,
        "peak_recoil_kn": 0.12,
        "cost_per_kill_usd": 0.14,
        "thermal_margin_c": 0.06,
        "all_weather_ew_resilience": 0.14,
    },
    "all_weather_fiber_optic": {
        "safe_corridor_m": 0.16,
        "peak_pk_pct": 0.18,
        "turret_mass_kg": 0.08,
        "peak_recoil_kn": 0.08,
        "cost_per_kill_usd": 0.08,
        "thermal_margin_c": 0.10,
        "all_weather_ew_resilience": 0.32,
    },
}

_TOPSIS_CRITERIA_META: list[dict[str, str]] = [
    {"key": "safe_corridor_m", "label": "Safe Corridor (m)", "direction": "benefit"},
    {"key": "peak_pk_pct", "label": "Peak Pk (%)", "direction": "benefit"},
    {"key": "turret_mass_kg", "label": "System Mass (kg)", "direction": "cost"},
    {"key": "peak_recoil_kn", "label": "Peak Recoil (kN)", "direction": "cost"},
    {"key": "cost_per_kill_usd", "label": "Cost/Kill (USD)", "direction": "cost"},
    {"key": "thermal_margin_c", "label": "Thermal Margin (C)", "direction": "benefit"},
    {"key": "all_weather_ew_resilience", "label": "All-Wx/EW Resil.", "direction": "benefit"},
]


def _compute_topsis_scores(
    candidates: list[dict[str, Any]],
    weights: dict[str, float],
    criteria_meta: list[dict[str, str]] = _TOPSIS_CRITERIA_META,
) -> list[dict[str, Any]]:
    """Run Hwang & Yoon TOPSIS normalization, ideal distances, closeness C*, and Pareto flags."""
    if not candidates:
        return []
    n = len(candidates)
    m = len(criteria_meta)
    w_vec = np.array([max(0.0, float(weights.get(cm["key"], 0.0))) for cm in criteria_meta], dtype=np.float64)
    w_sum = float(np.sum(w_vec))
    w_vec = (w_vec / w_sum) if w_sum > 0 else np.full(m, 1.0 / m)

    x_mat = np.zeros((n, m), dtype=np.float64)
    dirs = np.zeros(m, dtype=np.float64)
    for j, cm in enumerate(criteria_meta):
        dirs[j] = 1.0 if cm["direction"] == "benefit" else -1.0
        for i, c in enumerate(candidates):
            x_mat[i, j] = max(1e-6, float(c.get(cm["key"], 0.0)))

    norms = np.sqrt(np.sum(x_mat ** 2, axis=0))
    norms = np.where(norms > 1e-12, norms, 1.0)
    r_mat = x_mat / norms[None, :]
    v_mat = r_mat * w_vec[None, :]

    a_pos = np.where(dirs > 0, np.max(v_mat, axis=0), np.min(v_mat, axis=0))
    a_neg = np.where(dirs > 0, np.min(v_mat, axis=0), np.max(v_mat, axis=0))

    d_pos = np.sqrt(np.sum((v_mat - a_pos[None, :]) ** 2, axis=1))
    d_neg = np.sqrt(np.sum((v_mat - a_neg[None, :]) ** 2, axis=1))
    c_star = np.where((d_pos + d_neg) > 1e-12, d_neg / (d_pos + d_neg), 0.5)

    # Exact Pareto dominance in directed objective space (higher = better)
    obj = x_mat * dirs[None, :]
    pareto_flags = [True] * n
    for i in range(n):
        for k in range(n):
            if i == k:
                continue
            if np.all(obj[k] >= obj[i] - 1e-9) and np.any(obj[k] > obj[i] + 1e-9):
                pareto_flags[i] = False
                break

    enriched: list[dict[str, Any]] = []
    for i, c in enumerate(candidates):
        enriched.append(
            {
                **c,
                "d_pos": round(float(d_pos[i]), 4),
                "d_neg": round(float(d_neg[i]), 4),
                "closeness_c_star": round(float(c_star[i]), 4),
                "is_pareto_optimal": bool(pareto_flags[i]),
            }
        )

    enriched.sort(key=lambda r: r["closeness_c_star"], reverse=True)
    for rank_idx, row in enumerate(enriched, start=1):
        row["rank"] = rank_idx
    return enriched


def _lookup_effector_row(summary_table: list[dict[str, Any]], token: str) -> dict[str, Any]:
    tok = token.lower()
    for row in summary_table:
        if tok in str(row.get("effector", "")).lower():
            return row
    return summary_table[0] if summary_table else {
        "effector": token,
        "peak_pk_pct": 70.0,
        "safe_corridor_m": 40.0,
        "cost_per_kill_usd": 100.0,
    }


def evaluate_topsis_architecture_tradeoff(
    drone_model: str = "fpv_7in_18cm_pg7m",
    attack_profile: str = "head_on_fast",
    weather: str = "clear_day",
    guidance_mode: str | None = None,
    asset_type: str = "fixed_site",
    vehicle_speed_mps: float = 0.0,
    weight_profile: str = "balanced",
    mission_card: dict[str, Any] | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare 6 concrete C-UAS system architectures via live physics & TOPSIS MCDA."""
    wp_key = weight_profile if weight_profile in TOPSIS_WEIGHT_PROFILES else "balanced"
    weights = dict(TOPSIS_WEIGHT_PROFILES[wp_key])

    card = mission_card or build_drone_defense_mission_card(
        asset_type=asset_type,
        drone_model=drone_model,
        guidance_mode=guidance_mode,
        attack_profile=attack_profile,
        weather=weather,
        vehicle_speed_mps=vehicle_speed_mps,
    )
    table = list(card["effector_suite"]["summary_table"])
    g_mode = str(card.get("guidance_mode", "rf_piloted")).lower()
    is_rf_immune = any(k in g_mode for k in ("fiber", "ai", "optical", "autonomous", "ins"))
    is_fog = weather in ("heavy_fog_rain",)
    is_dusk = weather in ("overcast_dusk", "night_clear")

    # Live kinetic turret SWaP-C & Newton thermal margins
    sw4 = estimate_turret_swap_c(n_barrels=4, ammunition_preset="12G_TSS_NO2_C_UAS")
    sw6 = estimate_turret_swap_c(n_barrels=6, ammunition_preset="12G_NO4_BUCK_C_UAS")
    sw8 = estimate_turret_swap_c(n_barrels=8, ammunition_preset="12G_NO4_BUCK_C_UAS", hybrid_mode=True)

    th4 = simulate_cuas_sustained_logistics_mc(n_waves=4, drones_per_wave=3, wave_interval_s=35.0, n_barrels=4, ammo_family="12G_TSS_NO2_C_UAS", drone_model=drone_model, n_trials=10, seed=seed)["summary"]
    th6 = simulate_cuas_sustained_logistics_mc(n_waves=4, drones_per_wave=3, wave_interval_s=35.0, n_barrels=6, ammo_family="12G_NO4_BUCK_C_UAS", drone_model=drone_model, n_trials=10, seed=seed)["summary"]
    th8 = simulate_cuas_sustained_logistics_mc(n_waves=4, drones_per_wave=3, wave_interval_s=35.0, n_barrels=8, ammo_family="12G_NO4_BUCK_C_UAS", drone_model=drone_model, n_trials=10, seed=seed)["summary"]

    row_sg = _lookup_effector_row(table, "shotgun")
    row_rifle = _lookup_effector_row(table, "rifle")
    row_abm = _lookup_effector_row(table, "ahead")
    row_hel = _lookup_effector_row(table, "laser")
    row_hpm = _lookup_effector_row(table, "microwave")

    sg_corridor = max(1.0, float(row_sg.get("safe_corridor_m", 10.0)))
    sg_pk_base = float(row_sg.get("peak_pk_pct", 88.0))
    sg_cpk_base = max(1.0, float(row_sg.get("cost_per_kill_usd") or 8.0))

    # Kinetic weather/EW resilience: high regardless of RF immunity; slight drop in heavy fog
    kin_resil = 0.86 if is_fog else (0.94 if is_dusk else 0.96)
    abm_resil = 0.92 if is_fog else 0.97
    hel_resil = 0.22 if is_fog else (0.72 if is_dusk else 0.88)
    layered_resil = 0.87 if is_fog else (0.95 if is_dusk else 0.98)
    if is_rf_immune:
        kin_resil = min(0.99, kin_resil + 0.02)

    p_hel = max(0.0, min(0.99, float(row_hel.get("peak_pk_pct", 80.0)) / 100.0))
    p_6 = max(0.0, min(0.99, sg_pk_base / 100.0))
    pk_layered = (1.0 - (1.0 - p_hel) * (1.0 - p_6)) * 100.0

    candidates_raw = [
        {
            "architecture": "4-Bbl Compact 12G TSS Array",
            "category": "Kinetic Close-In",
            "safe_corridor_m": round(sg_corridor * 1.18, 1),
            "peak_pk_pct": round(min(98.5, sg_pk_base * 0.95), 1),
            "turret_mass_kg": round(float(sw4["summary"]["total_mass_kg"]), 1),
            "peak_recoil_kn": round(float(sw4["summary"]["peak_recoil_force_kn"]), 2),
            "cost_per_kill_usd": round(max(2.0, float(th4.get("mean_cost_per_kill_usd", sg_cpk_base * 1.35))), 2),
            "thermal_margin_c": round(max(5.0, float(th4["cookoff_limit_c"]) - float(th4["peak_barrel_temp_c"])), 1),
            "all_weather_ew_resilience": round(kin_resil * 100.0, 1),
        },
        {
            "architecture": "6-Bbl Workhorse 12G #4 Buck Array",
            "category": "Kinetic Close-In",
            "safe_corridor_m": round(sg_corridor, 1),
            "peak_pk_pct": round(min(99.2, sg_pk_base), 1),
            "turret_mass_kg": round(float(sw6["summary"]["total_mass_kg"]), 1),
            "peak_recoil_kn": round(float(sw6["summary"]["peak_recoil_force_kn"]), 2),
            "cost_per_kill_usd": round(max(1.5, float(th6.get("mean_cost_per_kill_usd", sg_cpk_base))), 2),
            "thermal_margin_c": round(max(5.0, float(th6["cookoff_limit_c"]) - float(th6["peak_barrel_temp_c"])), 1),
            "all_weather_ew_resilience": round(kin_resil * 100.0, 1),
        },
        {
            "architecture": "8-Bbl Dual-Ring Hybrid 12G Array",
            "category": "Kinetic Close-In",
            "safe_corridor_m": round(sg_corridor * 1.25, 1),
            "peak_pk_pct": round(min(99.6, sg_pk_base + 0.6), 1),
            "turret_mass_kg": round(float(sw8["summary"]["total_mass_kg"]), 1),
            "peak_recoil_kn": round(float(sw8["summary"]["peak_recoil_force_kn"]), 2),
            "cost_per_kill_usd": round(max(2.0, float(th8.get("mean_cost_per_kill_usd", sg_cpk_base * 1.25))), 2),
            "thermal_margin_c": round(max(5.0, float(th8["cookoff_limit_c"]) - float(th8["peak_barrel_temp_c"])), 1),
            "all_weather_ew_resilience": round((kin_resil + 0.01) * 100.0, 1),
        },
        {
            "architecture": "Smart-Optic 5.56/7.62mm RWS",
            "category": "Precision Kinetic",
            "safe_corridor_m": round(max(1.0, float(row_rifle.get("safe_corridor_m", 40.0))), 1),
            "peak_pk_pct": round(float(row_rifle.get("peak_pk_pct", 82.0)), 1),
            "turret_mass_kg": 48.0,
            "peak_recoil_kn": 1.40,
            "cost_per_kill_usd": round(max(1.0, float(row_rifle.get("cost_per_kill_usd") or 2.25)), 2),
            "thermal_margin_c": 125.0,
            "all_weather_ew_resilience": round((0.78 if is_fog else 0.91) * 100.0, 1),
        },
        {
            "architecture": "30mm AHEAD Airburst Autocannon",
            "category": "Medium-Calibre ABM",
            "safe_corridor_m": round(max(10.0, float(row_abm.get("safe_corridor_m", 400.0))), 1),
            "peak_pk_pct": round(float(row_abm.get("peak_pk_pct", 87.8)), 1),
            "turret_mass_kg": 385.0,
            "peak_recoil_kn": 14.50,
            "cost_per_kill_usd": round(max(50.0, float(row_abm.get("cost_per_kill_usd") or 1400.0)), 2),
            "thermal_margin_c": 95.0,
            "all_weather_ew_resilience": round(abm_resil * 100.0, 1),
        },
        {
            "architecture": "Layered 15kW HEL + 6-Bbl 12G Turret",
            "category": "Hybrid Layered DE/Kinetic",
            "safe_corridor_m": round(max(sg_corridor, float(row_hel.get("safe_corridor_m", 350.0))), 1),
            "peak_pk_pct": round(pk_layered, 1),
            "turret_mass_kg": round(float(sw6["summary"]["total_mass_kg"]) + 145.0, 1),
            "peak_recoil_kn": round(float(sw6["summary"]["peak_recoil_force_kn"]), 2),
            "cost_per_kill_usd": round(max(1.5, float(row_hel.get("cost_per_kill_usd") or 3.5) + sg_cpk_base * 0.25), 2),
            "thermal_margin_c": round(max(5.0, min(140.0, float(th6["cookoff_limit_c"]) - float(th6["peak_barrel_temp_c"]) - 18.0)), 1),
            "all_weather_ew_resilience": round(layered_resil * 100.0, 1),
        },
        {
            "architecture": "High-Power Microwave (HPM) Area-Denial",
            "category": "Directed-Energy HPM",
            "safe_corridor_m": round(max(10.0, float(row_hpm.get("safe_corridor_m", 180.0))), 1),
            "peak_pk_pct": round(float(row_hpm.get("peak_pk_pct", 88.0)), 1),
            "turret_mass_kg": 220.0,
            "peak_recoil_kn": 0.10,
            "cost_per_kill_usd": round(max(1.0, float(row_hpm.get("cost_per_kill_usd") or 1.25)), 2),
            "thermal_margin_c": 110.0,
            "all_weather_ew_resilience": 97.0,
        },
    ]

    ranked = _compute_topsis_scores(candidates_raw, weights)
    return {
        "domain": "cuas_mission",
        "weight_profile": wp_key,
        "weights": weights,
        "criteria_meta": list(_TOPSIS_CRITERIA_META),
        "recommended_architecture": ranked[0]["architecture"] if ranked else "",
        "recommended_closeness": ranked[0]["closeness_c_star"] if ranked else 0.0,
        "pareto_front_names": [r["architecture"] for r in ranked if r["is_pareto_optimal"]],
        "candidates": ranked,
    }


def evaluate_ballistics_topsis_tradeoff(
    metrics: dict[str, float],
    weight_profile: str = "balanced",
) -> dict[str, Any]:
    """Lightweight 4-configuration TOPSIS fidelity/dispersion trade-off for ballistics dossiers."""
    wp_key = weight_profile if weight_profile in TOPSIS_WEIGHT_PROFILES else "balanced"
    weights = {
        "safe_corridor_m": 0.18,
        "peak_pk_pct": 0.26,
        "turret_mass_kg": 0.10,
        "peak_recoil_kn": 0.10,
        "cost_per_kill_usd": 0.14,
        "thermal_margin_c": 0.10,
        "all_weather_ew_resilience": 0.12,
    }
    cep = max(1.0, float(metrics.get("cep_m", 25.0)))
    rel = max(50.0, float(metrics.get("fuze_reliability_pct", 95.0)))
    mean_r = max(100.0, float(metrics.get("mean_range_m", 10000.0)))
    candidates_raw = [
        {
            "architecture": "Baseline Charge (Nominal)",
            "category": "Standard MPM",
            "safe_corridor_m": round(mean_r / 100.0, 1),
            "peak_pk_pct": round(rel, 1),
            "turret_mass_kg": round(cep, 1),
            "peak_recoil_kn": round(max(1.0, float(metrics.get("deflection_pe_m", 10.0))), 2),
            "cost_per_kill_usd": 100.0,
            "thermal_margin_c": round(max(10.0, float(metrics.get("gyro_stability_sg", 1.8)) * 50.0), 1),
            "all_weather_ew_resilience": 85.0,
        },
        {
            "architecture": "Low-Drag Boat-Tail Upgrade",
            "category": "Aero Refined",
            "safe_corridor_m": round(mean_r * 1.12 / 100.0, 1),
            "peak_pk_pct": round(min(99.5, rel + 0.5), 1),
            "turret_mass_kg": round(cep * 0.88, 1),
            "peak_recoil_kn": round(max(1.0, float(metrics.get("deflection_pe_m", 10.0)) * 0.90), 2),
            "cost_per_kill_usd": 128.0,
            "thermal_margin_c": round(max(10.0, float(metrics.get("gyro_stability_sg", 1.8)) * 46.0), 1),
            "all_weather_ew_resilience": 90.0,
        },
        {
            "architecture": "Dual-Backup Self-Destruct Fuze",
            "category": "Safety Enhanced",
            "safe_corridor_m": round(mean_r * 0.98 / 100.0, 1),
            "peak_pk_pct": round(min(99.8, rel + 2.2), 1),
            "turret_mass_kg": round(cep * 1.02, 1),
            "peak_recoil_kn": round(max(1.0, float(metrics.get("deflection_pe_m", 10.0))), 2),
            "cost_per_kill_usd": 145.0,
            "thermal_margin_c": round(max(10.0, float(metrics.get("gyro_stability_sg", 1.8)) * 50.0), 1),
            "all_weather_ew_resilience": 92.0,
        },
        {
            "architecture": "Precision Course-Corrected Kit",
            "category": "Guided Munition",
            "safe_corridor_m": round(mean_r * 1.05 / 100.0, 1),
            "peak_pk_pct": round(min(99.9, rel + 1.5), 1),
            "turret_mass_kg": round(max(1.5, cep * 0.25), 1),
            "peak_recoil_kn": round(max(0.8, float(metrics.get("deflection_pe_m", 10.0)) * 0.25), 2),
            "cost_per_kill_usd": 420.0,
            "thermal_margin_c": round(max(10.0, float(metrics.get("gyro_stability_sg", 1.8)) * 48.0), 1),
            "all_weather_ew_resilience": 88.0,
        },
    ]
    ranked = _compute_topsis_scores(candidates_raw, weights)
    return {
        "domain": "ballistics_pipeline",
        "weight_profile": wp_key,
        "weights": weights,
        "criteria_meta": list(_TOPSIS_CRITERIA_META),
        "recommended_architecture": ranked[0]["architecture"] if ranked else "",
        "recommended_closeness": ranked[0]["closeness_c_star"] if ranked else 0.0,
        "pareto_front_names": [r["architecture"] for r in ranked if r["is_pareto_optimal"]],
        "candidates": ranked,
    }


# -------------------------------------------------------------------------
# 4. QUANTITATIVE FMEA & ALARP SAFETY CASE RISK REGISTER
# -------------------------------------------------------------------------


def _alarp_band(severity: int, likelihood: int) -> tuple[int, str]:
    rpn = int(severity) * int(likelihood)
    if rpn >= 15 or (severity >= 5 and likelihood >= 3):
        return rpn, "UNACCEPTABLE"
    if rpn >= 6:
        return rpn, "TOLERABLE_ALARP"
    return rpn, "ACCEPTABLE"


def build_fmea_alarp_risk_register(
    domain: str,
    metrics: dict[str, float],
    *,
    attack_profile: str = "head_on_fast",
    weather: str = "clear_day",
    guidance_mode: str = "rf_piloted",
    urban_collateral_limit: str = "suburban",
    mc_verdict: str = "CONVERGED",
    cookoff_limit_c: float = 220.0,
) -> dict[str, Any]:
    """Generate a live physics-triggered FMEA & ALARP Safety Case risk register."""
    hazards: list[dict[str, Any]] = []
    dom = str(domain).strip().lower()

    def _add(
        hz_id: str,
        hazard: str,
        severity: int,
        likelihood: int,
        evidence: str,
        mitigation: str,
        res_likelihood: int,
    ) -> None:
        rpn_i, band_i = _alarp_band(severity, likelihood)
        res_l = max(1, min(likelihood, int(res_likelihood)))
        rpn_r, band_r = _alarp_band(severity, res_l)
        hazards.append(
            {
                "hazard_id": hz_id,
                "hazard": hazard,
                "severity": int(severity),
                "likelihood": int(likelihood),
                "rpn_initial": rpn_i,
                "alarp_band": band_i,
                "trigger_evidence": evidence,
                "engineering_mitigation": mitigation,
                "residual_likelihood": res_l,
                "rpn_residual": rpn_r,
                "residual_band": band_r,
            }
        )

    if dom == "cuas_mission":
        r_min = float(metrics.get("min_safe_intercept_range_m", 35.0))
        corridor = float(metrics.get("safe_corridor_m", 40.0))
        zenith_r = float(metrics.get("zenith_blind_radius_m", 6.0))
        temp_c = float(metrics.get("peak_barrel_temp_c", 45.0))
        mass_kg = float(metrics.get("turret_mass_kg", 60.0))
        recoil_kn = float(metrics.get("peak_recoil_kn", 2.8))
        ci_pct = float(metrics.get("mc_rel_ci_pct", 2.5))
        g_low = str(guidance_mode).lower()
        is_rf_immune = any(k in g_low for k in ("fiber", "ai", "optical", "autonomous", "ins"))
        is_top_attack = "top" in str(attack_profile).lower() or "steep" in str(attack_profile).lower()
        is_fog = weather == "heavy_fog_rain"

        _add(
            "HZ-01",
            "Dead-Drone Ballistic Carry / Blast Breach",
            5,
            4 if (r_min >= 40.0 or corridor < 20.0) else (3 if r_min >= 28.0 else 2),
            f"R_min,safe={r_min:.1f} m; safe corridor={corridor:.1f} m",
            "Enforce outer-layer intercept gate > R_min,safe + blast fragmentation berms",
            2 if corridor >= 20.0 else 3,
        )
        _add(
            "HZ-02",
            "Zenith Blind-Cone Top-Attack Gap",
            4,
            4 if (is_top_attack or zenith_r > 10.0) else 2,
            f"Attack={attack_profile}; zenith blind radius={zenith_r:.1f} m",
            "Deploy overlapping cross-coverage turret pair & >=82 deg elevation gimbal",
            2 if zenith_r > 10.0 else 1,
        )
        _add(
            "HZ-03",
            "RF/GNSS EW Defeat (Fiber-Optic / AI)",
            4,
            5 if is_rf_immune else 2,
            f"Threat guidance mode='{guidance_mode}'",
            "Pair RF/EW jammer with autonomous radar/EO kinetic hard-kill backstop",
            2,
        )
        _add(
            "HZ-04",
            "Adverse Weather EO/HEL Extinction",
            4,
            4 if is_fog else (2 if weather in ("overcast_dusk", "night_clear") else 1),
            f"Weather regime='{weather}' (HEL extinction high in fog/rain)",
            "Fallback to micro-Doppler radar + all-weather 12G/30mm kinetic layer",
            2 if is_fog else 1,
        )
        _add(
            "HZ-05",
            "Barrel Thermal Runaway / Cook-Off Drift",
            4,
            4 if temp_c >= 0.85 * cookoff_limit_c else (3 if temp_c >= 0.65 * cookoff_limit_c else 1),
            f"Peak barrel temp={temp_c:.1f} C vs limit {cookoff_limit_c:.0f} C",
            "Stagger ripple barrel rotation, duty-cycle limiter & fluted cooling shroud",
            1 if temp_c < 0.85 * cookoff_limit_c else 2,
        )
        _add(
            "HZ-06",
            "Urban Collateral Fallout / SDZ Overflight",
            5,
            3 if urban_collateral_limit == "dense_urban" else (2 if urban_collateral_limit == "suburban" else 1),
            f"Collateral regime='{urban_collateral_limit}'; max kinetic range={metrics.get('r_max_effective_m', 0.0):.0f} m",
            "Use low-mass TSS/frangible airburst loads & sector-locked NFZ elevation cut-outs",
            1 if urban_collateral_limit != "dense_urban" else 2,
        )
        _add(
            "HZ-07",
            "Turret SWaP-C & Mount Recoil Overload",
            3,
            4 if (recoil_kn > 4.5 or mass_kg > 90.0) else 2,
            f"Mass={mass_kg:.1f} kg; peak recoil={recoil_kn:.2f} kN",
            "Balanced-pair ripple sequencing & elastomeric recoil dampers",
            1 if recoil_kn <= 4.5 else 2,
        )
        _add(
            "HZ-08",
            "MC Uncertainty / Under-Sampling Bias",
            3,
            4 if mc_verdict == "UNDER_SAMPLED" else (2 if ci_pct > 4.0 else 1),
            f"MC verdict={mc_verdict}; rel 95% CI={ci_pct:.2f}%",
            "Increase deterministic MC trials to N_req until rel 95% CI <= 3-5%",
            1,
        )
    else:
        cep = float(metrics.get("cep_m", 25.0))
        pe_d = float(metrics.get("deflection_pe_m", 10.0))
        sg = float(metrics.get("gyro_stability_sg", 1.8))
        rel = float(metrics.get("fuze_reliability_pct", 96.0))
        ci_pct = float(metrics.get("mc_rel_ci_pct", 2.0))

        _add(
            "HZ-01",
            "Excessive Impact Dispersion (CEP)",
            4,
            4 if cep > 40.0 else (3 if cep > 30.0 else 2),
            f"CEP_50={cep:.1f} m",
            "Tighten propellant lot screening & muzzle-velocity chronographing",
            2,
        )
        _add(
            "HZ-02",
            "Deflection Probable Error Exceedance",
            3,
            4 if pe_d > 18.0 else 2,
            f"Deflection PE_d={pe_d:.1f} m",
            "Incorporate real-time STANAG 4082 met sounding wind corrections",
            1,
        )
        _add(
            "HZ-03",
            "Gyroscopic Dynamic Instability (Sg)",
            5,
            4 if sg < 1.2 else (2 if sg < 1.4 else 1),
            f"Muzzle stability factor Sg={sg:.2f}",
            "Increase barrel twist rate or adjust projectile cg/cp inertia ratio",
            1,
        )
        _add(
            "HZ-04",
            "Fuze Dud / Unexploded Ordnance (UXO)",
            5,
            4 if rel < 92.0 else (3 if rel < 96.0 else 2),
            f"Fuze reliability={rel:.2f}% (dud={100.0 - rel:.2f}%)",
            "Mandate independent self-destruct backup & post-fire UXO clearance SDZ",
            1,
        )
        _add(
            "HZ-05",
            "Met / Aerodynamic Drag Epistemic Drift",
            3,
            3,
            f"Mean range={metrics.get('mean_range_m', 0.0):.0f} m (Type B Cd/dT uncertainty)",
            "Update Cd(M) drag table via radar Doppler calibration shots",
            2,
        )
        _add(
            "HZ-06",
            "MC Sampling Under-Convergence",
            3,
            4 if mc_verdict == "UNDER_SAMPLED" else (2 if ci_pct > 3.0 else 1),
            f"MC verdict={mc_verdict}; rel 95% CI={ci_pct:.2f}%",
            "Run LHS/Sobol quasi-MC with >=N_req samples",
            1,
        )

    unacc = sum(1 for h in hazards if h["alarp_band"] == "UNACCEPTABLE")
    tol = sum(1 for h in hazards if h["alarp_band"] == "TOLERABLE_ALARP")
    acc = sum(1 for h in hazards if h["alarp_band"] == "ACCEPTABLE")
    if unacc > 0:
        verdict = "HOLD — UNACCEPTABLE RISK PRESENT"
    elif tol > 0:
        verdict = "CONDITIONAL — TOLERABLE (ALARP)"
    else:
        verdict = "ACCEPTABLE — SAFETY CASE CLEAR"

    return {
        "safety_case_verdict": verdict,
        "unacceptable_count": unacc,
        "tolerable_count": tol,
        "acceptable_count": acc,
        "max_rpn_initial": max((h["rpn_initial"] for h in hazards), default=0),
        "max_rpn_residual": max((h["rpn_residual"] for h in hazards), default=0),
        "hazards": hazards,
    }


# -------------------------------------------------------------------------
# 5. ASME V&V 20 MODEL CREDIBILITY & VALIDATION PEDIGREE
# -------------------------------------------------------------------------


@lru_cache(maxsize=1)
def _cached_exp_vv_benchmarks() -> dict[str, Any]:
    return run_experimental_validation_benchmarks()


def build_vv_credibility_summary(
    calibration_profile: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build ASME V&V 20 model credibility block from live experimental benchmarks & KB."""
    ev = _cached_exp_vv_benchmarks()
    kb = get_kb()
    all_passed = bool(ev.get("all_passed", False))
    passed_n = int(ev.get("passed_benchmarks", 0))
    total_n = int(ev.get("n_benchmarks", 0))
    twin_active = bool(isinstance(calibration_profile, dict) and len(calibration_profile) > 0)

    if all_passed and twin_active:
        grade = "V4 — Empirically Calibrated & Validated"
    elif all_passed:
        grade = "V3 — Literature & Wind-Tunnel Validated"
    else:
        grade = "V2 — Code-Verified Analytic"

    twin_summary = (
        f"Active twin ({', '.join(sorted(k for k in calibration_profile.keys() if not k.startswith('_'))[:5])})"
        if twin_active and calibration_profile is not None
        else "None (nominal physics-prior parameters)"
    )
    compact_benches = [
        {
            "benchmark_id": str(b.get("benchmark_id", "")),
            "domain": str(b.get("domain", "")),
            "title": str(b.get("title", "")),
            "source_ref": str(b.get("source_ref", "")),
            "metric": str(b.get("metric", "")),
            "computed": b.get("computed"),
            "tolerance": b.get("tolerance"),
            "status": str(b.get("status", "PASS" if b.get("passed") else "FAIL")),
        }
        for b in ev.get("benchmarks", [])
    ]
    return {
        "credibility_grade": grade,
        "standard": "ASME V&V 20-2009 / JCGM 100",
        "all_benchmarks_passed": all_passed,
        "benchmarks_passed": passed_n,
        "benchmarks_total": total_n,
        "pass_rate_pct": round(100.0 * passed_n / max(1, total_n), 1),
        "digital_twin_active": twin_active,
        "digital_twin_summary": twin_summary,
        "kb_equations_count": len(kb.formulas),
        "kb_sources_count": len(kb.sources),
        "kb_flagged_ids": sorted(f["formula_id"] for f in kb.formulas if f.get("is_flagged")),
        "benchmarks": compact_benches,
    }


def evaluate_swarm_salvo_attrition(
    n_attackers: int = 12,
    defender_shots: int = 18,
    pk_per_shot: float = 0.72,
    drone_cost_usd: float = 650.0,
    shot_cost_usd: float = 4.0,
) -> dict[str, Any]:
    """Apply Hughes-Armstrong stochastic salvo-attrition & saturation model (CU-16)."""
    from ammo_mc.equations_library import cu_16_salvo_swarm_attrition

    res = cu_16_salvo_swarm_attrition(
        n_attackers=int(n_attackers),
        defender_shots=int(defender_shots),
        pk_per_shot=float(pk_per_shot),
        drone_cost_usd=float(drone_cost_usd),
        shot_cost_usd=float(shot_cost_usd),
    )
    saturated = float(n_attackers) > float(res["saturation_threshold"])
    return {
        "n_attackers": int(n_attackers),
        "defender_shots": int(defender_shots),
        "pk_per_shot": round(float(pk_per_shot), 3),
        "expected_leakers": round(float(res["expected_leakers"]), 2),
        "zero_leaker_prob": round(float(res["zero_leaker_prob"]), 4),
        "saturation_threshold": int(res["saturation_threshold"]),
        "is_saturated": bool(saturated),
        "cost_exchange_ratio": round(float(res["cost_exchange_ratio"]), 4),
    }


def evaluate_capability_gap_matrix(
    asset_type: str = "fixed_site",
    urban_collateral_limit: str = "suburban",
    vehicle_speed_mps: float = 0.0,
    turret_max_elev_deg: float = 78.0,
    drone_models: list[str] | None = None,
) -> dict[str, Any]:
    """Evaluate 13 drones x 4 weather regimes x 3 attack profiles (156 cells) for PDR/CDR gap audit."""
    from ammo_mc.small_arms import get_drone_target_specs

    drone_specs = get_drone_target_specs()
    d_keys = list(drone_models) if drone_models else list(drone_specs.keys())
    weathers = ("clear_day", "overcast_dusk", "night_clear", "heavy_fog_rain")
    profiles = ("head_on_fast", "steep_top_attack", "noe_low_pop")
    wx_short = {"clear_day": "Clear", "overcast_dusk": "Dusk", "night_clear": "Night", "heavy_fog_rain": "Fog/Rain"}
    pr_short = {"head_on_fast": "HeadOn", "steep_top_attack": "TopAtk", "noe_low_pop": "NOE"}
    v_map = {"RED": 0, "AMBER": 1, "GREEN": 2}

    row_labels = [str(drone_specs[k]["name"])[:30] for k in d_keys]
    col_labels = [f"{wx_short[w]} / {pr_short[p]}" for w in weathers for p in profiles]

    cells: list[dict[str, Any]] = []
    z_verdict: list[list[int]] = []
    z_corridor: list[list[float]] = []
    green_n = amber_n = red_n = 0

    for d_key in d_keys:
        row_v: list[int] = []
        row_c: list[float] = []
        for wx in weathers:
            for prof in profiles:
                card = build_drone_defense_mission_card(
                    asset_type=asset_type,
                    drone_model=d_key,
                    attack_profile=prof,
                    weather=wx,
                    urban_collateral_limit=urban_collateral_limit,
                    vehicle_speed_mps=vehicle_speed_mps,
                    turret_max_elev_deg=turret_max_elev_deg,
                    include_cot_xml=False,
                    include_convoy_mc=False,
                )
                verd = str(card["readiness_verdict"])
                if verd == "GREEN":
                    green_n += 1
                elif verd == "AMBER":
                    amber_n += 1
                else:
                    red_n += 1
                corr = float(card["safe_corridor_m"])
                row_v.append(v_map.get(verd, 1))
                row_c.append(round(corr, 1))
                cells.append(
                    {
                        "drone_model": d_key,
                        "drone_name": str(card["drone_name"]),
                        "weather": wx,
                        "attack_profile": prof,
                        "verdict": verd,
                        "safe_corridor_m": round(corr, 1),
                        "min_safe_range_m": round(float(card["min_safe_intercept_range_m"]), 1),
                        "r_max_eff_m": round(float(card["r_max_effective_m"]), 1),
                        "recommended_primary": str(card["recommended_primary"]),
                        "bottleneck": str(card["limiting_bottleneck"]),
                    }
                )
        z_verdict.append(row_v)
        z_corridor.append(row_c)

    total = len(cells)
    worst = sorted(cells, key=lambda c: (v_map.get(c["verdict"], 1), c["safe_corridor_m"]))[:8]
    return {
        "asset_type": str(asset_type),
        "urban_collateral_limit": str(urban_collateral_limit),
        "turret_max_elev_deg": float(turret_max_elev_deg),
        "total_cells": total,
        "green_count": green_n,
        "amber_count": amber_n,
        "red_count": red_n,
        "readiness_pct": round(100.0 * green_n / max(1, total), 1),
        "row_labels": row_labels,
        "col_labels": col_labels,
        "z_verdict": z_verdict,
        "z_corridor_m": z_corridor,
        "cells": cells,
        "worst_blind_spots": worst,
    }


def compare_engineering_dossiers(
    dossier_a: dict[str, Any],
    dossier_b: dict[str, Any],
) -> dict[str, Any]:
    """Compare Rev A vs Rev B engineering dossiers for PDR-to-CDR design-change closeout."""
    dc_a, dc_b = dossier_a["document_control"], dossier_b["document_control"]
    rvm_a, rvm_b = dossier_a["requirements_matrix"], dossier_b["requirements_matrix"]
    eb_a, eb_b = dossier_a["error_budget"], dossier_b["error_budget"]
    top_a, top_b = dossier_a.get("topsis_tradeoff") or {}, dossier_b.get("topsis_tradeoff") or {}
    fm_a, fm_b = dossier_a.get("fmea_alarp") or {}, dossier_b.get("fmea_alarp") or {}

    hm_a = dossier_a.get("headline_metrics") or {}
    hm_b = dossier_b.get("headline_metrics") or {}
    lower_is_better_tokens = ("min_safe", "blind", "cep", "pe_", "recoil", "mass", "cost", "rpn", "breach")
    headline_deltas: dict[str, dict[str, float]] = {}
    improved_n = regressed_n = 0
    for k in sorted(set(hm_a) & set(hm_b)):
        va, vb = hm_a[k], hm_b[k]
        if isinstance(va, (int, float)) and isinstance(vb, (int, float)) and not isinstance(va, bool):
            d_val = float(vb) - float(va)
            headline_deltas[k] = {"rev_a": round(float(va), 3), "rev_b": round(float(vb), 3), "delta": round(d_val, 3)}
            if abs(d_val) > 1e-6:
                is_lower_better = any(tok in k.lower() for tok in lower_is_better_tokens)
                if (d_val < 0 and is_lower_better) or (d_val > 0 and not is_lower_better):
                    improved_n += 1
                else:
                    regressed_n += 1

    map_a = {r["req_id"]: r for r in rvm_a.get("rows", [])}
    map_b = {r["req_id"]: r for r in rvm_b.get("rows", [])}
    req_comp: list[dict[str, Any]] = []
    req_flipped: list[dict[str, Any]] = []
    for rid in sorted(set(map_a) | set(map_b)):
        ra, rb = map_a.get(rid, {}), map_b.get(rid, {})
        sa, sb = str(ra.get("status", "N/A")), str(rb.get("status", "N/A"))
        row = {
            "req_id": rid,
            "parameter": str(rb.get("parameter") or ra.get("parameter", "")),
            "status_a": sa,
            "status_b": sb,
            "measured_a": ra.get("measured_value"),
            "measured_b": rb.get("measured_value"),
            "margin_a_pct": ra.get("margin_pct"),
            "margin_b_pct": rb.get("margin_pct"),
            "transition": f"{sa} -> {sb}" if sa != sb else "UNCHANGED",
        }
        req_comp.append(row)
        if sa != sb:
            req_flipped.append(row)

    d_comp = float(rvm_b["compliance_pct"]) - float(rvm_a["compliance_pct"])
    d_u95 = float(eb_b["u_expanded"]) - float(eb_a["u_expanded"])
    d_cstar = float(top_b.get("recommended_closeness", 0.0)) - float(top_a.get("recommended_closeness", 0.0))
    d_rpn_i = int(fm_b.get("max_rpn_initial", 0)) - int(fm_a.get("max_rpn_initial", 0))
    d_rpn_r = int(fm_b.get("max_rpn_residual", 0)) - int(fm_a.get("max_rpn_residual", 0))
    gate_tr = f"{rvm_a['release_gate']} -> {rvm_b['release_gate']}"
    overall_imp = (d_comp > 0) or (d_comp == 0 and (d_rpn_i < 0 or d_cstar > 0 or d_u95 < 0))

    summary = (
        f"Gate {gate_tr} | Compliance {d_comp:+.1f} pp | ΔU95 {d_u95:+.2f} {eb_b['unit']} | "
        f"ΔTOPSIS C* {d_cstar:+.3f} | ΔMaxRPN {d_rpn_i:+d} | Flipped Reqs: {len(req_flipped)}"
    )
    return {
        "rev_a_id": f"{dc_a['document_id']} ({dc_a['revision']})",
        "rev_b_id": f"{dc_b['document_id']} ({dc_b['revision']})",
        "gate_transition": gate_tr,
        "delta_compliance_pct": round(d_comp, 1),
        "delta_u95": round(d_u95, 3),
        "delta_topsis_c_star": round(d_cstar, 4),
        "delta_max_rpn_initial": d_rpn_i,
        "delta_max_rpn_residual": d_rpn_r,
        "headline_deltas": headline_deltas,
        "requirements_comparison": req_comp,
        "requirements_flipped": req_flipped,
        "improved_metrics_count": improved_n,
        "regressed_metrics_count": regressed_n,
        "overall_improvement": bool(overall_imp),
        "change_summary": summary,
    }


def recommend_system_mitigations(dossier: dict[str, Any]) -> dict[str, Any]:
    """Evaluate ranked minimum-SWaP-C engineering mitigations to close failing/red requirements."""
    dc = dossier["document_control"]
    rvm = dossier["requirements_matrix"]
    fmea = dossier.get("fmea_alarp") or {}
    hm = dossier.get("headline_metrics") or {}
    base_gate = str(rvm["release_gate"])
    base_unacc = int(fmea.get("unacceptable_count", 0))
    base_corr = float(hm.get("safe_corridor_m", hm.get("mean_range_m", 0.0)))
    base_zenith = float(hm.get("zenith_blind_radius_m", 0.0))
    base_pk = float(hm.get("primary_pk_pct", 80.0))

    specs = [
        ("raise_gimbal_85deg", "High-Elevation 85° Gimbal Upgrade", 6.0, 14000.0, 0.0, -0.58, 1.5),
        ("upgrade_8bbl_hybrid_tss", "8-Barrel Dual-Ring Hybrid 12G TSS Array", 18.0, 9500.0, 14.0, 0.0, 4.5),
        ("all_weather_radar_lwir_fusion", "Ku-Band Micro-Doppler + Cooled LWIR Fusion", 14.0, 55000.0, 22.0, 0.0, 3.5),
        ("add_hpm_outer_tier", "25 GW HPM All-Weather Outer Blanket (SE-15/16)", 185.0, 420000.0, 165.0, 0.0, 7.0),
        ("add_35mm_ahead_layer", "35mm AHEAD Programmable Airburst Outer Tier", 260.0, 680000.0, 290.0, 0.0, 8.5),
    ]

    is_cuas = str(dc.get("domain", "cuas_mission")) == "cuas_mission"
    options: list[dict[str, Any]] = []
    for opt_id, label, d_mass, d_cost, d_corr, zenith_frac, d_pk in specs:
        corr_after = round(base_corr + (d_corr if is_cuas else 0.0), 1)
        zen_after = round(max(0.0, base_zenith * (1.0 + zenith_frac)), 1)
        pk_after = round(min(99.5, base_pk + d_pk), 1)
        proj_unacc = max(0, base_unacc - (2 if (d_corr >= 100.0 or (zenith_frac < 0 and base_zenith > 5.0)) else 1))
        closes_red = (corr_after >= 25.0 and pk_after >= 75.0 and (not is_cuas or zen_after <= 8.0 or d_corr >= 100.0))
        if closes_red and proj_unacc == 0:
            proj_gate = "APPROVED"
        elif proj_unacc < base_unacc or corr_after >= 20.0:
            proj_gate = "CONDITIONAL"
        else:
            proj_gate = base_gate
        gain_score = (max(0.0, corr_after - base_corr) * 0.4) + (max(0.0, base_zenith - zen_after) * 3.0) + (pk_after - base_pk) * 2.5 + (25.0 if closes_red else 0.0)
        swap_eff = gain_score / max(1.0, (d_mass / 10.0) + (d_cost / 25000.0))
        options.append(
            {
                "mitigation_id": opt_id,
                "label": label,
                "added_mass_kg": d_mass,
                "added_cost_usd": d_cost,
                "corridor_after_m": corr_after,
                "delta_corridor_m": round(corr_after - base_corr, 1),
                "zenith_blind_after_m": zen_after,
                "pk_after_pct": pk_after,
                "projected_unacceptable_hazards": proj_unacc,
                "projected_release_gate": proj_gate,
                "closes_red_cells": bool(closes_red),
                "swap_c_efficiency_score": round(swap_eff, 2),
            }
        )

    options.sort(key=lambda o: (o["closes_red_cells"], o["swap_c_efficiency_score"]), reverse=True)
    return {
        "document_id": str(dc["document_id"]),
        "baseline_gate": base_gate,
        "baseline_corridor_m": round(base_corr, 1),
        "baseline_zenith_blind_m": round(base_zenith, 1),
        "baseline_unacceptable_hazards": base_unacc,
        "best_minimum_swap_c_option": options[0]["label"] if options else "",
        "options": options,
    }


__all__ = [
    "TOPSIS_WEIGHT_PROFILES",
    "build_fmea_alarp_risk_register",
    "build_vv_credibility_summary",
    "compare_engineering_dossiers",
    "compute_live_gum_error_budget",
    "evaluate_ballistics_topsis_tradeoff",
    "evaluate_capability_gap_matrix",
    "evaluate_swarm_salvo_attrition",
    "evaluate_topsis_architecture_tradeoff",
    "propagate_dead_drone_carry_mc",
    "recommend_system_mitigations",
]
