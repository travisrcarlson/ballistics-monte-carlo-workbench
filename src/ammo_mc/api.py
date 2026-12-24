"""FastAPI REST API server for the Ammunition Monte Carlo Simulator (ammo-mc)."""

from __future__ import annotations

import os
import time
from typing import Any, Optional

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Response, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, PlainTextResponse
import numpy as np
from pydantic import BaseModel, Field

from ammo_mc.auth import verify_app_password
from ammo_mc.briefing_export import (
    generate_executive_briefing_pdf,
    generate_executive_briefing_pptx,
)
from ammo_mc.calibration import (
    calibrate_chronograph_from_csv,
    calibrate_drag_form_factor_from_csv,
    calibrate_shotgun_pattern_from_csv,
)
from ammo_mc.cuas_adversarial import run_adversarial_coevolution_ml
from ammo_mc.cuas_analytics import (
    analyze_cuas_sensitivity_tornado,
    build_cuas_site_geojson,
    compare_cuas_architectures_ab,
    get_cuas_comparator_presets,
    get_outer_layer_catalog,
    simulate_layered_cuas_defense_mc,
)
from ammo_mc.cuas_defense import (
    get_shotgun_presets,
    simulate_anti_drone_multishotgun_mc,
)
from ammo_mc.cuas_raid import simulate_unified_tactical_raid_mc
from ammo_mc.cuas_mission import (
    generate_cuas_trade_study_html,
    get_cuas_ammo_economics_catalog,
    get_kill_chain_sensor_catalog,
    get_magazine_system_specs,
    get_site_defense_presets,
    simulate_cuas_kill_chain_mc,
    simulate_cuas_sustained_logistics_mc,
    simulate_multiturret_site_defense_mc,
)
from ammo_mc.data import get_kb
from ammo_mc.export import geojson_to_str, summary_to_json_str
from ammo_mc.formulas_registry import USE_LIMITATION_NOTICE
from ammo_mc.gis import export_hazard_geojson
from ammo_mc.literature import (
    build_literature_audit_summary,
    get_provenance_map,
    search_literature,
)
from ammo_mc.mcdrag import McDragInputs, estimate_mcdrag
from ammo_mc.pipeline import GovernanceError, run_simulation
from ammo_mc.presets import get_preset, list_presets
from ammo_mc.schemas import AmmoDefinition, Scenario, SimulationResult
from ammo_mc.small_arms import (
    generate_multishotgun_array_layout,
    get_drone_aspect_presets,
    get_drone_target_specs,
)
from ammo_mc.cuas_scientific_vv import (
    calibrate_doppler_radar_drag,
    compute_epistemic_aleatory_uq_envelope,
    detect_and_parse_instrument_file,
    evaluate_sprt_live_sequence,
    generate_sample_blind_holdout_dataset,
    generate_sample_doppler_radar_csv,
    generate_sample_labradar_native_csv,
    generate_sample_shotstring_csv,
    parse_weather_and_shotstring_csv,
    plan_range_validation_doe,
    run_blind_holdout_validation,
    run_experimental_validation_benchmarks,
)
from ammo_mc.validation import (
    generate_vv_certificate_html,
    generate_vv_certificate_markdown,
    run_extended_vv_benchmarks,
    run_validation_suite,
)

app = FastAPI(
    title="Ammunition Monte Carlo API (ammo-mc)",
    description=(
        "Production REST API for stochastic ammunition effects, trajectory dispersion, "
        "fuze reliability, blast/fragmentation hazard modeling, and Counter-UAS trade studies."
    ),
    version="3.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

START_TIME = time.time()


def _to_json_safe(obj: Any) -> Any:
    """Recursively convert numpy arrays/scalars into plain JSON-serializable Python types."""
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def _verify_api_auth(
    authorization: Optional[str] = Header(default=None),
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
) -> None:
    """Optional Bearer / X-API-Key authentication gated by AMMO_MC_API_REQUIRE_AUTH."""
    req_auth = os.environ.get("AMMO_MC_API_REQUIRE_AUTH", "").strip().lower() in ("1", "true", "yes")
    if not req_auth:
        return
    token = ""
    if x_api_key:
        token = x_api_key.strip()
    elif authorization and authorization.lower().startswith("bearer "):
        token = authorization[7:].strip()
    if not token or not verify_app_password(token):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API credentials.",
            headers={"WWW-Authenticate": "Bearer"},
        )


class HealthResponse(BaseModel):
    status: str = "ok"
    version: str = "3.0.0"
    uptime_seconds: float
    use_limitation: str = USE_LIMITATION_NOTICE


class McDragRequest(BaseModel):
    calibre_m: float = Field(0.155, description="Calibre in metres")
    total_length_cal: float = Field(5.0, description="Total length in calibres")
    nose_length_cal: float = Field(2.5, description="Nose length in calibres")
    rt_over_r: float = Field(0.5, description="Tangent-radius / actual-ogive-radius")
    boattail_length_cal: float = Field(0.5, description="Boattail length in calibres")
    base_dia_cal: float = Field(0.85, description="Base diameter in calibres")
    meplat_dia_cal: float = Field(0.15, description="Meplat diameter in calibres")
    band_dia_cal: float = Field(1.0, description="Rotating band diameter in calibres")
    boundary_layer_code: str = Field("L/T", description="Boundary layer condition ('L/L', 'L/T', 'T/T')")
    identification: str = Field("Projectile", description="Identification tag")


class SimulateRequest(BaseModel):
    preset_id: Optional[str] = Field(None, description="Preset identifier to run (e.g. 'NOTIONAL-AR-01')")
    ammo: Optional[AmmoDefinition] = Field(None, description="Custom AmmoDefinition payload")
    scenario: Optional[Scenario] = Field(None, description="Custom Scenario payload")
    fidelity_override: Optional[str] = Field(None, description="Override fidelity ('L0', 'L1', 'L2', 'L3')")
    trials_override: Optional[int] = Field(None, description="Override trial / round count")


@app.get("/health", response_model=HealthResponse, tags=["System"])
def get_health() -> HealthResponse:
    """Return API health status, version, and official use limitation notice."""
    return HealthResponse(
        status="ok",
        version="3.1.0",
        uptime_seconds=round(time.time() - START_TIME, 2),
        use_limitation=USE_LIMITATION_NOTICE,
    )


@app.get("/taxonomy", tags=["Knowledge Base"])
def get_taxonomy() -> list[dict[str, Any]]:
    """List all 14 munition taxonomy classes with reference physical parameters."""
    kb = get_kb()
    return kb.taxonomy


@app.get("/formulas", tags=["Knowledge Base"])
def list_all_formulas(
    flagged_only: bool = Query(False, description="Filter for flagged formulas only"),
    domain: Optional[str] = Query(None, description="Filter by physics module / domain"),
    query: str = Query("", description="Filter by formula ID, name, variable, or source"),
) -> list[dict[str, Any]]:
    """List all 140 governing formulas with LaTeX, source IDs, sandbox support, and FLAG warnings."""
    from ammo_mc.equations_library import get_equation_catalog

    return get_equation_catalog(domain=domain, query=query, flagged_only=flagged_only)


@app.get("/formulas/sandbox/list", tags=["Knowledge Base"])
def list_sandbox_equations() -> dict[str, Any]:
    """List all interactive equation sandbox specifications supported for live evaluation & sweeps."""
    from ammo_mc.equations_library import EQUATION_SANDBOX_SPECS

    return {"total": len(EQUATION_SANDBOX_SPECS), "specs": list(EQUATION_SANDBOX_SPECS.values())}


@app.get("/formulas/compendium/markdown", tags=["Knowledge Base"])
def get_formulas_markdown_compendium(
    domain: Optional[str] = Query(None, description="Optional physics module filter"),
) -> PlainTextResponse:
    """Return full GitHub-ready Markdown + LaTeX compendium of all 166 formulas and 138 sources."""
    from ammo_mc.literature import export_equations_markdown

    return PlainTextResponse(content=export_equations_markdown(domain=domain), media_type="text/markdown")


class FormulaEvaluateRequest(BaseModel):
    formula_id: str = Field(..., description="Formula ID from /formulas/sandbox/list, e.g. EA-08")
    params: dict[str, Any] = Field(default_factory=dict, description="Parameter overrides")
    sweep_param: Optional[str] = Field(default=None, description="Optional parameter name for 1D sensitivity curve")
    sweep_start: Optional[float] = Field(default=None)
    sweep_stop: Optional[float] = Field(default=None)
    sweep_points: int = Field(default=30, ge=5, le=200)
    sweep_param_y: Optional[str] = Field(default=None, description="Optional second parameter for 2D trade-surface contour")
    sweep_y_start: Optional[float] = Field(default=None)
    sweep_y_stop: Optional[float] = Field(default=None)
    sweep_ny: int = Field(default=16, ge=5, le=60)


@app.post("/formulas/evaluate", tags=["Knowledge Base"], dependencies=[Depends(_verify_api_auth)])
def evaluate_formula_endpoint(req: FormulaEvaluateRequest) -> dict[str, Any]:
    """Evaluate a governed sandbox equation and optional 1D curve / 2D trade surface with provenance."""
    from ammo_mc.equations_library import (
        evaluate_sandbox_equation,
        sweep_sandbox_equation,
        sweep_sandbox_equation_2d,
    )

    try:
        out = evaluate_sandbox_equation(req.formula_id, req.params)
        if req.sweep_param is not None and req.sweep_param_y is not None and req.sweep_param_y != req.sweep_param:
            out["surface_2d"] = sweep_sandbox_equation_2d(
                req.formula_id,
                param_x=req.sweep_param,
                param_y=req.sweep_param_y,
                x_start=req.sweep_start,
                x_stop=req.sweep_stop,
                y_start=req.sweep_y_start,
                y_stop=req.sweep_y_stop,
                nx=min(req.sweep_points, 60),
                ny=req.sweep_ny,
                base_params=req.params,
            )
        elif req.sweep_param is not None:
            out["sweep"] = sweep_sandbox_equation(
                req.formula_id,
                sweep_param=req.sweep_param,
                start=req.sweep_start,
                stop=req.sweep_stop,
                points=req.sweep_points,
                base_params=req.params,
            )
        return _to_json_safe(out)
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND if isinstance(exc, KeyError) else status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@app.get("/formulas/{formula_id}", tags=["Knowledge Base"])
def get_formula_by_id(formula_id: str) -> dict[str, Any]:
    """Retrieve one governed formula entry by ID with linked sources and sandbox schema."""
    from ammo_mc.equations_library import EQUATION_SANDBOX_SPECS

    fid = formula_id.strip().upper()
    kb = get_kb()
    row = kb.formulas_by_id.get(fid)
    if row is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Unknown formula_id '{formula_id}'")
    sids = [s.strip() for s in str(row.get("source_id", "")).replace(",", ";").split(";") if s.strip()]
    linked_sources = [kb.sources_by_id[s] for s in sids if s in kb.sources_by_id]
    return {
        **row,
        "linked_sources": linked_sources,
        "is_sandbox_supported": fid in EQUATION_SANDBOX_SPECS,
        "sandbox_spec": EQUATION_SANDBOX_SPECS.get(fid),
    }


@app.get("/literature", tags=["Knowledge Base"])
def get_literature_endpoint(
    query: str = Query("", description="Search author, title, DOI, or keyword"),
    category: Optional[str] = Query(None, description="Filter by domain category"),
    workbench_slug: Optional[str] = Query(None, description="Filter by workbench slug"),
    doi_only: bool = Query(False, description="Only entries with peer-reviewed/RFC DOIs"),
) -> dict[str, Any]:
    """Return scientific literature sources, module provenance map, and audit summary."""
    return {
        "summary": build_literature_audit_summary(),
        "sources": search_literature(query=query, category=category, workbench_slug=workbench_slug, doi_only=doi_only),
        "module_provenance": get_provenance_map(),
    }


@app.get("/presets", tags=["Presets"])
def get_all_presets() -> list[dict[str, Any]]:
    """Return all shipped notional ammunition presets across taxonomy families."""
    return list_presets()


@app.get("/presets/{preset_id}", tags=["Presets"])
def get_preset_by_id(preset_id: str) -> dict[str, Any]:
    """Retrieve full AmmoDefinition and default Scenario JSON for a specified preset."""
    try:
        ammo, scn = get_preset(preset_id)
        return {"ammo": ammo.model_dump(), "scenario": scn.model_dump()}
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@app.post("/mcdrag", tags=["Aerodynamics"])
def post_mcdrag(req: McDragRequest) -> dict[str, Any]:
    """Run McCoy (1974) MCDRAG aerodynamic drag coefficient estimator."""
    inp = McDragInputs(
        d_ref_mm=req.calibre_m * 1000.0,
        total_length_cal=req.total_length_cal,
        nose_length_cal=req.nose_length_cal,
        rt_over_r=req.rt_over_r,
        boattail_length_cal=req.boattail_length_cal,
        base_dia_cal=req.base_dia_cal,
        meplat_dia_cal=req.meplat_dia_cal,
        band_dia_cal=req.band_dia_cal,
        boundary_layer_code=req.boundary_layer_code,
        identification=req.identification,
    )
    try:
        return estimate_mcdrag(inp)
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@app.get("/validate", tags=["Verification"])
def get_validation_suite(seed: int = 42, n_mc: int = 50_000) -> list[dict[str, Any]]:
    """Run the 22-case validation suite against Excel values and source tolerances."""
    return run_validation_suite(seed=seed, n_mc_v08=n_mc)


@app.get("/validate/benchmarks", tags=["Verification"])
def get_extended_vv_benchmarks(seed: int = 42, n_mc: int = 50_000) -> dict[str, Any]:
    """Run the 40-check V&V suite (22 workbook cases + 18 independent physics benchmarks)."""
    return _to_json_safe(run_extended_vv_benchmarks(seed=seed, n_mc_v08=n_mc))


@app.get("/validate/certificate", tags=["Verification"])
def get_vv_audit_certificate(
    format: str = Query("html", description="Certificate format: 'html', 'markdown', 'md', or 'json'."),
    seed: int = 42,
    n_mc: int = 50_000,
) -> Any:
    """Export an HTML, Markdown, or JSON V&V Audit Certificate."""
    fmt = format.strip().lower()
    if fmt not in ("html", "markdown", "md", "json"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Unsupported format. Choose from: 'html', 'markdown', 'md', or 'json'.",
        )
    report = run_extended_vv_benchmarks(seed=seed, n_mc_v08=n_mc)
    if fmt == "html":
        return HTMLResponse(content=generate_vv_certificate_html(report))
    if fmt in ("markdown", "md"):
        return Response(content=generate_vv_certificate_markdown(report), media_type="text/markdown; charset=utf-8")
    return _to_json_safe(report)


@app.post("/simulate", response_model=SimulationResult, tags=["Simulation"])
def post_simulate(req: SimulateRequest) -> SimulationResult:
    """Run a full Monte Carlo dispersion and terminal effects simulation."""
    if req.preset_id:
        try:
            ammo, scn = get_preset(req.preset_id)
        except KeyError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    elif req.ammo and req.scenario:
        ammo = req.ammo
        scn = req.scenario
    else:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Must supply either 'preset_id' or both 'ammo' and 'scenario'.",
        )

    if req.fidelity_override:
        scn.fidelity = req.fidelity_override.upper()  # type: ignore[assignment]
    if req.trials_override is not None:
        scn.n_trials = req.trials_override

    try:
        return run_simulation(ammo, scn)
    except GovernanceError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=f"Governance Block: {exc}") from exc
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc)) from exc


@app.post("/export/geojson", tags=["Export"])
def post_export_geojson(req: SimulateRequest) -> dict[str, Any]:
    """Execute simulation and return RFC 7946 GeoJSON FeatureCollection."""
    sim_res = post_simulate(req)
    if req.preset_id:
        _, scn = get_preset(req.preset_id)
    else:
        scn = req.scenario
    return export_hazard_geojson(sim_res, scenario=scn)


# -------------------------------------------------------------------------
# COUNTER-UAS TURRET ENGINEERING & TRADE-STUDY ENDPOINTS
# -------------------------------------------------------------------------

class CuasArrayRequest(BaseModel):
    layout_type: str = "circular"
    n_barrels: int = 6
    mount_radius_m: float = 0.20
    spacing_y_m: float = 0.30
    spacing_z_m: float = 0.30
    pointing_mode: str = "convergent"
    splay_angle_mrad: float = 0.0
    firing_mode: str = "balanced_pair_ripple"
    ripple_delay_ms: float = 10.0
    ammunition_preset: str = "12G_NO4_BUCK_C_UAS"
    inner_ammunition_preset: Optional[str] = None
    pellets_per_shot: Optional[int] = None
    default_choke: str = "Modified"
    default_barrel_length_in: float = 26.0
    target_distance_m: float = 35.0
    drone_model: str = "commercial_quad_medium"
    aspect_mode: str = "head_on_frontal"
    drone_velocity_mps: float = 15.0
    crosswind_mps: float = 0.0
    headwind_mps: float = 0.0
    ambient_temp_c: float = 15.0
    propellant_type: str = "double_base"
    drag_model: str = "compressible_re_m"
    use_rotor_solidity: bool = False
    use_v50_ballistic_limit: bool = False
    enable_ray_shielding: bool = False
    use_oblique_ricochet: bool = False
    shot_cup_separation_m: float = 0.0
    pattern_distribution: str = "gaussian"
    flyer_fraction: float = 0.12
    n_volleys: int = 20
    seed: int = 42


class CuasKillChainRequest(BaseModel):
    drone_model: str = "fpv_quad_small"
    aspect_mode: str = "head_on_frontal"
    drone_speed_mps: float = 28.0
    approach_altitude_m: float = 25.0
    weather: str = "clear_day"
    ambient_wind_mps: float = 5.0
    fiber_optic_autonomous: bool = False
    enabled_sensors: list[str] = Field(
        default_factory=lambda: ["micro_doppler_radar", "eoir_thermal_optical", "acoustic_array", "rf_c2_df"]
    )
    ai_classify_s: float = 0.6
    human_in_the_loop: bool = True
    human_auth_s: float = 1.2
    slew_angle_deg: float = 60.0
    turret_slew_rate_deg_s: float = 120.0
    max_weapon_range_m: float = 55.0
    keepout_breach_radius_m: float = 15.0
    n_barrels: int = 6
    ammunition_preset: str = "12G_NO4_BUCK_C_UAS"
    choke: str = "Modified"
    salvo_cycle_time_s: float = 0.85
    n_trials: int = 80
    seed: int = 42


class CuasSiteDefenseRequest(BaseModel):
    site_preset: str = "fob_compound_4_turret"
    custom_turrets: Optional[list[dict[str, Any]]] = None
    custom_obstacles: Optional[list[dict[str, Any]]] = None
    custom_nfz: Optional[list[dict[str, Any]]] = None
    terrain_preset: Optional[str] = None
    threat_altitude_m: float = 22.0
    threat_speed_mps: float = 22.0
    drone_model: str = "fpv_quad_small"
    weapon_max_range_m: float = 60.0
    elevation_sdz_range_m: float = 280.0
    n_raid_trials: int = 60
    seed: int = 42
    include_geojson: bool = False
    origin_lat: float = 32.9000
    origin_lon: float = -106.4000
    heading_deg: float = 0.0


class CuasUnifiedRaidRequest(BaseModel):
    site_preset: str = "fob_compound_4_turret"
    terrain_preset: Optional[str] = None
    sensors: list[str] = Field(
        default_factory=lambda: ["micro_doppler_radar", "eoir_thermal_optical", "rf_c2_df"]
    )
    weather_condition: str = "clear_day"
    n_drones: int = 10
    fiber_optic_fraction: float = 0.30
    drone_model: str = "fpv_quad_small"
    approach_pattern: str = "multi_vector_360"
    evasion_profile: str = "jinking_weave"
    threat_speed_mps: float = 22.0
    threat_altitude_m: float = 22.0
    ammunition_preset: str = "12G_NO4_BUCK_C_UAS"
    magazine_type: str = "box_10rd"
    weapon_max_range_m: float = 65.0
    n_mc_trials: int = 20
    seed: int = 42
    physics_fidelity: Optional[dict[str, Any]] = None


class CuasLogisticsRequest(BaseModel):
    n_waves: int = 6
    drones_per_wave: int = 4
    wave_interval_s: float = 45.0
    n_barrels: int = 6
    ammo_family: str = "12G_NO4_BUCK_C_UAS"
    magazine_type: str = "box_10rd"
    barrel_mass_kg: float = 1.15
    ambient_temp_c: float = 22.0
    target_range_m: float = 40.0
    drone_model: str = "fpv_quad_small"
    aspect_mode: str = "head_on_frontal"
    n_trials: int = 40
    seed: int = 42


class CuasCompareABRequest(BaseModel):
    configs: Optional[list[dict[str, Any]]] = None
    drone_model: str = "fpv_quad_small"
    aspect_mode: str = "head_on_frontal"
    target_distance_m: float = 40.0
    drone_speed_mps: float = 25.0
    weather: str = "clear_day"
    fiber_optic_autonomous: bool = False
    n_swarm_drones: int = 6
    n_waves: int = 4
    drones_per_wave: int = 3
    seed: int = 42


class CuasLayeredRequest(BaseModel):
    outer_layer_id: str = "rf_gnss_jammer"
    outer_magazine: Optional[int] = None
    n_waves: int = 5
    drones_per_wave: int = 5
    wave_interval_s: float = 40.0
    fiber_optic_fraction: float = 0.25
    weather: str = "clear_day"
    inner_n_barrels: int = 6
    inner_ammo_family: str = "12G_NO4_BUCK_C_UAS"
    inner_magazine_type: str = "box_10rd"
    target_range_m: float = 40.0
    drone_model: str = "fpv_quad_small"
    n_trials: int = 50
    seed: int = 42


class CuasSensitivityRequest(BaseModel):
    baseline_cfg: Optional[dict[str, Any]] = None
    perturbation_pct: float = 20.0
    n_trials: int = 60
    seed: int = 42


class CuasAdversarialRequest(BaseModel):
    n_generations: int = 5
    n_mc_episodes: int = 18
    mount_load_limit_kn: float = 3.5
    max_barrels: int = 10
    max_swarm_size: int = 8
    exploration_beta: float = 1.5
    w_zero_breach: float = 0.40
    w_kill_rate: float = 0.40
    cost_penalty_weight: float = 0.20
    stage1_profile: Optional[dict[str, Any]] = None
    seed: int = 42
    allow_hybrid: bool = False
    robust_uncertainty_mode: bool = False
    calibration_profile: Optional[dict[str, Any]] = None
    physics_fidelity: Optional[dict[str, Any]] = None


class CuasReportRequest(BaseModel):
    scenario_name: str = "Multi-Shotgun C-UAS Turret Engineering Trade Study"
    config: dict[str, Any] = Field(
        default_factory=lambda: {"n_barrels": 6, "ammo_family": "12G_NO4_BUCK_C_UAS", "target_range_m": 40.0}
    )
    array_summary: Optional[dict[str, Any]] = None
    aspect_table: Optional[list[dict[str, Any]]] = None
    kill_chain_summary: Optional[dict[str, Any]] = None
    logistics_summary: Optional[dict[str, Any]] = None
    economics_table: Optional[list[dict[str, Any]]] = None
    sdz_summary: Optional[dict[str, Any]] = None
    format: str = "html"


@app.get("/cuas/catalogs", tags=["C-UAS"], dependencies=[Depends(_verify_api_auth)])
def get_cuas_catalogs() -> dict[str, Any]:
    """Return C-UAS shotgun, drone, aspect, sensor, site, comparator & outer-layer catalogs."""
    return _to_json_safe(
        {
            "shotgun_presets": get_shotgun_presets(),
            "drone_models": get_drone_target_specs(),
            "aspect_presets": get_drone_aspect_presets(),
            "kill_chain_sensors": get_kill_chain_sensor_catalog(),
            "site_presets": get_site_defense_presets(),
            "ammo_economics": get_cuas_ammo_economics_catalog(),
            "magazines": get_magazine_system_specs(),
            "comparator_presets": get_cuas_comparator_presets(),
            "outer_layers": get_outer_layer_catalog(),
        }
    )


@app.post("/cuas/array", tags=["C-UAS"], dependencies=[Depends(_verify_api_auth)])
def post_cuas_array(req: CuasArrayRequest) -> dict[str, Any]:
    """Simulate Multi-Shotgun C-UAS Defense Array Monte Carlo volley engagement."""
    res = simulate_anti_drone_multishotgun_mc(**req.model_dump())
    return _to_json_safe(
        {
            "summary": res["summary"],
            "barrel_stats": res.get("barrel_stats", []),
            "component_kills": res.get("component_kills", {}),
        }
    )


class AnnexCPkRequest(BaseModel):
    distance_m: float = 50.0
    n_pellets: int = 170
    vulnerable_area_m2: float = 0.025
    theta_p_rad: float = 0.0067
    theta_aim_rad: float = 0.015
    pk_given_hit: float = 0.62
    n_shots: int = 3


@app.post("/cuas/annex-c-pk", tags=["C-UAS"], dependencies=[Depends(_verify_api_auth)])
def post_cuas_annex_c_pk(req: AnnexCPkRequest) -> dict[str, Any]:
    """Compute Poisson-Gaussian analytical single-shot Pk,1 and multi-shot Pk,n."""
    from ammo_mc.small_arms import compute_annex_c_analytical_pk

    return _to_json_safe(compute_annex_c_analytical_pk(**req.model_dump()))


@app.post("/cuas/kill-chain", tags=["C-UAS"], dependencies=[Depends(_verify_api_auth)])
def post_cuas_kill_chain(req: CuasKillChainRequest) -> dict[str, Any]:
    """Simulate Multi-Sensor C-UAS acquisition & human-in-the-loop kill chain."""
    return _to_json_safe(simulate_cuas_kill_chain_mc(**req.model_dump()))


@app.post("/cuas/site-defense", tags=["C-UAS"], dependencies=[Depends(_verify_api_auth)])
def post_cuas_site_defense(req: CuasSiteDefenseRequest) -> dict[str, Any]:
    """Simulate multi-turret 360-deg coverage, obstacles, DEM terrain masking, NFZ fallout & GeoJSON."""
    dem_obj = None
    if req.terrain_preset and req.terrain_preset != "flat_airfield":
        from ammo_mc.terrain_dem import build_preset_terrain_dem

        dem_obj = build_preset_terrain_dem(req.terrain_preset, origin_lat=req.origin_lat, origin_lon=req.origin_lon)

    res = simulate_multiturret_site_defense_mc(
        site_preset=req.site_preset,
        custom_turrets=req.custom_turrets,
        custom_obstacles=req.custom_obstacles,
        custom_nfz=req.custom_nfz,
        terrain_dem=dem_obj,
        threat_altitude_m=req.threat_altitude_m,
        threat_speed_mps=req.threat_speed_mps,
        drone_model=req.drone_model,
        weapon_max_range_m=req.weapon_max_range_m,
        elevation_sdz_range_m=req.elevation_sdz_range_m,
        n_raid_trials=req.n_raid_trials,
        seed=req.seed,
    )
    if req.include_geojson:
        res["geojson"] = build_cuas_site_geojson(
            res,
            origin_lat=req.origin_lat,
            origin_lon=req.origin_lon,
            sdz_radius_m=req.elevation_sdz_range_m,
            heading_deg=req.heading_deg,
        )
    return _to_json_safe(res)


@app.post("/cuas/unified-raid", tags=["C-UAS"], dependencies=[Depends(_verify_api_auth)])
def post_cuas_unified_raid(req: CuasUnifiedRaidRequest) -> dict[str, Any]:
    """Run Unified Dynamic 3D Cooperative Multi-Turret C-UAS Tactical Raid simulation."""
    dem_obj = None
    if req.terrain_preset and req.terrain_preset != "flat_airfield":
        from ammo_mc.terrain_dem import build_preset_terrain_dem

        dem_obj = build_preset_terrain_dem(req.terrain_preset)
    res = simulate_unified_tactical_raid_mc(
        site_preset=req.site_preset,
        terrain_dem=dem_obj,
        sensors=req.sensors,
        weather_condition=req.weather_condition,
        n_drones=req.n_drones,
        fiber_optic_fraction=req.fiber_optic_fraction,
        drone_model=req.drone_model,
        approach_pattern=req.approach_pattern,
        evasion_profile=req.evasion_profile,
        threat_speed_mps=req.threat_speed_mps,
        threat_altitude_m=req.threat_altitude_m,
        ammunition_preset=req.ammunition_preset,
        magazine_type=req.magazine_type,
        weapon_max_range_m=req.weapon_max_range_m,
        n_mc_trials=req.n_mc_trials,
        seed=req.seed,
        physics_fidelity=req.physics_fidelity,
    )
    return _to_json_safe(res)


@app.post("/cuas/logistics", tags=["C-UAS"], dependencies=[Depends(_verify_api_auth)])
def post_cuas_logistics(req: CuasLogisticsRequest) -> dict[str, Any]:
    """Simulate sustained multi-wave barrel heating, reloads, and $/kill economics."""
    return _to_json_safe(simulate_cuas_sustained_logistics_mc(**req.model_dump()))


@app.post("/cuas/compare-ab", tags=["C-UAS"], dependencies=[Depends(_verify_api_auth)])
def post_cuas_compare_ab(req: CuasCompareABRequest) -> dict[str, Any]:
    """Run normalized A/B/C turret architecture mission scorecard."""
    return _to_json_safe(compare_cuas_architectures_ab(**req.model_dump()))


@app.post("/cuas/layered-defense", tags=["C-UAS"], dependencies=[Depends(_verify_api_auth)])
def post_cuas_layered(req: CuasLayeredRequest) -> dict[str, Any]:
    """Simulate Outer Soft/Hard-Kill + Inner Multi-Shotgun paired layered defense."""
    return _to_json_safe(simulate_layered_cuas_defense_mc(**req.model_dump()))


@app.post("/cuas/sensitivity", tags=["C-UAS"], dependencies=[Depends(_verify_api_auth)])
def post_cuas_sensitivity(req: CuasSensitivityRequest) -> dict[str, Any]:
    """Run +/-% C-UAS Kill-Chain Tornado sensitivity & bottleneck ranking."""
    return _to_json_safe(analyze_cuas_sensitivity_tornado(**req.model_dump()))


@app.post("/cuas/adversarial", tags=["C-UAS"], dependencies=[Depends(_verify_api_auth)])
def post_cuas_adversarial(req: CuasAdversarialRequest) -> dict[str, Any]:
    """Run Adversarial Red-vs-Blue Competing Monte Carlo co-evolution & GP ML protection optimizer."""
    return _to_json_safe(run_adversarial_coevolution_ml(**req.model_dump()))


class CuasRlPolicyRequest(BaseModel):
    blue_config: Optional[dict[str, Any]] = None
    n_generations: int = 10
    pop_size: int = 12
    n_eval_episodes: int = 12
    seed: int = 42
    physics_fidelity: Optional[dict[str, Any]] = None


class CuasBattlespaceMlRequest(BaseModel):
    terrain_preset: str = "rolling_hills_fob"
    n_generations: int = 2
    n_mc_trials: int = 4
    max_turrets: int = 4
    seed: int = 42


class CuasTrackReplayRequest(BaseModel):
    csv_text: Optional[str] = None
    scenario: str = "evasive_fpv_dive"
    turret_config: Optional[dict[str, Any]] = None
    calibration_profile: Optional[dict[str, Any]] = None
    breach_radius_m: float = 12.0
    n_mc_trials: int = 25
    seed: int = 42
    physics_fidelity: Optional[dict[str, Any]] = None


class CuasSwapCRequest(BaseModel):
    n_barrels: int = 6
    barrel_length_in: float = 24.0
    layout_type: str = "circular"
    mount_radius_m: float = 0.20
    ammunition_preset: str = "12G_NO4_BUCK_C_UAS"
    magazine_type: str = "box_10rd"
    slew_rate_deg_s: float = 160.0
    default_choke: str = "Modified"
    pointing_mode: str = "convergent"
    splay_angle_mrad: float = 0.0
    firing_mode: str = "balanced_pair_ripple"
    ripple_delay_ms: float = 10.0
    hybrid_mode: bool = False


class CuasWizardRequest(BaseModel):
    drone_model: str = "fpv_quad_small"
    threat_speed_mps: float = 25.0
    required_range_m: float = 45.0
    mount_class: str = "light_ugv"
    budget_priority: str = "balanced"
    seed: int = 42
    physics_fidelity: Optional[dict[str, Any]] = None


class CuasDuelRequest(BaseModel):
    blue_config: dict[str, Any] = Field(default_factory=dict)
    red_config: dict[str, Any] = Field(default_factory=dict)
    mount_load_limit_kn: float = 4.0
    n_episodes: int = 24
    seed: int = 42
    physics_fidelity: Optional[dict[str, Any]] = None


@app.post("/cuas/rl-policy", tags=["C-UAS"], dependencies=[Depends(_verify_api_auth)])
def post_cuas_rl_policy(req: CuasRlPolicyRequest) -> dict[str, Any]:
    """Train and benchmark dynamic shot-by-shot neural fire-control policy."""
    from ammo_mc.cuas_rl_policy import train_fire_control_policy_es

    return _to_json_safe(train_fire_control_policy_es(**req.model_dump()))


@app.post("/cuas/battlespace-ml", tags=["C-UAS"], dependencies=[Depends(_verify_api_auth)])
def post_cuas_battlespace_ml(req: CuasBattlespaceMlRequest) -> dict[str, Any]:
    """Co-evolve multi-turret 3D battlespace architectures against heterogeneous Red swarm packages."""
    from ammo_mc.cuas_battlespace_ml import run_battlespace_coevolution_mc

    return _to_json_safe(run_battlespace_coevolution_mc(**req.model_dump()))


@app.post("/cuas/track-replay", tags=["C-UAS"], dependencies=[Depends(_verify_api_auth)])
def post_cuas_track_replay(req: CuasTrackReplayRequest) -> dict[str, Any]:
    """Replay recorded ENU/GPS drone flight tracks against calibrated multi-barrel turret."""
    from ammo_mc.cuas_track_replay import (
        generate_sample_drone_track_csv,
        simulate_recorded_track_engagement_mc,
    )

    csv_txt = req.csv_text or generate_sample_drone_track_csv(scenario=req.scenario, seed=req.seed)
    try:
        res = simulate_recorded_track_engagement_mc(
            csv_txt,
            turret_config=req.turret_config,
            calibration_profile=req.calibration_profile,
            breach_radius_m=req.breach_radius_m,
            n_mc_trials=req.n_mc_trials,
            seed=req.seed,
            physics_fidelity=req.physics_fidelity,
        )
        return _to_json_safe(res)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@app.post("/cuas/swap-c", tags=["C-UAS"], dependencies=[Depends(_verify_api_auth)])
def post_cuas_swap_c(req: CuasSwapCRequest) -> dict[str, Any]:
    """Compute C-UAS turret sub-assembly SWaP-C mass, power, inertia & BOM budget."""
    from ammo_mc.cuas_hardware import estimate_turret_swap_c

    return _to_json_safe(
        estimate_turret_swap_c(
            n_barrels=req.n_barrels,
            barrel_length_in=req.barrel_length_in,
            layout_type=req.layout_type,
            mount_radius_m=req.mount_radius_m,
            ammunition_preset=req.ammunition_preset,
            magazine_type=req.magazine_type,
            slew_rate_deg_s=req.slew_rate_deg_s,
            firing_mode=req.firing_mode,
            ripple_delay_ms=req.ripple_delay_ms,
            hybrid_mode=req.hybrid_mode,
        )
    )


@app.post("/cuas/cad/dxf", tags=["C-UAS", "Export"], dependencies=[Depends(_verify_api_auth)])
def post_cuas_cad_dxf(req: CuasSwapCRequest) -> Response:
    """Export parametric 2D muzzle-clamp plate AutoCAD ASCII DXF drawing."""
    from ammo_mc.cuas_hardware import export_muzzle_plate_dxf

    bbls = generate_multishotgun_array_layout(
        layout_type=req.layout_type,
        n_barrels=req.n_barrels,
        mount_radius_m=req.mount_radius_m,
        default_choke=req.default_choke,
        default_barrel_length_in=req.barrel_length_in,
        default_ammunition_preset=req.ammunition_preset,
    )
    dxf_txt = export_muzzle_plate_dxf(
        barrels=bbls,
        layout_type=req.layout_type,
        title=f"{req.n_barrels}B {req.layout_type.title()} Muzzle Clamp",
        splay_angle_mrad=req.splay_angle_mrad,
        pointing_mode=req.pointing_mode,
    )
    return Response(
        content=dxf_txt.encode("utf-8"),
        media_type="application/dxf",
        headers={"Content-Disposition": "attachment; filename=cuas_muzzle_plate.dxf"},
    )


@app.post("/cuas/cad/svg", tags=["C-UAS", "Export"], dependencies=[Depends(_verify_api_auth)])
def post_cuas_cad_svg(req: CuasSwapCRequest) -> Response:
    """Export parametric 2D muzzle-clamp plate scaled vector SVG blueprint."""
    from ammo_mc.cuas_hardware import export_muzzle_plate_svg

    bbls = generate_multishotgun_array_layout(
        layout_type=req.layout_type,
        n_barrels=req.n_barrels,
        mount_radius_m=req.mount_radius_m,
        default_choke=req.default_choke,
        default_barrel_length_in=req.barrel_length_in,
        default_ammunition_preset=req.ammunition_preset,
    )
    svg_txt = export_muzzle_plate_svg(
        barrels=bbls,
        layout_type=req.layout_type,
        title=f"{req.n_barrels}B {req.layout_type.title()} Muzzle Clamp",
        splay_angle_mrad=req.splay_angle_mrad,
        pointing_mode=req.pointing_mode,
    )
    return Response(
        content=svg_txt.encode("utf-8"),
        media_type="image/svg+xml",
        headers={"Content-Disposition": "attachment; filename=cuas_muzzle_plate.svg"},
    )


@app.post("/cuas/wizard", tags=["C-UAS"], dependencies=[Depends(_verify_api_auth)])
def post_cuas_wizard(req: CuasWizardRequest) -> dict[str, Any]:
    """Run 3-Click C-UAS Turret Sizing Wizard across 12 turret archetypes & mount constraints."""
    from ammo_mc.cuas_wizard import run_turret_sizing_wizard

    return _to_json_safe(run_turret_sizing_wizard(**req.model_dump()))


@app.post("/cuas/duel", tags=["C-UAS"], dependencies=[Depends(_verify_api_auth)])
def post_cuas_duel(req: CuasDuelRequest) -> dict[str, Any]:
    """Run Red-vs-Blue duel diagnostic with leaker failure-mode attribution & prescriptions."""
    from ammo_mc.cuas_wizard import run_red_vs_blue_duel_diagnostic

    return _to_json_safe(run_red_vs_blue_duel_diagnostic(**req.model_dump()))


class CuasStlAndFeaRequest(CuasSwapCRequest):
    plate_thickness_mm: float = 22.0
    material: str = "7075-T6"
    bolt_grade: str = "8.8"


@app.post("/cuas/cad/stl", tags=["C-UAS", "Export"], dependencies=[Depends(_verify_api_auth)])
def post_cuas_cad_stl(req: CuasStlAndFeaRequest) -> Response:
    """Export parametric extruded 3D watertight ASCII STL solid of the muzzle clamp plate."""
    from ammo_mc.cuas_hardware import export_muzzle_plate_stl

    bbls = generate_multishotgun_array_layout(
        layout_type=req.layout_type,
        n_barrels=req.n_barrels,
        mount_radius_m=req.mount_radius_m,
        default_choke=req.default_choke,
        default_barrel_length_in=req.barrel_length_in,
        default_ammunition_preset=req.ammunition_preset,
    )
    stl_txt = export_muzzle_plate_stl(
        barrels=bbls,
        layout_type=req.layout_type,
        plate_thickness_mm=req.plate_thickness_mm,
        title=f"cuas_{req.layout_type}_{req.n_barrels}bbl_clamp",
    )
    return Response(
        content=stl_txt.encode("utf-8"),
        media_type="model/stl",
        headers={"Content-Disposition": "attachment; filename=cuas_muzzle_plate.stl"},
    )


@app.post("/cuas/hardware/fea", tags=["C-UAS"], dependencies=[Depends(_verify_api_auth)])
def post_cuas_hardware_fea(req: CuasStlAndFeaRequest) -> dict[str, Any]:
    """Run first-principles bolt-shear, bearing & geometric ligament FEA sanity check."""
    from ammo_mc.cuas_hardware import estimate_turret_swap_c, evaluate_muzzle_plate_fea

    swap = estimate_turret_swap_c(
        n_barrels=req.n_barrels,
        barrel_length_in=req.barrel_length_in,
        layout_type=req.layout_type,
        mount_radius_m=req.mount_radius_m,
        ammunition_preset=req.ammunition_preset,
        firing_mode=req.firing_mode,
        ripple_delay_ms=req.ripple_delay_ms,
        hybrid_mode=req.hybrid_mode,
    )
    bbls = generate_multishotgun_array_layout(
        layout_type=req.layout_type,
        n_barrels=req.n_barrels,
        mount_radius_m=req.mount_radius_m,
        default_choke=req.default_choke,
        default_barrel_length_in=req.barrel_length_in,
        default_ammunition_preset=req.ammunition_preset,
    )
    return _to_json_safe(
        evaluate_muzzle_plate_fea(
            barrels=bbls,
            layout_type=req.layout_type,
            peak_recoil_force_kn=float(swap["summary"]["peak_recoil_force_kn"]),
            plate_thickness_mm=req.plate_thickness_mm,
            material=req.material,
            bolt_grade=req.bolt_grade,
        )
    )


class CuasSafetyEnvelopeRequest(BaseModel):
    n_barrels: int = 6
    barrels_per_burst: int = 2
    ammunition_preset: str = "12G_NO4_BUCK_C_UAS"
    default_choke: str = "Modified"
    default_barrel_length_in: float = 24.0
    firing_elevation_deg: float = 35.0
    firing_azimuth_deg: float = 0.0
    turret_height_m: float = 2.0
    wind_downrange_mps: float = 0.0
    wind_crossrange_mps: float = 0.0
    environment_type: str = "urban_permissive"
    calibration_profile: Optional[dict[str, Any]] = None
    n_sample_pellets: int = 200
    seed: int = 42


@app.post("/cuas/safety-envelope", tags=["C-UAS", "Safety"], dependencies=[Depends(_verify_api_auth)])
def post_cuas_safety_envelope(req: CuasSafetyEnvelopeRequest) -> dict[str, Any]:
    """Compute acoustic muzzle-blast dB contours, danger cone & falling-pellet collateral risk tiers."""
    from ammo_mc.cuas_safety_envelope import evaluate_cuas_collateral_safety_envelope

    return _to_json_safe(evaluate_cuas_collateral_safety_envelope(**req.model_dump()))


class CuasHilTraceRequest(BaseModel):
    policy_dict: Optional[dict[str, Any]] = None
    track_csv_or_scenario: str = "evasive_fpv_dive"
    blue_config: Optional[dict[str, Any]] = None
    calibration_profile: Optional[dict[str, Any]] = None
    dt_ms: float = 100.0
    breach_radius_m: float = 12.0


@app.post("/cuas/hil-trace", tags=["C-UAS"], dependencies=[Depends(_verify_api_auth)])
def post_cuas_hil_trace(req: CuasHilTraceRequest) -> dict[str, Any]:
    """Step RL fire-control policy through recorded drone telemetry millisecond-by-millisecond."""
    from ammo_mc.cuas_rl_policy import run_hil_fire_control_trace

    return _to_json_safe(
        run_hil_fire_control_trace(
            policy_or_dict=req.policy_dict,
            track_csv_or_scenario=req.track_csv_or_scenario,
            blue_config=req.blue_config,
            calibration_profile=req.calibration_profile,
            dt_ms=req.dt_ms,
            breach_radius_m=req.breach_radius_m,
        )
    )


class CalibrateMultiRangeRequest(BaseModel):
    rows_or_csv: Optional[Any] = None
    nominal_choke: str = "Modified"
    ammunition_preset: str = "12G_NO4_BUCK_C_UAS"


class CalibratePhotoPatternRequest(BaseModel):
    image_base64: Optional[str] = None
    use_synthetic_sample: bool = True
    board_width_m: float = 1.0
    board_height_m: float = 1.0
    range_m: float = 36.58
    nominal_choke: str = "Modified"
    ammunition_preset: str = "12G_NO4_BUCK_C_UAS"
    threshold_sigma: float = 2.6
    corner_points_px: Optional[list[tuple[float, float]]] = None
    auto_detect_fiducials: bool = False


class CalibrateLethalityRequest(BaseModel):
    trials_or_csv: Optional[Any] = None
    drone_model: str = "fpv_quad_small"
    base_twin: Optional[dict[str, Any]] = None


class CalibrateHardwareBenchRequest(BaseModel):
    nominal_turret_cfg: Optional[dict[str, Any]] = None
    bench_measurements: Optional[dict[str, Any]] = None


class CalibrateTrackerRequest(BaseModel):
    rows_or_csv: Optional[Any] = None
    sensor_preset: str = "Sensor_Fused_Radar_EOIR"


class CalibrateDesignDeltaRequest(BaseModel):
    turret_cfg: Optional[dict[str, Any]] = None
    calibration_twin: Optional[dict[str, Any]] = None
    drone_model: str = "fpv_quad_small"
    required_range_m: float = 45.0
    mount_class: str = "light_ugv"


class CalibrationProfileSaveRequest(BaseModel):
    name: str
    twin: dict[str, Any]
    notes: str = ""
    tags: Optional[list[str]] = None
    profile_id: Optional[str] = None


@app.post("/cuas/calibrate/multirange", tags=["Calibration"], dependencies=[Depends(_verify_api_auth)])
def post_calibrate_multirange(req: CalibrateMultiRangeRequest) -> dict[str, Any]:
    """Fit multi-range pattern spread factor, range exponent & pellet Cd scale."""
    from ammo_mc.cuas_calibration_twin import (
        calibrate_multirange_pattern_and_drag,
        generate_sample_multirange_pattern_rows,
    )

    rows = req.rows_or_csv if req.rows_or_csv is not None else generate_sample_multirange_pattern_rows(nominal_choke=req.nominal_choke)
    try:
        return _to_json_safe(calibrate_multirange_pattern_and_drag(rows, nominal_choke=req.nominal_choke, ammunition_preset=req.ammunition_preset))
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@app.post("/cuas/calibrate/pattern-photo", tags=["Calibration"], dependencies=[Depends(_verify_api_auth)])
def post_calibrate_pattern_photo(req: CalibratePhotoPatternRequest) -> dict[str, Any]:
    """Digitize target-board photo holes and fit calibrated Rayleigh dispersion."""
    import base64
    from ammo_mc.cuas_calibration_twin import (
        digitize_pattern_board_image,
        generate_synthetic_pattern_board_png,
    )

    if req.image_base64:
        img_bytes = base64.b64decode(req.image_base64)
    elif req.use_synthetic_sample:
        img_bytes = generate_synthetic_pattern_board_png(range_m=req.range_m, nominal_choke=req.nominal_choke)
    else:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Provide `image_base64` or set `use_synthetic_sample=true`.")
    try:
        return _to_json_safe(
            digitize_pattern_board_image(
                img_bytes,
                board_width_m=req.board_width_m,
                board_height_m=req.board_height_m,
                range_m=req.range_m,
                nominal_choke=req.nominal_choke,
                ammunition_preset=req.ammunition_preset,
                threshold_sigma=req.threshold_sigma,
                corner_points_px=req.corner_points_px,
                auto_detect_fiducials=req.auto_detect_fiducials,
            )
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@app.post("/cuas/calibrate/lethality", tags=["Calibration"], dependencies=[Depends(_verify_api_auth)])
def post_calibrate_lethality(req: CalibrateLethalityRequest) -> dict[str, Any]:
    """Bayesian MAP calibration of drone A_vuln & E_crit against live-fire shoot-down trials."""
    from ammo_mc.cuas_calibration_twin import (
        calibrate_livefire_drone_lethality,
        generate_sample_livefire_drone_trials,
    )

    trials = req.trials_or_csv if req.trials_or_csv is not None else generate_sample_livefire_drone_trials(drone_model=req.drone_model)
    try:
        return _to_json_safe(calibrate_livefire_drone_lethality(trials, drone_model=req.drone_model, base_twin=req.base_twin))
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@app.post("/cuas/calibrate/hardware", tags=["Calibration"], dependencies=[Depends(_verify_api_auth)])
def post_calibrate_hardware(req: CalibrateHardwareBenchRequest) -> dict[str, Any]:
    """Calibrate turret recoil force, settle/slew times, mass & barrel zero scatter vs bench measurements."""
    from ammo_mc.cuas_calibration_twin import (
        calibrate_hardware_bench_tests,
        generate_sample_hardware_bench_tests,
    )

    bm = req.bench_measurements if req.bench_measurements is not None else generate_sample_hardware_bench_tests()
    return _to_json_safe(calibrate_hardware_bench_tests(req.nominal_turret_cfg, bm))


@app.post("/cuas/calibrate/tracker", tags=["Calibration"], dependencies=[Depends(_verify_api_auth)])
def post_calibrate_tracker(req: CalibrateTrackerRequest) -> dict[str, Any]:
    """Calibrate sensor RMS angular tracking jitter, latency & OTM residual LOS jitter."""
    from ammo_mc.cuas_calibration_twin import (
        calibrate_tracker_telemetry,
        generate_sample_tracker_test_rows,
    )

    rows = req.rows_or_csv if req.rows_or_csv is not None else generate_sample_tracker_test_rows(sensor_preset=req.sensor_preset)
    try:
        return _to_json_safe(calibrate_tracker_telemetry(rows, sensor_preset=req.sensor_preset))
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@app.post("/cuas/calibrate/design-delta", tags=["Calibration"], dependencies=[Depends(_verify_api_auth)])
def post_calibrate_design_delta(req: CalibrateDesignDeltaRequest) -> dict[str, Any]:
    """Compute Nominal vs Calibrated design drift, Top-3 design fixes & active test recommendations."""
    from ammo_mc.cuas_calibration_twin import (
        analyze_calibration_design_delta,
        recommend_next_range_tests,
    )

    drift = analyze_calibration_design_delta(**req.model_dump())
    plan = recommend_next_range_tests(
        req.turret_cfg,
        req.calibration_twin,
        drone_model=req.drone_model,
        target_range_m=req.required_range_m,
    )
    return _to_json_safe({"drift": drift, "test_plan": plan})


@app.get("/cuas/calibration-profiles", tags=["Calibration"], dependencies=[Depends(_verify_api_auth)])
def get_calibration_profiles(search: str = Query(default="")) -> dict[str, Any]:
    """List saved Digital Twin calibration profiles from persistent SQLite library."""
    from ammo_mc.cuas_calibration_twin import CalibrationProfileStore

    return _to_json_safe({"profiles": CalibrationProfileStore().list_profiles(search=search)})


@app.post("/cuas/calibration-profiles", tags=["Calibration"], dependencies=[Depends(_verify_api_auth)])
def post_calibration_profile(req: CalibrationProfileSaveRequest) -> dict[str, Any]:
    """Save or update a named Digital Twin calibration profile in SQLite store."""
    from ammo_mc.cuas_calibration_twin import CalibrationProfileStore

    return _to_json_safe(CalibrationProfileStore().save_profile(**req.model_dump()))


class CuasBlindHoldoutRequest(BaseModel):
    pattern_rows: Optional[list[dict[str, Any]]] = None
    livefire_rows: Optional[list[dict[str, Any]]] = None
    holdout_ranges_m: tuple[float, ...] = (65.0, 75.0)
    nominal_choke: str = "Modified"
    ammunition_preset: str = "12G_NO4_BUCK_C_UAS"
    drone_model: str = "fpv_14in_36cm_pg7m"
    seed: int = 42


class CuasUqEnvelopeRequest(BaseModel):
    distance_stations_m: tuple[float, ...] = (20.0, 35.0, 50.0, 65.0, 75.0)
    twin_profile: Optional[dict[str, Any]] = None
    layout_type: str = "quincunx"
    n_barrels: int = 5
    mount_radius_m: float = 0.30
    ammunition_preset: str = "ALDA_BUCKSHOT_12_76_COPPER_32G"
    default_choke: str = "Modified"
    drone_model: str = "fpv_14in_36cm_pg7m"
    n_epistemic_draws: int = 8
    n_volleys_per_draw: int = 8
    seed: int = 42


class CuasDoePlanRequest(BaseModel):
    target_range_m: float = 50.0
    p0: float = 0.50
    p1: float = 0.80
    alpha: float = 0.05
    beta: float = 0.10


class CuasDopplerDragRequest(BaseModel):
    csv_data: Optional[str] = None
    nominal_v0_mps: float = 415.0
    ammunition_preset: str = "ALDA_BUCKSHOT_12_76_COPPER_32G"


class CuasShotStringRequest(BaseModel):
    csv_data: Optional[str] = None
    range_m: float = 50.0


@app.get("/cuas/vv/experimental-benchmarks", tags=["Scientific V&V"], dependencies=[Depends(_verify_api_auth)])
def get_experimental_benchmarks() -> dict[str, Any]:
    """Run published aerodynamic, patterning, shot-string, V50 & rotor-solidity benchmarks (E-01..E-06)."""
    return _to_json_safe(run_experimental_validation_benchmarks())


@app.post("/cuas/vv/blind-holdout", tags=["Scientific V&V"], dependencies=[Depends(_verify_api_auth)])
def post_cuas_blind_holdout(req: CuasBlindHoldoutRequest) -> dict[str, Any]:
    """Train Digital Twin on training ranges and evaluate blind holdout predictive error against ASME V&V 20."""
    pat_rows = req.pattern_rows
    lf_rows = req.livefire_rows
    if not pat_rows:
        sample_ds = generate_sample_blind_holdout_dataset(nominal_choke=req.nominal_choke, ammunition_preset=req.ammunition_preset)
        pat_rows = sample_ds["pattern_rows"]
        lf_rows = sample_ds["livefire_rows"]
    res = run_blind_holdout_validation(
        pattern_rows=pat_rows,
        livefire_rows=lf_rows,
        holdout_ranges_m=req.holdout_ranges_m,
        nominal_choke=req.nominal_choke,
        ammunition_preset=req.ammunition_preset,
        drone_model=req.drone_model,
        seed=req.seed,
    )
    return _to_json_safe(res)


@app.post("/cuas/vv/uq-envelope", tags=["Scientific V&V"], dependencies=[Depends(_verify_api_auth)])
def post_cuas_uq_envelope(req: CuasUqEnvelopeRequest) -> dict[str, Any]:
    """Propagate nested epistemic (twin posterior SE) x aleatory (MC shot cloud) UQ P-box envelope."""
    res = compute_epistemic_aleatory_uq_envelope(
        distance_stations_m=req.distance_stations_m,
        twin_profile=req.twin_profile,
        layout_type=req.layout_type,
        n_barrels=req.n_barrels,
        mount_radius_m=req.mount_radius_m,
        ammunition_preset=req.ammunition_preset,
        default_choke=req.default_choke,
        drone_model=req.drone_model,
        n_epistemic_draws=req.n_epistemic_draws,
        n_volleys_per_draw=req.n_volleys_per_draw,
        seed=req.seed,
    )
    return _to_json_safe(res)


@app.post("/cuas/vv/doe-plan", tags=["Scientific V&V"], dependencies=[Depends(_verify_api_auth)])
def post_cuas_doe_plan(req: CuasDoePlanRequest) -> dict[str, Any]:
    """Generate pre-test Design of Experiments sample size, range stations, and Wald SPRT stopping boundaries."""
    res = plan_range_validation_doe(
        target_range_m=req.target_range_m,
        p0=req.p0,
        p1=req.p1,
        alpha=req.alpha,
        beta=req.beta,
    )
    return _to_json_safe(res)


@app.post("/cuas/calibrate/doppler-drag", tags=["Calibration"], dependencies=[Depends(_verify_api_auth)])
def post_calibrate_doppler_drag(req: CuasDopplerDragRequest) -> dict[str, Any]:
    """Calibrate in-flight pellet drag Cd scale and initial velocity from Doppler radar track CSV."""
    csv_text = req.csv_data or generate_sample_doppler_radar_csv(ammunition_preset=req.ammunition_preset)
    res = calibrate_doppler_radar_drag(
        csv_text,
        nominal_v0_mps=req.nominal_v0_mps,
        ammunition_preset=req.ammunition_preset,
    )
    return _to_json_safe(res)


@app.post("/cuas/calibrate/shotstring", tags=["Calibration"], dependencies=[Depends(_verify_api_auth)])
def post_calibrate_shotstring(req: CuasShotStringRequest) -> dict[str, Any]:
    """Parse weather met conditions and acoustic/optical shot-string temporal elongation."""
    csv_text = req.csv_data or generate_sample_shotstring_csv(range_m=req.range_m)
    res = parse_weather_and_shotstring_csv(csv_text, range_m=req.range_m)
    return _to_json_safe(res)


class CuasSprtLiveRequest(BaseModel):
    outcomes: list[int] = Field(default_factory=lambda: [1, 1, 1, 1, 1, 1])
    sprt_p0: float = 0.65
    sprt_p1: float = 0.85
    alpha: float = 0.05
    power: float = 0.80
    range_m: float = 45.0
    ammunition_preset: str = "12G_NO4_BUCK_C_UAS"
    choke: str = "Modified"


class CuasParseInstrumentRequest(BaseModel):
    filename: str = "labradar_sample.csv"
    content_base64: Optional[str] = None
    csv_text: Optional[str] = None


class CuasStlVulnerabilityRequest(BaseModel):
    stl_base64: Optional[str] = None
    drone_type: str = "quadcopter"
    aspect_mode: str = "head_on_frontal"
    drone_pitch_deg: float = -15.0
    drone_yaw_deg: float = 0.0
    drone_roll_deg: float = 0.0
    grid_res: int = 36


@app.post("/cuas/vv/sprt-live", tags=["Scientific V&V"], dependencies=[Depends(_verify_api_auth)])
def post_cuas_vv_sprt_live(req: CuasSprtLiveRequest) -> dict[str, Any]:
    """Evaluate live sequential shot-by-shot Wald SPRT trajectory and Clopper-Pearson intervals."""
    return _to_json_safe(evaluate_sprt_live_sequence(**req.model_dump()))


@app.post("/cuas/calibrate/parse-instrument", tags=["Calibration"], dependencies=[Depends(_verify_api_auth)])
def post_cuas_parse_instrument(req: CuasParseInstrumentRequest) -> dict[str, Any]:
    """Auto-detect and parse native LabRadar, Garmin Xero C1, Kestrel LiNK, or PX4 telemetry."""
    import base64

    if req.content_base64:
        raw = base64.b64decode(req.content_base64)
    elif req.csv_text is not None:
        raw = req.csv_text.encode("utf-8")
    else:
        raw = generate_sample_labradar_native_csv().encode("utf-8")
    return _to_json_safe(detect_and_parse_instrument_file(req.filename, raw))


@app.get("/cuas/calibrate/fiducial-board-pdf", tags=["Calibration", "Export"], dependencies=[Depends(_verify_api_auth)])
def get_cuas_fiducial_board_pdf(
    board_width_m: float = Query(default=1.0),
    board_height_m: float = Query(default=1.0),
) -> Response:
    """Download printable 4-fiducial checkerboard patterning board PDF."""
    from ammo_mc.cuas_calibration_twin import generate_printable_fiducial_board_pdf

    pdf_bytes = generate_printable_fiducial_board_pdf(board_width_m=board_width_m, board_height_m=board_height_m)
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": "attachment; filename=cuas_fiducial_pattern_board.pdf"},
    )


@app.post("/cuas/geometry/stl-vulnerability", tags=["C-UAS"], dependencies=[Depends(_verify_api_auth)])
def post_cuas_stl_vulnerability(req: CuasStlVulnerabilityRequest) -> dict[str, Any]:
    """Parse 3D STL CAD mesh and compute aspect-projected presented area & oblique vulnerability."""
    import base64
    from ammo_mc.small_arms import (
        generate_sample_drone_stl_bytes,
        parse_stl_mesh,
        project_stl_mesh_vulnerability,
    )

    stl_bytes = base64.b64decode(req.stl_base64) if req.stl_base64 else generate_sample_drone_stl_bytes(req.drone_type)
    mesh = parse_stl_mesh(stl_bytes)
    proj = project_stl_mesh_vulnerability(
        mesh,
        aspect_mode=req.aspect_mode,
        drone_pitch_deg=req.drone_pitch_deg,
        drone_yaw_deg=req.drone_yaw_deg,
        drone_roll_deg=req.drone_roll_deg,
        grid_res=req.grid_res,
    )
    return _to_json_safe(
        {
            "n_triangles": mesh["n_triangles"],
            "format": mesh["format"],
            "aspect_mode": req.aspect_mode,
            "presented_area_cm2": proj["presented_area_cm2"],
            "span_xyz_m": mesh["span_xyz_m"],
            "grid_res": proj["grid_res"],
        }
    )


@app.post("/export/calibration-certificate", tags=["Calibration", "Export"], dependencies=[Depends(_verify_api_auth)])
def post_export_calibration_certificate(req: CalibrateDesignDeltaRequest) -> Response:
    """Render and download a landscape PDF Empirical Calibration Certificate."""
    from ammo_mc.briefing_export import generate_calibration_certificate_pdf
    from ammo_mc.cuas_calibration_twin import (
        analyze_calibration_design_delta,
        merge_twin_updates,
        recommend_next_range_tests,
    )

    twin = merge_twin_updates(None, req.calibration_twin or {})
    drift = analyze_calibration_design_delta(
        req.turret_cfg, twin, drone_model=req.drone_model, required_range_m=req.required_range_m, mount_class=req.mount_class
    )
    plan = recommend_next_range_tests(req.turret_cfg, twin, drone_model=req.drone_model, target_range_m=req.required_range_m)
    pdf_bytes = generate_calibration_certificate_pdf(twin=twin, drift_res=drift, test_plan=plan)
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": "attachment; filename=cuas_calibration_certificate.pdf"},
    )


class CalibratePatternRequest(BaseModel):
    csv_text: str
    range_m: float = 36.58
    nominal_choke: str = "Modified"
    ammunition_preset: str = "12G_NO4_BUCK_C_UAS"


class CalibrateChronographRequest(BaseModel):
    csv_text: str
    nominal_mv_mps: Optional[float] = None
    std_temp_c: float = 21.1


class CalibrateDragRequest(BaseModel):
    csv_text: str
    preset_id: str = "NOTIONAL-SA-01"
    fit_mv: bool = False


@app.post("/calibrate/pattern", tags=["Calibration"], dependencies=[Depends(_verify_api_auth)])
def post_calibrate_pattern(req: CalibratePatternRequest) -> dict[str, Any]:
    """Fit Rayleigh choke dispersion & POI bias from range patterning-board CSV."""
    try:
        return _to_json_safe(calibrate_shotgun_pattern_from_csv(**req.model_dump()))
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@app.post("/calibrate/chronograph", tags=["Calibration"], dependencies=[Depends(_verify_api_auth)])
def post_calibrate_chronograph(req: CalibrateChronographRequest) -> dict[str, Any]:
    """Fit chronograph MV mean, lot SD, and optional FM 6-40 dMV/dT temperature sensitivity."""
    try:
        return _to_json_safe(calibrate_chronograph_from_csv(**req.model_dump()))
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@app.post("/calibrate/drag", tags=["Calibration"], dependencies=[Depends(_verify_api_auth)])
def post_calibrate_drag(req: CalibrateDragRequest) -> dict[str, Any]:
    """Fit exterior ballistic drag form factor (i) against range drop/velocity CSV."""
    try:
        return _to_json_safe(calibrate_drag_form_factor_from_csv(**req.model_dump()))
    except (ValueError, KeyError) as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@app.post("/cuas/report", tags=["C-UAS"], dependencies=[Depends(_verify_api_auth)])
def post_cuas_report(req: CuasReportRequest) -> Any:
    """Generate standalone HTML C-UAS Trade-Study Report (or JSON envelope)."""
    html_doc = generate_cuas_trade_study_html(
        scenario_name=req.scenario_name,
        config=req.config,
        array_summary=req.array_summary,
        aspect_table=req.aspect_table,
        kill_chain_summary=req.kill_chain_summary,
        logistics_summary=req.logistics_summary,
        economics_table=req.economics_table,
        sdz_summary=req.sdz_summary,
    )
    if req.format.lower() == "json":
        return {"scenario_name": req.scenario_name, "html": html_doc}
    return HTMLResponse(content=html_doc)


class BriefingExportRequest(BaseModel):
    title: str = "C-UAS & Ballistics Executive Briefing"
    subtitle: str = "Monte Carlo Engineering Trade Study"
    ab_result: Optional[dict[str, Any]] = None
    site_result: Optional[dict[str, Any]] = None
    tornado_result: Optional[dict[str, Any]] = None
    logistics_result: Optional[dict[str, Any]] = None
    raid_result: Optional[dict[str, Any]] = None
    simulator_summary: Optional[dict[str, Any]] = None
    source_ids: Optional[list[str]] = None
    adversarial_result: Optional[dict[str, Any]] = None
    calibration_result: Optional[dict[str, Any]] = None
    vv_result: Optional[dict[str, Any]] = None
    scenario_manifest: Optional[dict[str, Any]] = None


@app.post("/cuas/briefing/pdf", tags=["C-UAS", "Export"], dependencies=[Depends(_verify_api_auth)])
def post_cuas_briefing_pdf(req: BriefingExportRequest) -> Response:
    """Export multi-page landscape Executive Briefing PDF."""
    pdf_bytes = generate_executive_briefing_pdf(**req.model_dump())
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": "attachment; filename=cuas_executive_briefing.pdf"},
    )


@app.post("/cuas/briefing/pptx", tags=["C-UAS", "Export"], dependencies=[Depends(_verify_api_auth)])
def post_cuas_briefing_pptx(req: BriefingExportRequest) -> Response:
    """Export native 16:9 widescreen PowerPoint (.pptx) Executive Briefing deck."""
    pptx_bytes = generate_executive_briefing_pptx(**req.model_dump())
    return Response(
        content=pptx_bytes,
        media_type="application/vnd.openxmlformats-officedocument.presentationml.presentation",
        headers={"Content-Disposition": "attachment; filename=cuas_executive_briefing.pptx"},
    )


class SalvoBracketsRequest(BaseModel):
    lambda0: float = 1.529181
    sigma_m: float = 0.3078
    sigma_a_m: float = 0.2087
    n_shots: int = 4


class EngagementWindowRequest(BaseModel):
    drone_speed_mps: float = 25.0
    drone_altitude_m: float = 15.0
    warhead_blast_radius_m: float = 8.0
    n_barrels: int = 4
    salvo_interval_s: float = 0.65
    ammo_preset: str = "12G_NO4_BUCK_C_UAS"
    choke: str = "Modified"
    drone_class: str = "fpv_cfrp"
    aim_error_mrad: float = 2.0
    drag_law: str = "walsh_1976"
    k_d: float = 1.0
    dead_time_s: float = 0.141
    t_react_s: float = 0.0


class PelletConsistencyRequest(BaseModel):
    payload_mass_g: float = 35.4
    diam_mm: float = 3.30
    density_kg_m3: float = 11200.0
    claimed_pellets: int = 168
    tol_pct: float = 12.0


@app.post("/cuas/rigor/salvo-brackets", tags=["C-UAS", "Validation"], dependencies=[Depends(_verify_api_auth)])
def post_cuas_salvo_brackets(req: SalvoBracketsRequest) -> dict[str, Any]:
    """Compute exact WB-F01 / WB-F02 shared-error lower vs independent-error upper salvo brackets."""
    from ammo_mc.cuas_rigor import pk_salvo_brackets

    return _to_json_safe(pk_salvo_brackets(**req.model_dump()))


@app.post("/cuas/rigor/engagement-window", tags=["C-UAS", "Validation"], dependencies=[Depends(_verify_api_auth)])
def post_cuas_engagement_window(req: EngagementWindowRequest) -> dict[str, Any]:
    """Evaluate closing-target Usable Engagement Window [R_min_safe, R_max] with wreck carry-on inertia."""
    from ammo_mc.cuas_rigor import evaluate_closing_engagement_window

    return _to_json_safe(evaluate_closing_engagement_window(**req.model_dump()))


@app.post("/cuas/rigor/pellet-consistency", tags=["C-UAS", "Validation"], dependencies=[Depends(_verify_api_auth)])
def post_cuas_pellet_consistency(req: PelletConsistencyRequest) -> dict[str, Any]:
    """Check physical mass-count consistency between claimed pellet count, diameter, density, and load mass."""
    from ammo_mc.cuas_rigor import check_pellet_count_consistency

    return _to_json_safe(check_pellet_count_consistency(**req.model_dump()))


@app.get("/cuas/vv/workbook-cases", tags=["Validation"], dependencies=[Depends(_verify_api_auth)])
def get_cuas_workbook_cases(
    tier: str = Query("fast", description="Validation tier: fast or full."),
) -> dict[str, Any]:
    """Run deterministic C-UAS workbook Validation_Cases & Calc_Checks regression oracles."""
    from ammo_mc.cuas_rigor import run_workbook_validation_cases

    return _to_json_safe(run_workbook_validation_cases(tier=tier))


@app.get("/cuas/empirical-anchors", tags=["Validation"], dependencies=[Depends(_verify_api_auth)])
def get_cuas_empirical_anchors() -> dict[str, Any]:
    """Return Grade B/C/D empirical calibration anchors (VC-111..VC-122)."""
    from ammo_mc.cuas_rigor import get_empirical_calibration_anchors

    anchors = get_empirical_calibration_anchors()
    return _to_json_safe({"total": len(anchors), "anchors": anchors})


@app.get("/cuas/curated-priors", tags=["Validation", "Literature"], dependencies=[Depends(_verify_api_auth)])
def get_cuas_curated_priors(
    domain: Optional[str] = Query(None, description="Optional domain filter: uas_rcs_sensor, sphere_drag, v50_cfrp, cuas_ballistics_dispersion."),
) -> dict[str, Any]:
    """Return deterministically verified, paper-grounded empirical priors across 4 C-UAS domains."""
    from ammo_mc.cuas_rigor import get_curated_empirical_priors

    records = get_curated_empirical_priors(domain=domain)
    return _to_json_safe({"total": len(records), "domain": domain or "all", "records": records})


@app.get("/literature/citation-audit", tags=["Literature", "Validation"], dependencies=[Depends(_verify_api_auth)])
def get_api_literature_citation_audit() -> dict[str, Any]:
    """Return CrossRef/OpenAlex 101-source citation & full-text claim verification audit summary."""
    from ammo_mc.literature import get_citation_audit_summary

    return _to_json_safe(get_citation_audit_summary())


@app.get("/literature/flagged-resolutions", tags=["Literature", "Validation"], dependencies=[Depends(_verify_api_auth)])
def get_api_literature_flagged_resolutions() -> dict[str, Any]:
    """Return primary-source equation/unit resolutions for flagged formulas TB-12, TF-12, TP-01."""
    from ammo_mc.literature import get_flagged_formula_resolutions

    return _to_json_safe(get_flagged_formula_resolutions())


class EpistemicSensitivityRequest(BaseModel):
    ammo_preset: str = Field(default="12G_TSS_NO2_C_UAS")
    choke: str = Field(default="Modified")
    drone_class: str = Field(default="fpv_cfrp")
    n_barrels: int = Field(default=6, ge=1, le=24)
    drone_speed_mps: float = Field(default=15.0, ge=0.0, le=100.0)
    site_altitude_m: float = Field(default=0.0, ge=0.0, le=5000.0)
    n_outer: int = Field(default=16, ge=4, le=128)
    seed: int = Field(default=2100)
    include_sensitivity: bool = Field(default=True)


@app.post("/cuas/epistemic-sensitivity", tags=["C-UAS Analytics"], dependencies=[Depends(_verify_api_auth)])
def post_cuas_epistemic_sensitivity(req: EpistemicSensitivityRequest) -> dict[str, Any]:
    """Compute nested L0/L1 epistemic envelope plus Morris and Sobol global sensitivity."""
    from ammo_mc.cuas_v21_science import (
        run_cuas_l0_epistemic_envelope,
        run_cuas_morris_screening,
        run_cuas_sobol_sensitivity,
    )

    ep = run_cuas_l0_epistemic_envelope(
        ammo_preset=req.ammo_preset,
        choke=req.choke,
        drone_class=req.drone_class,
        n_barrels=req.n_barrels,
        drone_speed_mps=req.drone_speed_mps,
        site_altitude_m=req.site_altitude_m,
        n_outer=req.n_outer,
        seed=req.seed,
    )
    out: dict[str, Any] = {"epistemic": ep}
    if req.include_sensitivity:
        out["morris"] = run_cuas_morris_screening(
            ammo_preset=req.ammo_preset,
            choke=req.choke,
            drone_class=req.drone_class,
            n_barrels=req.n_barrels,
            drone_speed_mps=req.drone_speed_mps,
            site_altitude_m=req.site_altitude_m,
            seed=req.seed,
        )
        out["sobol"] = run_cuas_sobol_sensitivity(
            ammo_preset=req.ammo_preset,
            choke=req.choke,
            drone_class=req.drone_class,
            n_barrels=req.n_barrels,
            drone_speed_mps=req.drone_speed_mps,
            site_altitude_m=req.site_altitude_m,
            seed=req.seed,
        )
    return _to_json_safe(out)


class DoctrineCompareRequest(BaseModel):
    ammo_preset: str = Field(default="12G_TSS_NO2_C_UAS")
    choke: str = Field(default="Modified")
    drone_class: str = Field(default="fpv_cfrp")
    n_barrels: int = Field(default=4, ge=1, le=24)
    magazine_shells: int = Field(default=12, ge=2, le=64)
    r_start_m: float = Field(default=55.0, ge=15.0, le=200.0)
    drone_speed_mps: float = Field(default=20.0, ge=1.0, le=80.0)
    n_trials: int = Field(default=300, ge=25, le=2000)
    seed: int = Field(default=2101)


@app.post("/cuas/doctrine-compare", tags=["C-UAS Analytics"], dependencies=[Depends(_verify_api_auth)])
def post_cuas_doctrine_compare(req: DoctrineCompareRequest) -> dict[str, Any]:
    """Compare Simultaneous Salvo, Ripple Salvo, Wilkening SLS, and Shoot-Adjust-Shoot doctrines."""
    from ammo_mc.cuas_v21_science import compare_cuas_engagement_doctrines

    res = compare_cuas_engagement_doctrines(
        ammo_preset=req.ammo_preset,
        choke=req.choke,
        drone_class=req.drone_class,
        n_barrels=req.n_barrels,
        magazine_shells=req.magazine_shells,
        r_start_m=req.r_start_m,
        drone_speed_mps=req.drone_speed_mps,
        n_trials=req.n_trials,
        seed=req.seed,
    )
    return _to_json_safe(res)


class SurrogateParetoRequest(BaseModel):
    drone_class: str = Field(default="fpv_cfrp")
    drone_speed_mps: float = Field(default=20.0, ge=1.0, le=80.0)
    recoil_limit_kn: float = Field(default=22.0, ge=5.0, le=60.0)
    n_doe: int = Field(default=28, ge=10, le=120)
    n_candidates: int = Field(default=180, ge=30, le=2000)
    seed: int = Field(default=2102)


@app.post("/cuas/surrogate-pareto", tags=["C-UAS Analytics"], dependencies=[Depends(_verify_api_auth)])
def post_cuas_surrogate_pareto(req: SurrogateParetoRequest) -> dict[str, Any]:
    """Fit Matern-5/2 GP surrogate and compute multi-objective Pareto-optimal C-UAS designs."""
    from ammo_mc.cuas_v21_science import run_cuas_surrogate_pareto_study

    res = run_cuas_surrogate_pareto_study(
        drone_class=req.drone_class,
        drone_speed_mps=req.drone_speed_mps,
        recoil_limit_kn=req.recoil_limit_kn,
        n_doe=req.n_doe,
        n_candidates=req.n_candidates,
        seed=req.seed,
    )
    return _to_json_safe(res)


class ScenarioManifestBuildRequest(BaseModel):
    scenario_name: str = Field(default="C-UAS Scenario")
    ammo_preset: str = Field(default="12G_TSS_NO2_C_UAS")
    drone_class: str = Field(default="fpv_cfrp")
    n_barrels: int = Field(default=4, ge=1, le=24)
    drone_speed_mps: float = Field(default=20.0, ge=0.0, le=100.0)
    site_altitude_m: float = Field(default=0.0, ge=0.0, le=5000.0)
    seed: int = Field(default=2100)
    calibrated: bool = Field(default=False)
    fmt: str = Field(default="json")


@app.post("/cuas/manifest/build", tags=["Validation"], dependencies=[Depends(_verify_api_auth)])
def post_cuas_manifest_build(req: ScenarioManifestBuildRequest) -> dict[str, Any]:
    """Build a SHA-256 stamped reproducible Pydantic C-UAS scenario & provenance manifest."""
    from ammo_mc.cuas_v21_science import (
        build_cuas_scenario_manifest,
        serialize_manifest_json,
        serialize_manifest_yaml,
    )

    manifest = build_cuas_scenario_manifest(
        scenario_name=req.scenario_name,
        seed=req.seed,
        site_altitude_m=req.site_altitude_m,
        array_config={"ammo_preset": req.ammo_preset, "n_barrels": req.n_barrels},
        target_config={"drone_class": req.drone_class, "drone_speed_mps": req.drone_speed_mps},
        calibrated=req.calibrated,
    )
    return _to_json_safe(
        {
            "manifest": manifest,
            "yaml": serialize_manifest_yaml(manifest) if req.fmt.lower() == "yaml" else None,
            "json": serialize_manifest_json(manifest),
        }
    )


class ScenarioManifestValidateRequest(BaseModel):
    payload: str = Field(..., min_length=2)


@app.post("/cuas/manifest/validate", tags=["Validation"], dependencies=[Depends(_verify_api_auth)])
def post_cuas_manifest_validate(req: ScenarioManifestValidateRequest) -> dict[str, Any]:
    """Parse and verify a JSON/YAML C-UAS scenario manifest and its SHA-256 checksum."""
    from ammo_mc.cuas_v21_science import load_cuas_scenario_manifest

    ok, manifest, msg = load_cuas_scenario_manifest(req.payload)
    return _to_json_safe({"valid": bool(ok), "message": msg, "manifest": manifest})


@app.get("/physics/explainer/{mode}", tags=["Physics & Explainers"], dependencies=[Depends(_verify_api_auth)])
def get_physics_explainer(
    mode: str,
    format: str = Query("json", description="Response format: json, html, or gif."),
    aspect: str = Query("16:9", description="Storyboard aspect ratio: 16:9 or 9:16."),
    latitude_deg: float = Query(45.0, ge=-85.0, le=85.0),
    visual_exaggeration: float = Query(12.0, ge=1.0, le=30.0),
) -> Any:
    """Run solver-backed Monochrome+Crimson visual physics explainer (json, offline html5, or animated gif)."""
    from ammo_mc.physics_explainer import (
        EXPLAINER_MODES,
        export_explainer_gif,
        export_explainer_html,
        run_physics_explainer,
    )

    m_key = str(mode).strip().lower()
    if m_key not in EXPLAINER_MODES:
        raise HTTPException(status_code=400, detail=f"Invalid explainer mode '{mode}'. Valid: {EXPLAINER_MODES}")

    kwargs: dict[str, Any] = {}
    if m_key in ("eotvos", "coriolis", "magnus"):
        kwargs = {"latitude_deg": latitude_deg, "visual_exaggeration": visual_exaggeration}
    res = run_physics_explainer(m_key, **kwargs)
    fmt = str(format).strip().lower()
    if fmt == "json":
        return _to_json_safe(res)
    if fmt == "html":
        return HTMLResponse(content=export_explainer_html(res, aspect=aspect))
    if fmt == "gif":
        return Response(content=export_explainer_gif(res, aspect=aspect, n_frames=16, fps=10), media_type="image/gif")
    raise HTTPException(status_code=400, detail=f"Invalid explainer format '{format}'. Use json, html, or gif.")


@app.get("/aero/sphere-drag-compare", tags=["Aerodynamics"], dependencies=[Depends(_verify_api_auth)])
def get_sphere_drag_compare(
    re: float = Query(10_000.0, ge=1.0, le=5_000_000.0, description="Reynolds number for sphere Cd(M) comparison."),
) -> dict[str, Any]:
    """Compare Singh 2020 (arXiv:2012.04813), Loth 2008, Walsh 1976, and Morrison sphere drag models."""
    from ammo_mc.aero_sphere import compare_sphere_drag_models

    return _to_json_safe(compare_sphere_drag_models(re=re))


@app.get("/cuas/paper-presets", tags=["C-UAS", "Literature"], dependencies=[Depends(_verify_api_auth)])
def get_cuas_paper_presets() -> dict[str, Any]:
    """Return literature-grounded C-UAS sensor/RCS presets and Bayesian twin prior initializers."""
    from ammo_mc.cuas_calibration_twin import get_literature_twin_prior_presets
    from ammo_mc.cuas_mission import get_paper_grounded_sensor_presets

    return _to_json_safe({
        "sensor_presets": get_paper_grounded_sensor_presets(),
        "twin_prior_presets": get_literature_twin_prior_presets(),
    })


@app.get("/cuas/micro-doppler", tags=["C-UAS", "Radar"], dependencies=[Depends(_verify_api_auth)])
def get_cuas_micro_doppler(
    n_blades: int = Query(3, ge=1, le=8),
    rotor_radius_m: float = Query(0.12, ge=0.02, le=1.5),
    rpm: float = Query(12000.0, ge=0.0, le=50000.0),
    radar_freq_ghz: float = Query(15.0, ge=0.3, le=100.0),
    aspect_deg: float = Query(0.0, ge=0.0, le=90.0),
    n_rotors: int = Query(4, ge=1, le=12),
) -> dict[str, Any]:
    """Compute UAV rotor blade-pass micro-Doppler bandwidth and coherent radar range multiplier."""
    from ammo_mc.small_arms import compute_rotor_micro_doppler_signature

    return _to_json_safe(
        compute_rotor_micro_doppler_signature(
            n_blades=n_blades,
            rotor_radius_m=rotor_radius_m,
            rpm=rpm,
            radar_freq_ghz=radar_freq_ghz,
            aspect_deg=aspect_deg,
            n_rotors=n_rotors,
        )
    )


class UrbanCanyonRequest(BaseModel):
    n_barrels: int = Field(default=6, ge=1, le=24)
    barrels_per_burst: int = Field(default=2, ge=1, le=24)
    ammunition_preset: str = Field(default="12G_NO4_BUCK_C_UAS")
    firing_elevation_deg: float = Field(default=35.0, ge=0.0, le=85.0)
    corridor_width_m: float = Field(default=18.0, ge=4.0, le=120.0)
    seed: int = Field(default=42)


@app.post("/cuas/urban-canyon", tags=["C-UAS", "Safety"], dependencies=[Depends(_verify_api_auth)])
def post_cuas_urban_canyon(req: UrbanCanyonRequest) -> dict[str, Any]:
    """Evaluate C-UAS acoustic facade reflection gain (+3..6 dB) and building backstop pellet arrest."""
    from ammo_mc.cuas_safety_envelope import evaluate_cuas_collateral_safety_envelope

    return _to_json_safe(
        evaluate_cuas_collateral_safety_envelope(
            n_barrels=req.n_barrels,
            barrels_per_burst=req.barrels_per_burst,
            ammunition_preset=req.ammunition_preset,
            firing_elevation_deg=req.firing_elevation_deg,
            environment_type="urban_canyon",
            corridor_width_m=req.corridor_width_m,
            n_sample_pellets=120,
            seed=req.seed,
        )
    )


@app.get("/cuas/acoustic-refraction", tags=["C-UAS", "Safety"], dependencies=[Depends(_verify_api_auth)])
def get_cuas_acoustic_refraction(
    range_m: float = Query(250.0, ge=1.0, le=5000.0),
    source_height_m: float = Query(2.0, ge=0.2, le=100.0),
    temp_grad_c_per_100m: float = Query(-0.65, ge=-5.0, le=5.0),
    wind_grad_mps_per_100m: float = Query(0.0, ge=-10.0, le=10.0),
    temp_c: float = Query(15.0, ge=-40.0, le=55.0),
) -> dict[str, Any]:
    """Compute atmospheric thermal/wind-shear acoustic ray refraction, shadow onset, and SPL delta."""
    from ammo_mc.cuas_safety_envelope import evaluate_acoustic_ray_refraction

    return _to_json_safe(
        evaluate_acoustic_ray_refraction(
            range_m=range_m,
            source_height_m=source_height_m,
            temp_grad_c_per_100m=temp_grad_c_per_100m,
            wind_grad_mps_per_100m=wind_grad_mps_per_100m,
            temp_c=temp_c,
        )
    )


class CuasDeadDroneCarryRequest(BaseModel):
    intercept_range_m: float = Field(default=30.0, ge=1.0, le=500.0)
    intercept_altitude_m: float = Field(default=18.0, ge=1.0, le=300.0)
    approach_speed_mps: float = Field(default=32.0, ge=0.0, le=120.0)
    dive_angle_deg: float = Field(default=20.0, ge=0.0, le=85.0)
    drone_model: str = Field(default="fpv_7in_18cm_pg7m")
    asset_radius_m: float = Field(default=5.0, ge=0.5, le=50.0)


@app.post("/cuas/dead-drone-carry", tags=["C-UAS", "Safety"], dependencies=[Depends(_verify_api_auth)])
def post_cuas_dead_drone_carry(req: CuasDeadDroneCarryRequest) -> dict[str, Any]:
    """Compute post-kill dead-drone ballistic carry, blast stand-off, and R_min,safe."""
    from ammo_mc.cuas_drone_ops import evaluate_dead_drone_carry

    return _to_json_safe(
        evaluate_dead_drone_carry(
            intercept_range_m=req.intercept_range_m,
            intercept_altitude_m=req.intercept_altitude_m,
            approach_speed_mps=req.approach_speed_mps,
            dive_angle_deg=req.dive_angle_deg,
            drone_model=req.drone_model,
            asset_radius_m=req.asset_radius_m,
        )
    )


class CuasEffectorCompareRequest(BaseModel):
    drone_model: str = Field(default="fpv_7in_18cm_pg7m")
    guidance_mode: Optional[str] = None
    weather: str = Field(default="clear_day")
    drone_speed_mps: Optional[float] = Field(default=None, ge=1.0, le=100.0)
    dive_angle_deg: float = Field(default=20.0, ge=0.0, le=80.0)


@app.post("/cuas/effectors/compare", tags=["C-UAS"], dependencies=[Depends(_verify_api_auth)])
def post_cuas_effectors_compare(req: CuasEffectorCompareRequest) -> dict[str, Any]:
    """Compare all 6 physics-backed C-UAS effectors across slant range & safe intercept corridor."""
    from ammo_mc.cuas_drone_ops import compare_cuas_effector_suite

    return _to_json_safe(
        compare_cuas_effector_suite(
            drone_model=req.drone_model,
            guidance_mode=req.guidance_mode,
            weather=req.weather,
            drone_speed_mps=req.drone_speed_mps,
            dive_angle_deg=req.dive_angle_deg,
        )
    )


class CuasConvoyOtmRequest(BaseModel):
    vehicle_speed_mps: float = Field(default=15.0, ge=0.0, le=40.0)
    road_surface: str = Field(default="gravel")
    attack_geometry: str = Field(default="head_on")
    drone_model: str = Field(default="fpv_7in_18cm_pg7m")
    drone_speed_mps: float = Field(default=30.0, ge=5.0, le=90.0)
    engagement_range_m: float = Field(default=45.0, ge=10.0, le=150.0)
    turret_max_elev_deg: float = Field(default=78.0, ge=45.0, le=90.0)
    stabilized_gimbal: bool = Field(default=True)
    n_trials: int = Field(default=40, ge=10, le=500)


@app.post("/cuas/convoy-otm", tags=["C-UAS"], dependencies=[Depends(_verify_api_auth)])
def post_cuas_convoy_otm(req: CuasConvoyOtmRequest) -> dict[str, Any]:
    """Simulate moving-convoy / vehicle-mounted C-UAS engagement including zenith blind cone."""
    from ammo_mc.cuas_drone_ops import simulate_convoy_otm_engagement_mc

    return _to_json_safe(
        simulate_convoy_otm_engagement_mc(
            vehicle_speed_mps=req.vehicle_speed_mps,
            road_surface=req.road_surface,
            attack_geometry=req.attack_geometry,
            drone_model=req.drone_model,
            drone_speed_mps=req.drone_speed_mps,
            engagement_range_m=req.engagement_range_m,
            turret_max_elev_deg=req.turret_max_elev_deg,
            stabilized_gimbal=req.stabilized_gimbal,
            n_trials=req.n_trials,
        )
    )


class CuasMissionCardRequest(BaseModel):
    asset_type: str = Field(default="fixed_site")
    drone_model: str = Field(default="fpv_7in_18cm_pg7m")
    guidance_mode: Optional[str] = None
    attack_profile: str = Field(default="head_on_fast")
    weather: str = Field(default="clear_day")
    urban_collateral_limit: str = Field(default="suburban")
    vehicle_speed_mps: float = Field(default=0.0, ge=0.0, le=40.0)
    threat_altitude_m: float = Field(default=30.0, ge=5.0, le=200.0)
    turret_max_elev_deg: float = Field(default=78.0, ge=45.0, le=90.0)
    origin_lat: float = Field(default=32.9000, ge=-90.0, le=90.0)
    origin_lon: float = Field(default=-106.4000, ge=-180.0, le=180.0)


@app.post("/cuas/mission-card", tags=["C-UAS", "Planning"], dependencies=[Depends(_verify_api_auth)])
def post_cuas_mission_card(req: CuasMissionCardRequest) -> dict[str, Any]:
    """Generate a unified 1-Screen Drone Defense Mission Card with ATAK/WinTAK CoT XML."""
    from ammo_mc.cuas_drone_ops import build_drone_defense_mission_card

    return _to_json_safe(
        build_drone_defense_mission_card(
            asset_type=req.asset_type,
            drone_model=req.drone_model,
            guidance_mode=req.guidance_mode,
            attack_profile=req.attack_profile,
            weather=req.weather,
            urban_collateral_limit=req.urban_collateral_limit,
            vehicle_speed_mps=req.vehicle_speed_mps,
            threat_altitude_m=req.threat_altitude_m,
            turret_max_elev_deg=req.turret_max_elev_deg,
            origin_lat=req.origin_lat,
            origin_lon=req.origin_lon,
        )
    )


class ScientificReportRequest(BaseModel):
    title: str = Field(default="Counter-UAS Kinetic Defense Engineering Trade Study")
    author: str = Field(default="Ballistics Engineering Team")
    reviewer: str = Field(default="Principal Systems Engineer")
    organization: str = Field(default="ammo-mc Research Lab")
    document_id: str = Field(default="DOC-AMMO-2026-001")
    project_id: str = Field(default="PRJ-DEF-2026-01")
    work_package: str = Field(default="WP-3.2 Systems Engineering & Lethality")
    classification: str = Field(default="UNCLASSIFIED // RESEARCH & ENGINEERING")
    page_size: str = Field(default="A4")
    revision: str = Field(default="Rev A")
    template: str = Field(default="engineering_pdr_cdr")
    domain: str = Field(default="cuas_mission")
    drone_model: str = Field(default="fpv_7in_18cm_pg7m")
    attack_profile: str = Field(default="head_on_fast")
    weather: str = Field(default="clear_day")
    guidance_mode: Optional[str] = None
    n_barrels: int = Field(default=6, ge=2, le=12)
    ammunition_preset: str = Field(default="12G_NO4_BUCK_C_UAS")
    preset_id: str = Field(default="NOTIONAL-AR-01")
    weight_profile: str = Field(default="balanced")
    conclusions: str = Field(default="")
    latex_style: str = Field(default="article")
    n_mc_samples: int = Field(default=120, ge=20, le=500)
    seed: int = Field(default=42)
    requirement_overrides: Optional[dict[str, float]] = None
    input_uncertainties: Optional[dict[str, float]] = None
    urban_collateral_limit: str = Field(default="suburban")


class TopsisTradeoffRequest(BaseModel):
    drone_model: str = Field(default="fpv_7in_18cm_pg7m")
    attack_profile: str = Field(default="head_on_fast")
    weather: str = Field(default="clear_day")
    guidance_mode: Optional[str] = None
    asset_type: str = Field(default="fixed_site")
    vehicle_speed_mps: float = Field(default=0.0, ge=0.0, le=40.0)
    weight_profile: str = Field(default="balanced")
    seed: int = Field(default=42)


def _build_dossier_from_req(req: ScientificReportRequest) -> dict[str, Any]:
    from ammo_mc.scientific_reporting import build_scientific_engineering_dossier

    return build_scientific_engineering_dossier(
        title=req.title,
        author=req.author,
        reviewer=req.reviewer,
        organization=req.organization,
        document_id=req.document_id,
        project_id=req.project_id,
        work_package=req.work_package,
        classification=req.classification,
        page_size=req.page_size,
        revision=req.revision,
        template=req.template,
        domain=req.domain,
        drone_model=req.drone_model,
        attack_profile=req.attack_profile,
        weather=req.weather,
        guidance_mode=req.guidance_mode,
        n_barrels=req.n_barrels,
        ammunition_preset=req.ammunition_preset,
        preset_id=req.preset_id,
        weight_profile=req.weight_profile,
        conclusions=req.conclusions,
        n_mc_samples=req.n_mc_samples,
        seed=req.seed,
        requirement_overrides=req.requirement_overrides,
        input_uncertainties=req.input_uncertainties,
        urban_collateral_limit=req.urban_collateral_limit,
    )


@app.post("/systems/topsis", tags=["Systems Engineering"], dependencies=[Depends(_verify_api_auth)])
def post_systems_topsis(req: TopsisTradeoffRequest) -> dict[str, Any]:
    """Evaluate 6 C-UAS system architectures via live physics & TOPSIS MCDA."""
    from ammo_mc.systems_engineering import evaluate_topsis_architecture_tradeoff

    return _to_json_safe(
        evaluate_topsis_architecture_tradeoff(
            drone_model=req.drone_model,
            attack_profile=req.attack_profile,
            weather=req.weather,
            guidance_mode=req.guidance_mode,
            asset_type=req.asset_type,
            vehicle_speed_mps=req.vehicle_speed_mps,
            weight_profile=req.weight_profile,
            seed=req.seed,
        )
    )


@app.post("/systems/fmea", tags=["Systems Engineering"], dependencies=[Depends(_verify_api_auth)])
def post_systems_fmea(req: ScientificReportRequest) -> dict[str, Any]:
    """Return quantitative FMEA/ALARP safety case register & ASME V&V 20 credibility summary."""
    dossier = _build_dossier_from_req(req)
    return _to_json_safe(
        {
            "document_id": dossier["document_control"]["document_id"],
            "dossier_sha256": dossier["dossier_sha256"],
            "fmea_alarp": dossier["fmea_alarp"],
            "vv_credibility": dossier["vv_credibility"],
        }
    )


@app.post("/reports/dossier", tags=["Reporting"], dependencies=[Depends(_verify_api_auth)])
def post_reports_dossier(req: ScientificReportRequest) -> dict[str, Any]:
    """Generate a full auditable Scientific & Engineering Dossier JSON."""
    return _to_json_safe(_build_dossier_from_req(req))


@app.post("/reports/pdf", tags=["Reporting"], dependencies=[Depends(_verify_api_auth)])
def post_reports_pdf(req: ScientificReportRequest) -> Response:
    """Return print-ready 6-page ISO A4 or US Letter white-background technical PDF."""
    from ammo_mc.scientific_reporting import generate_scientific_report_pdf

    pdf_bytes = generate_scientific_report_pdf(_build_dossier_from_req(req), page_size=req.page_size)
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{req.document_id}.pdf"'},
    )


@app.post("/reports/xlsx", tags=["Reporting"], dependencies=[Depends(_verify_api_auth)])
def post_reports_xlsx(req: ScientificReportRequest) -> Response:
    """Return 9-sheet live-formula Engineering Excel Dossier (.xlsx)."""
    from ammo_mc.scientific_reporting import generate_engineering_excel_dossier

    xlsx_bytes = generate_engineering_excel_dossier(_build_dossier_from_req(req))
    return Response(
        content=xlsx_bytes,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition": f'attachment; filename="{req.document_id}_dossier.xlsx"'},
    )


@app.post("/reports/latex", tags=["Reporting"], dependencies=[Depends(_verify_api_auth)])
def post_reports_latex(req: ScientificReportRequest) -> dict[str, Any]:
    """Return compilable article/IEEEtran/nato_sto LaTeX manuscript and auto-scoped BibTeX."""
    from ammo_mc.scientific_reporting import generate_latex_manuscript_package

    return generate_latex_manuscript_package(_build_dossier_from_req(req), style=req.latex_style, page_size=req.page_size)


@app.post("/reports/bundle", tags=["Reporting"], dependencies=[Depends(_verify_api_auth)])
def post_reports_bundle(req: ScientificReportRequest) -> Response:
    """Return SHA-256 Reproducibility Bundle (.zip) with PDF, HTML, LaTeX, Excel, figures & CSVs."""
    from ammo_mc.scientific_reporting import build_reproducibility_bundle_zip

    zip_bytes = build_reproducibility_bundle_zip(_build_dossier_from_req(req), latex_style=req.latex_style, figure_dpi=180)
    return Response(
        content=zip_bytes,
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{req.document_id}_bundle.zip"'},
    )


class CuasHpmRequest(BaseModel):
    slant_range_m: float = Field(default=250.0, ge=10.0, le=5000.0)
    drone_model: str = Field(default="fpv_7in_18cm_pg7m")
    erp_gw: float = Field(default=25.0, ge=0.1, le=200.0)
    n_pulses: int = Field(default=20, ge=1, le=500)
    hardened_avionics: bool = Field(default=False)
    weather: str = Field(default="clear_day")


class SwarmAttritionRequest(BaseModel):
    n_attackers: int = Field(default=12, ge=1, le=200)
    defender_shots: int = Field(default=18, ge=0, le=500)
    pk_per_shot: float = Field(default=0.72, ge=0.0, le=1.0)
    drone_cost_usd: float = Field(default=650.0, ge=1.0)
    shot_cost_usd: float = Field(default=4.0, ge=0.0)


class CeramicArmorRequest(BaseModel):
    proj_mass_g: float = Field(default=9.5, ge=0.5, le=200.0)
    proj_diam_mm: float = Field(default=7.62, ge=2.0, le=40.0)
    penetrator_len_mm: float = Field(default=28.0, ge=4.0, le=200.0)
    ceramic_thk_mm: float = Field(default=8.0, ge=0.0, le=60.0)
    backing_thk_mm: float = Field(default=6.0, ge=1.0, le=50.0)
    rha_plate_mm: float = Field(default=20.0, ge=2.0, le=150.0)
    obliquity_deg: float = Field(default=0.0, ge=0.0, le=70.0)


@app.post("/cuas/hpm", tags=["C-UAS", "Effectors"], dependencies=[Depends(_verify_api_auth)])
def post_cuas_hpm(req: CuasHpmRequest) -> dict[str, Any]:
    """Evaluate High-Power Microwave (HPM) far-field E-field and multi-pulse upset Pk."""
    from ammo_mc.cuas_drone_ops import evaluate_hpm_effector_engagement

    return _to_json_safe(
        evaluate_hpm_effector_engagement(
            slant_range_m=req.slant_range_m,
            drone_model=req.drone_model,
            erp_gw=req.erp_gw,
            n_pulses=req.n_pulses,
            hardened_avionics=req.hardened_avionics,
            weather=req.weather,
        )
    )


@app.post("/systems/swarm-attrition", tags=["Systems Engineering"], dependencies=[Depends(_verify_api_auth)])
def post_systems_swarm_attrition(req: SwarmAttritionRequest) -> dict[str, Any]:
    """Evaluate Hughes-Armstrong stochastic salvo-attrition & saturation threshold (CU-16)."""
    from ammo_mc.systems_engineering import evaluate_swarm_salvo_attrition

    return _to_json_safe(
        evaluate_swarm_salvo_attrition(
            n_attackers=req.n_attackers,
            defender_shots=req.defender_shots,
            pk_per_shot=req.pk_per_shot,
            drone_cost_usd=req.drone_cost_usd,
            shot_cost_usd=req.shot_cost_usd,
        )
    )


@app.post("/armor/ceramic-v50", tags=["Terminal Effects"], dependencies=[Depends(_verify_api_auth)])
def post_armor_ceramic_v50(req: CeramicArmorRequest) -> dict[str, Any]:
    """Compare Zaera-Florence ceramic armor V50 (TP-08) against Rosenberg-Dekel RHA limit (TP-07)."""
    from ammo_mc.advanced_armor import evaluate_ceramic_composite_armor_v50

    return _to_json_safe(
        evaluate_ceramic_composite_armor_v50(
            proj_mass_g=req.proj_mass_g,
            proj_diam_mm=req.proj_diam_mm,
            penetrator_len_mm=req.penetrator_len_mm,
            ceramic_thk_mm=req.ceramic_thk_mm,
            backing_thk_mm=req.backing_thk_mm,
            rha_plate_mm=req.rha_plate_mm,
            obliquity_deg=req.obliquity_deg,
        )
    )


class CapabilityMatrixRequest(BaseModel):
    asset_type: str = Field(default="fixed_site")
    urban_collateral_limit: str = Field(default="suburban")
    vehicle_speed_mps: float = Field(default=0.0, ge=0.0, le=40.0)
    turret_max_elev_deg: float = Field(default=78.0, ge=45.0, le=90.0)


class CompareDossiersRequest(BaseModel):
    dossier_a: dict[str, Any]
    dossier_b: dict[str, Any]


class UrbanBlastShieldingRequest(BaseModel):
    charge_mass_tnt_kg: float = Field(default=10.0, ge=0.05, le=5000.0)
    charge_to_wall_m: float = Field(default=4.0, ge=0.5, le=100.0)
    wall_height_m: float = Field(default=3.5, ge=0.0, le=20.0)
    wall_to_target_m: float = Field(default=8.0, ge=0.5, le=200.0)
    target_height_m: float = Field(default=1.5, ge=0.0, le=20.0)
    chamber_volume_m3: float = Field(default=80.0, ge=1.0, le=10000.0)
    vent_area_m2: float = Field(default=0.0, ge=0.0, le=500.0)
    ground_shock_range_m: float = Field(default=15.0, ge=1.0, le=500.0)


class EoirRadarRequest(BaseModel):
    target_area_m2: float = Field(default=0.16, ge=0.01, le=20.0)
    range_m: float = Field(default=280.0, ge=10.0, le=5000.0)
    extinction_km_inv: float = Field(default=0.25, ge=0.01, le=10.0)
    snr_db: float = Field(default=15.0, ge=-5.0, le=40.0)
    p_fa: float = Field(default=1.0e-6, ge=1.0e-12, le=0.1)
    swerling_case: int = Field(default=1)
    n_pulses: int = Field(default=1, ge=1, le=64)
    radar_height_m: float = Field(default=4.0, ge=0.2, le=50.0)
    target_height_m: float = Field(default=8.0, ge=0.2, le=500.0)


@app.post("/systems/capability-matrix", tags=["Systems Engineering"], dependencies=[Depends(_verify_api_auth)])
def post_systems_capability_matrix(req: CapabilityMatrixRequest) -> dict[str, Any]:
    """Evaluate 13-drone x 4-weather x 3-attack capability gap matrix (156 cells)."""
    from ammo_mc.systems_engineering import evaluate_capability_gap_matrix

    return _to_json_safe(evaluate_capability_gap_matrix(**req.model_dump()))


@app.post("/systems/compare-dossiers", tags=["Systems Engineering"], dependencies=[Depends(_verify_api_auth)])
def post_systems_compare_dossiers(req: CompareDossiersRequest) -> dict[str, Any]:
    """Compare Rev A vs Rev B engineering dossiers for PDR-to-CDR delta closeout."""
    from ammo_mc.systems_engineering import compare_engineering_dossiers

    return _to_json_safe(compare_engineering_dossiers(req.dossier_a, req.dossier_b))


@app.post("/systems/mitigations", tags=["Systems Engineering"], dependencies=[Depends(_verify_api_auth)])
def post_systems_mitigations(req: ScientificReportRequest) -> dict[str, Any]:
    """Recommend ranked minimum-SWaP-C upgrades to close red cells in a dossier."""
    from ammo_mc.systems_engineering import recommend_system_mitigations

    return _to_json_safe(recommend_system_mitigations(_build_dossier_from_req(req)))


@app.post("/blast/urban-shielding", tags=["Terminal Effects"], dependencies=[Depends(_verify_api_auth)])
def post_blast_urban_shielding(req: UrbanBlastShieldingRequest) -> dict[str, Any]:
    """Evaluate blast-wall diffraction (TB-18), confined pressure (TB-19) & ground-shock PPV (TB-20)."""
    from ammo_mc.terminal_blast import (
        tb_18_blast_wall_diffraction,
        tb_19_confined_quasistatic_pressure,
        tb_20_ground_shock_ppv,
    )

    return _to_json_safe(
        {
            "blast_wall": tb_18_blast_wall_diffraction(
                req.charge_mass_tnt_kg, req.charge_to_wall_m, req.wall_height_m, req.wall_to_target_m, req.target_height_m
            ),
            "confined_quasistatic": tb_19_confined_quasistatic_pressure(
                req.charge_mass_tnt_kg, req.chamber_volume_m3, req.vent_area_m2
            ),
            "ground_shock": tb_20_ground_shock_ppv(req.charge_mass_tnt_kg, req.ground_shock_range_m),
        }
    )


@app.post("/sensors/eoir-radar", tags=["Sensors"], dependencies=[Depends(_verify_api_auth)])
def post_sensors_eoir_radar(req: EoirRadarRequest) -> dict[str, Any]:
    """Evaluate EO/IR TTP/SNR (SE-17/18), Marcum/Swerling radar Pd (SE-19/20) & multipath (SE-21)."""
    from ammo_mc.equations_library import (
        se_17_johnson_ttp_acquisition,
        se_18_eoir_thermal_snr_range,
        se_19_marcum_nonfluctuating_pd,
        se_20_swerling_fluctuating_pd,
        se_21_two_ray_multipath_factor,
    )

    return _to_json_safe(
        {
            "eoir_ttp": se_17_johnson_ttp_acquisition(target_area_m2=req.target_area_m2, range_m=req.range_m, extinction_km_inv=req.extinction_km_inv),
            "eoir_snr": se_18_eoir_thermal_snr_range(target_area_m2=req.target_area_m2, range_m=req.range_m, extinction_km_inv=req.extinction_km_inv),
            "marcum_case0": se_19_marcum_nonfluctuating_pd(snr_db=req.snr_db, p_fa=req.p_fa, n_pulses=req.n_pulses),
            "swerling": se_20_swerling_fluctuating_pd(snr_db=req.snr_db, p_fa=req.p_fa, swerling_case=req.swerling_case, n_pulses=req.n_pulses),
            "two_ray_multipath": se_21_two_ray_multipath_factor(radar_height_m=req.radar_height_m, target_height_m=req.target_height_m, range_m=req.range_m),
        }
    )
