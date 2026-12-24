"""Comprehensive regression tests for ammo-mc v3.1.0 Operational Drone Defense Pack & 3-Tier UI."""

from __future__ import annotations

import json
import math
from pathlib import Path
from xml.etree import ElementTree as ET

from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest
from typer.testing import CliRunner

import ammo_mc
from ammo_mc.api import app as fastapi_app
from ammo_mc.cli import app as cli_app
from ammo_mc.cuas_analytics import simulate_layered_cuas_defense_mc
from ammo_mc.cuas_defense import evaluate_evasive_drone_state
from ammo_mc.cuas_drone_ops import (
    build_drone_defense_mission_card,
    classify_drone_kill_outcome,
    compare_cuas_effector_suite,
    compute_coupled_drone_attitude,
    evaluate_dead_drone_carry,
    evaluate_ew_jammer_link_budget,
    evaluate_hel_dwell_engagement,
    evaluate_interceptor_drone_pn_engagement,
    evaluate_programmable_airburst_engagement,
    evaluate_smart_optic_rifle_engagement,
    export_cuas_mission_cot_xml,
    simulate_convoy_otm_engagement_mc,
)
from ammo_mc.cuas_track_replay import (
    generate_sample_dji_flight_csv,
    generate_sample_kml_track,
    parse_dji_or_kml_flight_track,
    simulate_recorded_track_engagement_mc,
)
from ammo_mc.equations_library import EQUATION_SANDBOX_SPECS, evaluate_sandbox_equation
from ammo_mc.physics_explainer import (
    EXPLAINER_MODES,
    build_explainer_plotly_figures,
    export_explainer_gif,
    export_explainer_html,
    run_physics_explainer,
)
from ammo_mc.small_arms import get_drone_target_specs

ROOT_APP = str(Path(__file__).resolve().parents[1] / "streamlit_app.py")


def test_v27_dead_drone_carry_kill_classes_and_coupled_attitude() -> None:
    """Verify dead-drone carry R_min,safe, kill-class differentiation, and coupled multirotor attitude."""
    assert ammo_mc.__version__ == "3.1.0"

    close_kill = evaluate_dead_drone_carry(
        intercept_range_m=12.0,
        intercept_altitude_m=8.0,
        approach_speed_mps=35.0,
        dive_angle_deg=25.0,
        drone_model="fpv_7in_18cm_pg7m",
    )
    assert close_kill["asset_survived"] is False
    assert close_kill["warhead_blast_safe_radius_m"] > 4.0
    assert close_kill["min_safe_intercept_range_m"] > 20.0

    far_kill = evaluate_dead_drone_carry(
        intercept_range_m=75.0,
        intercept_altitude_m=30.0,
        approach_speed_mps=35.0,
        dive_angle_deg=25.0,
        drone_model="fpv_7in_18cm_pg7m",
    )
    assert far_kill["asset_survived"] is True

    unarmed = evaluate_dead_drone_carry(
        intercept_range_m=30.0,
        intercept_altitude_m=15.0,
        approach_speed_mps=18.0,
        dive_angle_deg=15.0,
        drone_model="commercial_quad_medium",
    )
    assert unarmed["warhead_blast_safe_radius_m"] == 0.0

    specs = get_drone_target_specs()
    assert len(specs) == 13
    for key in (
        "fpv_fiber_optic_10in",
        "owa_delta_wing_shahed",
        "loitering_xwing_lancet",
        "cheap_foam_wing_molniya",
        "heavy_hexacopter_bomber",
    ):
        assert key in specs

    fpv = specs["fpv_7in_18cm_pg7m"]
    fpv_fo = specs["fpv_fiber_optic_10in"]
    hexa = specs["heavy_hexacopter_bomber"]

    k_inst_fo = classify_drone_kill_outcome(fpv_fo, rotor_kills=1)
    assert k_inst_fo["kill_class"] == "instant_k_kill" and k_inst_fo["effective_asset_stop"] is True

    k_inst_2 = classify_drone_kill_outcome(fpv, rotor_kills=2)
    assert k_inst_2["kill_class"] == "instant_k_kill" and k_inst_2["effective_asset_stop"] is True

    k_hex_surv = classify_drone_kill_outcome(hexa, rotor_kills=1)
    assert k_hex_surv["kill_class"] == "degraded_surviving" and k_hex_surv["effective_asset_stop"] is False

    k_bat_late = classify_drone_kill_outcome(fpv, battery_hits=1, battery_max_energy_j=14.0, time_to_asset_impact_s=0.8)
    assert k_bat_late["kill_class"] == "delayed_m_kill" and k_bat_late["effective_asset_stop"] is False

    k_bat_early = classify_drone_kill_outcome(fpv, battery_hits=1, battery_max_energy_j=14.0, time_to_asset_impact_s=8.0)
    assert k_bat_early["kill_class"] == "delayed_m_kill" and k_bat_early["effective_asset_stop"] is True

    assert classify_drone_kill_outcome(fpv, sensor_link_hits=1, guidance_mode="rf_piloted")["effective_asset_stop"] is True
    assert classify_drone_kill_outcome(fpv, sensor_link_hits=1, guidance_mode="fiber_optic")["effective_asset_stop"] is False
    assert classify_drone_kill_outcome(fpv, sensor_link_hits=1, guidance_mode="terminal_ai_optical")["effective_asset_stop"] is False

    att_slow = compute_coupled_drone_attitude(5.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    att_fast = compute_coupled_drone_attitude(30.0, 0.0, 0.0, 6.0, 8.0, 0.0)
    assert att_fast["pitch_deg"] < att_slow["pitch_deg"]
    assert abs(att_fast["roll_deg"]) > 5.0

    # New maneuver profiles
    s_top = evaluate_evasive_drone_state(-0.2, 40.0, 30.0, 0.0, maneuver_profile="steep_top_attack_dive")
    s_noe = evaluate_evasive_drone_state(-0.1, 40.0, 30.0, 0.0, maneuver_profile="noe_terrain_popup")
    assert math.isfinite(float(s_top["z"])) and math.isfinite(float(s_noe["z"]))


def test_v27_physics_effectors_layered_convoy_mission_card_and_cot() -> None:
    """Verify all 5 physics effectors, 6-effector suite, layered wiring, convoy OTM, Mission Card & CoT XML."""
    r_near = evaluate_smart_optic_rifle_engagement(60.0)
    r_far = evaluate_smart_optic_rifle_engagement(380.0)
    assert r_near["pk"] > r_far["pk"]

    abm_tight = evaluate_programmable_airburst_engagement(300.0, standoff_m=6.0, fuze_jitter_ms=0.25)
    abm_loose = evaluate_programmable_airburst_engagement(300.0, standoff_m=6.0, fuze_jitter_ms=7.0)
    assert abm_tight["pk"] > abm_loose["pk"]

    pn = evaluate_interceptor_drone_pn_engagement(300.0, target_speed_mps=25.0, interceptor_speed_mps=55.0)
    assert pn["pk"] > 0.7 and pn["within_endurance"] is True

    hel_clr = evaluate_hel_dwell_engagement(600.0, weather="clear_day")
    hel_fog = evaluate_hel_dwell_engagement(600.0, weather="heavy_fog_rain")
    assert hel_clr["pk"] > hel_fog["pk"]
    assert hel_clr["transmission"] > hel_fog["transmission"]

    ew_rf = evaluate_ew_jammer_link_budget(250.0, guidance_mode="rf_piloted")
    ew_fo = evaluate_ew_jammer_link_budget(250.0, guidance_mode="fiber_optic")
    assert ew_rf["pk"] > 0.5
    assert ew_fo["pk"] == 0.0 and ew_fo["immune_reason"] == "fiber_optic_tether"

    suite = compare_cuas_effector_suite(drone_model="fpv_fiber_optic_10in", weather="clear_day")
    assert len(suite["summary_table"]) == 7
    ew_row = next(r for r in suite["summary_table"] if "EW" in r["effector"])
    assert ew_row["peak_pk_pct"] == 0.0

    lay = simulate_layered_cuas_defense_mc(
        outer_layer_id="directed_energy_hel",
        weather="heavy_fog_rain",
        n_trials=15,
        use_physics_outer_layer=True,
    )
    assert lay["summary"]["outer_layer_physics_mode"] == "physics_backed"
    assert lay["outer_layer_physics"]["mode"] == "physics_backed"

    conv_top = simulate_convoy_otm_engagement_mc(
        vehicle_speed_mps=15.0,
        attack_geometry="top_attack_dive",
        turret_max_elev_deg=78.0,
        n_trials=20,
    )
    assert conv_top["zenith_blind_risk"] is True

    card = build_drone_defense_mission_card(
        asset_type="moving_convoy",
        drone_model="fpv_fiber_optic_10in",
        attack_profile="steep_top_attack",
        weather="heavy_fog_rain",
        vehicle_speed_mps=15.0,
    )
    assert card["readiness_verdict"] in ("GREEN", "AMBER", "RED")
    assert card["convoy_otm"] is not None
    cot_xml = export_cuas_mission_cot_xml(card)
    root = ET.fromstring(cot_xml)
    assert root.tag == "events" and len(list(root.findall("event"))) >= 4


def test_v27_dji_kml_replay_equations_explainer_api_cli() -> None:
    """Verify DJI/KML replay, 5 new equations / 61 sandboxes, 8th explainer GIF, API & CLI."""
    dji_parsed = parse_dji_or_kml_flight_track(generate_sample_dji_flight_csv())
    assert dji_parsed["source_format"] == "dji_csv"
    kml_parsed = parse_dji_or_kml_flight_track(generate_sample_kml_track())
    assert kml_parsed["source_format"] == "kml"

    rep = simulate_recorded_track_engagement_mc(dji_parsed["enu_csv"], n_mc_trials=10, seed=42)
    assert "engagement_opportunity_timelines" in rep
    first_tid = next(iter(rep["engagement_opportunity_timelines"]))
    assert "dynamic_pitch_deg" in rep["engagement_opportunity_timelines"][first_tid][0]
    assert "zone" in rep["engagement_opportunity_timelines"][first_tid][0]

    assert len(EQUATION_SANDBOX_SPECS) == 115
    for fid in ("CU-12", "CU-13", "CU-14", "SE-10", "SE-11"):
        ev = evaluate_sandbox_equation(fid)
        assert math.isfinite(ev["primary_value"])

    assert "drone_intercept_killchain" in EXPLAINER_MODES
    assert len(EXPLAINER_MODES) == 8
    ep = run_physics_explainer("drone_intercept_killchain")
    assert ep["metrics"]["r_min_safe_m"] > 15.0
    figs = build_explainer_plotly_figures(ep)
    assert len(figs["inset_2d"].data) == 2
    assert "MediaRecorder" in export_explainer_html(ep)
    assert export_explainer_gif(ep, n_frames=6, fps=8, dpi=70).startswith(b"GIF89a")
    gif_path = Path(__file__).resolve().parents[1] / "docs" / "assets" / "drone_intercept_killchain.gif"
    assert gif_path.is_file() and gif_path.stat().st_size > 10_000

    client = TestClient(fastapi_app)
    assert client.get("/health").json()["version"] == "3.1.0"
    assert client.post("/cuas/dead-drone-carry", json={"intercept_range_m": 15.0}).json()["asset_survived"] is False
    assert len(client.post("/cuas/effectors/compare", json={"drone_model": "fpv_7in_18cm_pg7m"}).json()["summary_table"]) == 7
    assert client.post("/cuas/convoy-otm", json={"attack_geometry": "top_attack_dive", "n_trials": 15}).json()["zenith_blind_risk"] is True
    mc_resp = client.post("/cuas/mission-card", json={"drone_model": "fpv_fiber_optic_10in"})
    assert mc_resp.status_code == 200 and "<events>" in mc_resp.json()["cot_xml"]

    runner = CliRunner()
    r1 = runner.invoke(cli_app, ["cuas", "dead-drone-carry", "--range-m", "15", "--json"])
    assert r1.exit_code == 0 and json.loads(r1.output)["asset_survived"] is False
    r2 = runner.invoke(cli_app, ["cuas", "compare-effectors", "--drone", "fpv_fiber_optic_10in", "--json"])
    assert r2.exit_code == 0 and len(json.loads(r2.output)["summary_table"]) == 7
    r3 = runner.invoke(cli_app, ["cuas", "mission-card", "--drone", "fpv_7in_18cm_pg7m", "--json"])
    assert r3.exit_code == 0 and json.loads(r3.output)["readiness_verdict"] in ("GREEN", "AMBER", "RED")


def test_v27_three_tier_simplicity_and_mission_card_ui() -> None:
    """Verify Simple / Standard / Expert tier switching, Mission Card deep link & Expert toggle sync."""
    at = AppTest.from_file(ROOT_APP, default_timeout=90)
    at.session_state["authenticated"] = True
    at.query_params["wb"] = "home"
    at.run()
    assert not at.exception
    assert at.session_state["ui_simplicity_tier"] == "Standard"
    assert at.session_state["ui_expert_mode"] is False

    # Switch Standard -> Simple
    at.radio(key="ui_simplicity_tier").set_value("Simple").run()
    assert not at.exception
    assert at.session_state["ui_simplicity_tier"] == "Simple"
    assert at.session_state["ui_expert_mode"] is False
    assert any(b.key == "home_simple_arr" for b in at.button)

    # Navigate to How It Works in Simple mode
    at.radio(key="active_workbench").set_value("How It Works").run()
    assert not at.exception

    # Switch Simple -> Expert -> Standard
    at.radio(key="ui_simplicity_tier").set_value("Expert").run()
    assert not at.exception
    assert at.session_state["ui_expert_mode"] is True

    at.radio(key="ui_simplicity_tier").set_value("Standard").run()
    assert not at.exception
    assert at.session_state["ui_expert_mode"] is False

    # Deep-link straight to Mission Card
    at_mc = AppTest.from_file(ROOT_APP, default_timeout=90)
    at_mc.session_state["authenticated"] = True
    at_mc.query_params["wb"] = "cuas"
    at_mc.query_params["mod"] = "mission_card"
    at_mc.run()
    assert not at_mc.exception
    assert at_mc.session_state["cuas_stage_tool"] == "Drone Defense Mission Card"
