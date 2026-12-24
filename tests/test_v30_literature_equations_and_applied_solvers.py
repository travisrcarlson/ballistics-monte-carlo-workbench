"""Comprehensive regression tests for ammo-mc v3.1.0: 150 sources, 177 equations, 115 sandboxes & live solvers."""

from __future__ import annotations

import json
import math
from pathlib import Path

from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest
from typer.testing import CliRunner

import ammo_mc
from ammo_mc.advanced_armor import (
    evaluate_ceramic_composite_armor_v50,
    simulate_tandem_shaped_charge_vs_era,
)
from ammo_mc.api import app as fastapi_app
from ammo_mc.cli import app as cli_app
from ammo_mc.cuas_drone_ops import (
    build_drone_defense_mission_card,
    compare_cuas_effector_suite,
    evaluate_hel_dwell_engagement,
    evaluate_hpm_effector_engagement,
)
from ammo_mc.cuas_mission import simulate_cuas_sustained_logistics_mc
from ammo_mc.data import get_kb
from ammo_mc.equations_library import EQUATION_SANDBOX_SPECS, evaluate_sandbox_equation
from ammo_mc.literature import build_literature_audit_summary
from ammo_mc.scientific_reporting import (
    build_engineering_error_budget,
    build_scientific_engineering_dossier,
)
from ammo_mc.systems_engineering import (
    evaluate_swarm_salvo_attrition,
    evaluate_topsis_architecture_tradeoff,
)
from ammo_mc.terminal_blast import evaluate_blast_field
from ammo_mc.terminal_frag import evaluate_dynamic_fragment_spray

ROOT_APP = str(Path(__file__).resolve().parents[1] / "streamlit_app.py")


def test_v30_138_sources_166_equations_and_79_sandboxes() -> None:
    """Verify 150 OpenAlex-verified sources at 100% linkage, 177 formulas & all 14 new sandboxes."""
    assert ammo_mc.__version__ == "3.1.0"
    kb = get_kb()
    assert len(kb.sources) == 150
    assert len(kb.formulas) == 177
    assert len(EQUATION_SANDBOX_SPECS) == 115
    assert {f["formula_id"] for f in kb.formulas if f.get("is_flagged")} == {"TB-12", "TF-12", "TP-01"}

    lit_sum = build_literature_audit_summary()
    assert lit_sum["total_sources"] == 150
    assert lit_sum["linked_source_coverage_pct"] == 100.0
    assert lit_sum["doi_sources"] >= 80
    for idx in range(121, 139):
        sid = f"S{idx}"
        assert sid in kb.sources_by_id
        assert kb.sources_by_id[sid]["doi"]

    new_ids = (
        "IB-09", "IB-10",
        "SE-12", "SE-13", "SE-14", "SE-15", "SE-16",
        "TB-17", "TF-16",
        "TP-07", "TP-08",
        "CU-15", "CU-16",
        "VV-13",
    )
    for fid in new_ids:
        ev = evaluate_sandbox_equation(fid)
        assert math.isfinite(ev["primary_value"]) and ev["primary_value"] > 0.0, f"Bad sandbox {fid}: {ev}"


def test_v30_applied_hel_hpm_thermal_blast_frag_armor_acoustics_and_swarm() -> None:
    """Verify all 14 new equations actively drive live physics solvers with correct signs."""
    # 1. HEL Fried turbulence, Rytov scintillation & Smith thermal blooming
    hel_calm = evaluate_hel_dwell_engagement(800.0, cn2_m23=5e-15, crosswind_mps=8.0)
    hel_turb = evaluate_hel_dwell_engagement(800.0, cn2_m23=5e-13, crosswind_mps=0.5)
    assert hel_calm["fried_r0_cm"] > hel_turb["fried_r0_cm"]
    assert hel_calm["blooming_strehl"] > hel_turb["blooming_strehl"]
    assert hel_calm["irradiance_w_cm2"] > hel_turb["irradiance_w_cm2"]

    # 2. HPM 7th effector: defeats fiber-optic drone in heavy fog & decays with range
    hpm_near = evaluate_hpm_effector_engagement(120.0, drone_model="fpv_fiber_optic_10in", weather="heavy_fog_rain")
    hpm_far = evaluate_hpm_effector_engagement(900.0, drone_model="fpv_fiber_optic_10in", weather="heavy_fog_rain")
    assert hpm_near["pk"] > hpm_far["pk"] and hpm_near["pk"] > 0.7
    assert hpm_near["e_field_kv_per_m"] > hpm_far["e_field_kv_per_m"]

    suite = compare_cuas_effector_suite(drone_model="fpv_fiber_optic_10in", weather="heavy_fog_rain")
    assert len(suite["summary_table"]) == 7
    assert any("Microwave" in r["effector"] for r in suite["summary_table"])

    topsis = evaluate_topsis_architecture_tradeoff(weather="heavy_fog_rain", seed=42)
    assert len(topsis["candidates"]) == 7
    assert any("HPM" in c["architecture"] for c in topsis["candidates"])

    # 3. Lawton bore erosion & IB-10 nonlinear cooling in sustained logistics
    sl = simulate_cuas_sustained_logistics_mc(n_waves=4, drones_per_wave=3, n_barrels=6, n_trials=12, seed=42)
    assert sl["summary"]["bore_erosion_um_per_barrel"] > 0.0
    assert sl["summary"]["est_barrel_life_rounds"] > 100

    # 4. Exact Friedlander decay constant b inside evaluate_blast_field
    bf = evaluate_blast_field(25.0, 10.0)
    assert "friedlander_b" in bf and bf["friedlander_b"] > 0.0

    # 5. Dynamic controlled fragmentation spray (forward shift > 0 when V_w > 0)
    dyn_stat = evaluate_dynamic_fragment_spray(v_warhead_mps=0.0, static_angle_deg=90.0)
    dyn_mov = evaluate_dynamic_fragment_spray(v_warhead_mps=850.0, static_angle_deg=90.0)
    assert dyn_mov["theta_dynamic_deg"] < dyn_stat["theta_dynamic_deg"]
    assert dyn_mov["v_dynamic_mps"] > dyn_stat["v_dynamic_mps"]

    # 6. Rosenberg-Dekel & Zaera-Florence ceramic armor V50
    arm = evaluate_ceramic_composite_armor_v50(ceramic_thk_mm=10.0, backing_thk_mm=6.0, rha_plate_mm=20.0)
    assert arm["ceramic_v50_mps"] > 300.0 and arm["rha_ballistic_limit_mps"] > 300.0
    tand = simulate_tandem_shaped_charge_vs_era(has_ceramic_tile=True, ceramic_thickness_mm=40.0)
    assert tand["ceramic_v50_mps"] > 400.0

    # 7. Multirotor acoustics in Mission Card
    card = build_drone_defense_mission_card(drone_model="fpv_7in_18cm_pg7m")
    ac = card["acoustic_signature"]
    assert ac["hover_power_w"] > 50.0 and ac["acoustic_detect_range_m"] > 20.0

    # 8. Hughes-Armstrong swarm attrition & Student-t U_95,t
    sw_ok = evaluate_swarm_salvo_attrition(n_attackers=6, defender_shots=24, pk_per_shot=0.80)
    sw_sat = evaluate_swarm_salvo_attrition(n_attackers=24, defender_shots=12, pk_per_shot=0.60)
    assert sw_ok["zero_leaker_prob"] > sw_sat["zero_leaker_prob"]
    assert sw_sat["is_saturated"] is True and sw_sat["expected_leakers"] > 10.0

    eb = build_engineering_error_budget(domain="cuas_mission")
    assert eb["k_student_t95"] >= 1.96
    assert eb["u_expanded_t95"] >= eb["u_expanded"]

    d = build_scientific_engineering_dossier(n_mc_samples=24, seed=42)
    assert d["schema_version"] == "3.1.0"
    assert d["swarm_attrition"] is not None
    assert "S138" in d["cited_source_ids"]


def test_v30_api_cli_and_ui() -> None:
    """Verify new FastAPI routes, CLI subcommands & Streamlit Reporting/Literature views."""
    client = TestClient(fastapi_app)
    assert client.get("/health").json()["version"] == "3.1.0"
    assert client.post("/cuas/hpm", json={"slant_range_m": 180.0, "weather": "heavy_fog_rain"}).status_code == 200
    assert client.post("/systems/swarm-attrition", json={"n_attackers": 10, "defender_shots": 16}).status_code == 200
    assert client.post("/armor/ceramic-v50", json={"ceramic_thk_mm": 10.0}).status_code == 200

    runner = CliRunner()
    r_hpm = runner.invoke(cli_app, ["cuas", "hpm", "--range-m", "180", "--json"])
    assert r_hpm.exit_code == 0 and json.loads(r_hpm.output)["pk"] > 0.5
    r_sw = runner.invoke(cli_app, ["systems-swarm", "--attackers", "10", "--shots", "16", "--json"])
    assert r_sw.exit_code == 0 and "saturation_threshold" in json.loads(r_sw.output)

    at_lit = AppTest.from_file(ROOT_APP, default_timeout=90)
    at_lit.session_state["authenticated"] = True
    at_lit.query_params["wb"] = "literature"
    at_lit.run()
    assert not at_lit.exception

    at_rep = AppTest.from_file(ROOT_APP, default_timeout=90)
    at_rep.session_state["authenticated"] = True
    at_rep.query_params["wb"] = "reports"
    at_rep.run()
    assert not at_rep.exception
