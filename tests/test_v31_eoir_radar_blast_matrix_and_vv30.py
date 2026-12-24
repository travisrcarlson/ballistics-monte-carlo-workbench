"""Comprehensive regression tests for ammo-mc v3.1.0: EO/IR TTP, Swerling radar, urban blast/ground-shock, 115 sandboxes, 156-cell matrix & B-30 V&V."""

from __future__ import annotations

import io
import json
import math
from pathlib import Path
import time

from fastapi.testclient import TestClient
from openpyxl import load_workbook
from scipy import integrate, stats
from streamlit.testing.v1 import AppTest
from typer.testing import CliRunner

import ammo_mc
from ammo_mc.api import app as fastapi_app
from ammo_mc.cli import app as cli_app
from ammo_mc.cuas_drone_ops import build_drone_defense_mission_card
from ammo_mc.cuas_mission import simulate_cuas_kill_chain_mc
from ammo_mc.data import get_kb
from ammo_mc.equations_library import (
    EQUATION_SANDBOX_SPECS,
    ea_12_fay_riddell_stagnation_heating,
    evaluate_sandbox_equation,
    se_17_johnson_ttp_acquisition,
    se_18_eoir_thermal_snr_range,
    se_19_marcum_nonfluctuating_pd,
    se_20_swerling_fluctuating_pd,
    se_21_two_ray_multipath_factor,
    sweep_sandbox_equation,
)
from ammo_mc.exterior import eb_18_dynamic_stability_factor
from ammo_mc.formulas_registry import FORMULA_REGISTRY
from ammo_mc.interior import ib_11_le_duc_interior_ballistics
from ammo_mc.literature import build_literature_audit_summary
from ammo_mc.scientific_reporting import (
    build_scientific_engineering_dossier,
    generate_engineering_excel_dossier,
    generate_scientific_report_pdf,
    render_capability_gap_heatmap,
    render_publication_figures,
)
from ammo_mc.systems_engineering import (
    compare_engineering_dossiers,
    evaluate_capability_gap_matrix,
    recommend_system_mitigations,
)
from ammo_mc.terminal_blast import (
    evaluate_blast_field,
    tb_18_blast_wall_diffraction,
    tb_19_confined_quasistatic_pressure,
    tb_20_ground_shock_ppv,
)
from ammo_mc.validation import run_extended_vv_benchmarks

ROOT_APP = str(Path(__file__).resolve().parents[1] / "streamlit_app.py")


def test_v31_literature_formulas_and_all_115_sandboxes() -> None:
    """Verify 150 sources (93 DOIs, 100% linkage), 177 governed equations & all 115 sandboxes."""
    assert ammo_mc.__version__ == "3.1.0"
    kb = get_kb()
    assert len(kb.sources) == 150
    assert len(kb.formulas) == 177
    assert len(FORMULA_REGISTRY) == 177
    assert {f["formula_id"] for f in kb.formulas if f.get("is_flagged")} == {"TB-12", "TF-12", "TP-01"}
    assert len(EQUATION_SANDBOX_SPECS) == 115

    lit_sum = build_literature_audit_summary()
    assert lit_sum["total_sources"] == 150
    assert lit_sum["doi_sources"] == 93
    assert lit_sum["total_formulas"] == 177
    assert lit_sum["linked_source_coverage_pct"] == 100.0

    for fid in sorted(EQUATION_SANDBOX_SPECS):
        ev = evaluate_sandbox_equation(fid)
        assert math.isfinite(ev["primary_value"]), f"Non-finite eval for {fid}"
        sw = sweep_sandbox_equation(fid, points=6)
        assert all(math.isfinite(y) for y in sw["y_values"]), f"Non-finite sweep for {fid}"


def test_v31_eoir_swerling_quadrature_and_multipath() -> None:
    """Verify SE-17..SE-21 including exact numerical quadrature check for Swerling Case 1 & Case 3."""
    ttp = se_17_johnson_ttp_acquisition(target_area_m2=0.16, range_m=280.0, extinction_km_inv=0.25)
    assert ttp["p_detect"] > ttp["p_recognize"] > ttp["p_identify"]
    ttp_r50 = se_17_johnson_ttp_acquisition(target_area_m2=0.16, range_m=ttp["detect_range_50pct_m"], extinction_km_inv=0.25)
    assert math.isclose(ttp_r50["p_detect"], 0.5, abs_tol=1e-3)

    snr_clear = se_18_eoir_thermal_snr_range(range_m=280.0, extinction_km_inv=0.12)
    snr_fog = se_18_eoir_thermal_snr_range(range_m=280.0, extinction_km_inv=2.60)
    assert snr_clear["snr_db"] > snr_fog["snr_db"] + 2.0

    # Exact quadrature verification of Swerling Case 1 & Case 3 vs integral over Marcum Q_Np
    pfa = 1.0e-6
    for n_p in (1, 4):
        snr_db = 12.0
        snr_lin = 10.0 ** (snr_db / 10.0)
        gamma = 0.5 * float(stats.chi2.isf(pfa, df=2 * n_p))

        def _marcum(s: float) -> float:
            return float(stats.ncx2.sf(2.0 * gamma, df=2 * n_p, nc=2.0 * n_p * s))

        sw1_q, _ = integrate.quad(lambda u: _marcum(snr_lin * u) * math.exp(-u), 0.0, 35.0, limit=200)
        sw3_q, _ = integrate.quad(lambda u: _marcum(0.5 * snr_lin * u) * u * math.exp(-u), 0.0, 35.0, limit=200)
        sw0 = se_19_marcum_nonfluctuating_pd(snr_db=snr_db, p_fa=pfa, n_pulses=n_p)["pd"]
        sw1 = se_20_swerling_fluctuating_pd(snr_db=snr_db, p_fa=pfa, swerling_case=1, n_pulses=n_p)["pd"]
        sw3 = se_20_swerling_fluctuating_pd(snr_db=snr_db, p_fa=pfa, swerling_case=3, n_pulses=n_p)["pd"]
        assert abs(sw1 - sw1_q) < 1e-4
        assert abs(sw3 - sw3_q) < 1e-4
        assert sw1 < sw3 < sw0 or snr_db < 10.0

    mp = se_21_two_ray_multipath_factor(radar_height_m=4.0, target_height_m=8.0, range_m=250.0, freq_ghz=15.0)
    assert math.isfinite(mp["f4_db"]) and 0.0 <= mp["f_one_way"] <= 2.0


def test_v31_blast_interior_exterior_and_hypersonic_solvers() -> None:
    """Verify TB-18..TB-20, IB-11, EB-18, EA-12 physics signs and live blast field wiring."""
    wall_on = tb_18_blast_wall_diffraction(10.0, 4.0, 3.5, 8.0, 1.5)
    wall_off = tb_18_blast_wall_diffraction(10.0, 4.0, 0.0, 8.0, 1.5)
    assert wall_on["in_shadow_zone"] is True
    assert wall_on["ps_shielded_kpa"] < wall_off["ps_freefield_kpa"]
    assert 0.18 <= wall_on["pressure_attenuation_factor"] < 1.0

    conf_sealed = tb_19_confined_quasistatic_pressure(2.0, 80.0, 0.0)
    conf_vented = tb_19_confined_quasistatic_pressure(2.0, 80.0, 8.0)
    assert conf_sealed["p_qs_kpa"] > conf_vented["p_qs_kpa"] > 0.0
    assert conf_vented["blowdown_time_ms"] < conf_sealed["blowdown_time_ms"]

    gs_near = tb_20_ground_shock_ppv(25.0, 10.0)
    gs_far = tb_20_ground_shock_ppv(25.0, 40.0)
    assert gs_near["ppv_mm_s"] > gs_far["ppv_mm_s"] > 0.0

    bf_free = evaluate_blast_field(12.0, 10.0, explosive="TNT")
    bf_wall = evaluate_blast_field(12.0, 10.0, explosive="TNT", barrier_height_m=3.5, barrier_distance_m=4.0)
    assert "ground_shock_ppv_mm_s" in bf_free and bf_free["ground_shock_ppv_mm_s"] > 0.0
    assert bf_wall["Ps_kPa"] < bf_free["Ps_kPa"]
    assert bf_wall["in_shadow_zone"] == 1.0

    ld = ib_11_le_duc_interior_ballistics()
    assert 600.0 < ld["v_muzzle_mps"] < 1100.0
    assert 150.0 < ld["p_max_mpa"] < 550.0

    ds_ok = eb_18_dynamic_stability_factor(sg=2.0)
    ds_low = eb_18_dynamic_stability_factor(sg=1.02)
    assert ds_ok["is_dynamically_stable"] is True
    assert ds_low["is_dynamically_stable"] is False

    ht_m4 = ea_12_fay_riddell_stagnation_heating(velocity_mps=1360.0)
    ht_m7 = ea_12_fay_riddell_stagnation_heating(velocity_mps=2380.0)
    assert ht_m7["q_dot_mw_m2"] > ht_m4["q_dot_mw_m2"] * 4.0
    assert 1.5 < ht_m7["cp_max_newtonian"] < 2.0


def test_v31_live_cuas_wiring_and_pdr_cdr_suite() -> None:
    """Verify live sensor diagnostics, Mission Card fields, 156-cell matrix, Rev A/B diff, mitigations & fast PDF."""
    kc = simulate_cuas_kill_chain_mc(weather="heavy_fog_rain", approach_altitude_m=6.0, n_trials=20, seed=42)
    spd = kc["sensor_physics_diagnostics"]
    assert spd["multipath_active"] is True
    assert 0.0 <= spd["radar_swerling1_pd"] <= 1.0

    card = build_drone_defense_mission_card(weather="clear_day", attack_profile="head_on_fast")
    assert "acoustic_signature" in card
    assert "hel_atmosphere" in card and card["hel_atmosphere"]["fried_r0_cm"] > 0.0
    assert "sensor_physics" in card and card["sensor_physics"]["eoir_r50_detect_m"] > 0.0
    assert len(card["effector_suite"]["summary_table"]) == 7

    t0 = time.perf_counter()
    mat = evaluate_capability_gap_matrix(urban_collateral_limit="suburban")
    dt_mat = time.perf_counter() - t0
    assert mat["total_cells"] == 156
    assert mat["green_count"] + mat["amber_count"] + mat["red_count"] == 156
    assert len(mat["z_verdict"]) == 13 and len(mat["z_verdict"][0]) == 12
    assert dt_mat < 10.0

    hm_png = render_capability_gap_heatmap(mat, formats=("png",), dpi=120)["png"]
    assert hm_png.startswith(b"\x89PNG")

    d_a = build_scientific_engineering_dossier(
        document_id="REV-A",
        revision="Rev A",
        attack_profile="steep_top_attack",
        weather="heavy_fog_rain",
        n_mc_samples=40,
        seed=42,
    )
    d_b = build_scientific_engineering_dossier(
        document_id="REV-B",
        revision="Rev B",
        attack_profile="head_on_fast",
        weather="clear_day",
        n_mc_samples=40,
        seed=42,
    )
    diff = compare_engineering_dossiers(d_a, d_b)
    assert diff["rev_a_id"].startswith("REV-A") and diff["rev_b_id"].startswith("REV-B")
    assert "headline_deltas" in diff and len(diff["requirements_comparison"]) > 0

    mit = recommend_system_mitigations(d_a)
    assert len(mit["options"]) == 5
    assert mit["best_minimum_swap_c_option"]

    # Pre-rendered figures_png PDF export & 10-sheet Excel Capability_Matrix
    figs = render_publication_figures(d_b, formats=("png",), dpi=130)
    figs_png = {k: v["png"] for k, v in figs.items()}
    pdf_fast = generate_scientific_report_pdf(d_b, page_size="A4", figures_png=figs_png)
    assert pdf_fast.startswith(b"%PDF") and len(pdf_fast) > 20_000

    xlsx_10 = generate_engineering_excel_dossier(d_b, capability_matrix=mat)
    wb = load_workbook(io.BytesIO(xlsx_10), data_only=False)
    assert len(wb.sheetnames) == 10
    assert "Capability_Matrix" in wb.sheetnames


def test_v31_vv_benchmarks_api_cli_and_ui() -> None:
    """Verify B-01..B-30 (30/30 physics PASS, 52/52 total), REST API, CLI & Streamlit UI smoke."""
    vv = run_extended_vv_benchmarks(seed=42, n_mc_v08=10_000)
    assert vv["version"] == "3.1.0"
    assert vv["summary"]["physics_total"] == 30
    assert vv["summary"]["physics_passed"] == 30
    assert vv["summary"]["total_checks"] == 52
    b_ids = {b["benchmark_id"] for b in vv["physics_benchmarks"]}
    assert {"B-26", "B-27", "B-28", "B-29", "B-30"}.issubset(b_ids)

    client = TestClient(fastapi_app)
    assert client.get("/health").json()["version"] == "3.1.0"
    r_mat = client.post("/systems/capability-matrix", json={"urban_collateral_limit": "suburban"})
    assert r_mat.status_code == 200 and r_mat.json()["total_cells"] == 156
    r_bl = client.post("/blast/urban-shielding", json={"charge_mass_tnt_kg": 10.0, "wall_height_m": 3.5})
    assert r_bl.status_code == 200 and r_bl.json()["blast_wall"]["in_shadow_zone"] is True
    r_sr = client.post("/sensors/eoir-radar", json={"snr_db": 15.0, "swerling_case": 1})
    assert r_sr.status_code == 200 and 0.6 < r_sr.json()["swerling"]["pd"] < 0.7

    runner = CliRunner()
    c_mat = runner.invoke(cli_app, ["systems-matrix", "--json"])
    assert c_mat.exit_code == 0 and json.loads(c_mat.output)["total_cells"] == 156
    c_mit = runner.invoke(cli_app, ["systems-mitigate", "--json"])
    assert c_mit.exit_code == 0 and len(json.loads(c_mit.output)["options"]) == 5

    # Streamlit AppTest smoke on reports and iatg
    for wb_key in ("reports", "iatg"):
        at = AppTest.from_file(ROOT_APP, default_timeout=90)
        at.query_params["wb"] = wb_key
        at.run()
        assert not at.exception, f"UI exception on wb={wb_key}: {at.exception}"
