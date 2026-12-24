"""Comprehensive regression tests for ammo-mc v3.1.0 Defence Research & Systems Engineering Suite."""

from __future__ import annotations

import ast
import hashlib
import io
import json
import math
from pathlib import Path
import zipfile

from fastapi.testclient import TestClient
from openpyxl import load_workbook
from streamlit.testing.v1 import AppTest
from typer.testing import CliRunner

import ammo_mc
from ammo_mc.api import app as fastapi_app
from ammo_mc.cli import app as cli_app
from ammo_mc.data import get_kb
from ammo_mc.equations_library import EQUATION_SANDBOX_SPECS, evaluate_sandbox_equation
from ammo_mc.pipeline import run_simulation
from ammo_mc.presets import get_preset
from ammo_mc.scientific_reporting import (
    build_reproducibility_bundle_zip,
    build_scientific_engineering_dossier,
    generate_engineering_excel_dossier,
    generate_latex_manuscript_package,
    generate_scientific_report_html,
    generate_scientific_report_pdf,
    render_publication_figures,
)
from ammo_mc.systems_engineering import (
    TOPSIS_WEIGHT_PROFILES,
    build_fmea_alarp_risk_register,
    build_vv_credibility_summary,
    compute_live_gum_error_budget,
    evaluate_topsis_architecture_tradeoff,
    propagate_dead_drone_carry_mc,
)

ROOT_APP = str(Path(__file__).resolve().parents[1] / "streamlit_app.py")


def test_v29_live_mc_propagation_and_finite_diff_gum() -> None:
    """Verify live ODE MC propagation, signed central-FD GUM budgets, overrides & VV-11/VV-12."""
    assert ammo_mc.__version__ == "3.1.0"
    kb = get_kb()
    assert len(kb.formulas) == 177
    assert {f["formula_id"] for f in kb.formulas if f.get("is_flagged")} == {"TB-12", "TF-12", "TP-01"}
    assert len(EQUATION_SANDBOX_SPECS) == 115

    ev11 = evaluate_sandbox_equation("VV-11", {"d_pos": 0.2, "d_neg": 0.8})
    ev12 = evaluate_sandbox_equation("VV-12", {"y_plus": 42.0, "y_minus": 38.0, "delta_x": 2.0, "u_input": 1.5})
    assert math.isclose(ev11["primary_value"], 0.8, rel_tol=1e-6)
    assert math.isclose(ev12["primary_value"], 1.0, rel_tol=1e-6)

    # Faster approach speed must increase live-propagated mean R_min,safe
    mc_slow = propagate_dead_drone_carry_mc(approach_speed_mps=18.0, n_samples=25, seed=42)
    mc_fast = propagate_dead_drone_carry_mc(approach_speed_mps=42.0, n_samples=25, seed=42)
    mean_slow = sum(mc_slow["min_safe_samples"]) / len(mc_slow["min_safe_samples"])
    mean_fast = sum(mc_fast["min_safe_samples"]) / len(mc_fast["min_safe_samples"])
    assert mean_fast > mean_slow + 3.0

    # C-UAS live central finite-difference GUM budget
    eb_cuas = compute_live_gum_error_budget(domain="cuas_mission", approach_speed_mps=32.0)
    assert eb_cuas["propagation_method"] == "live_central_finite_difference_ode"
    by_key = {c["param_key"]: c for c in eb_cuas["components"]}
    assert by_key["approach_speed_mps"]["sensitivity_coeff"] > 0.0
    assert by_key["drag_area_m2"]["sensitivity_coeff"] < 0.0
    assert "u_num_ode" in by_key
    assert math.isclose(eb_cuas["u_combined"], math.hypot(eb_cuas["u_type_a"], eb_cuas["u_type_b"]), abs_tol=5e-4)

    # Override changes expanded uncertainty monotonically
    eb_wide = compute_live_gum_error_budget(
        domain="cuas_mission",
        approach_speed_mps=32.0,
        input_uncertainties={"approach_speed_mps": 9.0},
    )
    assert eb_wide["u_expanded"] > eb_cuas["u_expanded"]

    # Ballistics pipeline live vectorized RK4 central-FD GUM budget
    ammo, scn = get_preset("NOTIONAL-AR-01")
    scn_small = scn.model_copy(update={"n_trials": 20, "seed": 42})
    sim = run_simulation(ammo, scn_small)
    eb_bal = compute_live_gum_error_budget(domain="ballistics_pipeline", ammo=ammo, scn=scn_small, sim=sim)
    assert eb_bal["propagation_method"] == "live_central_finite_difference_rk4"
    bal_by_key = {c["param_key"]: c for c in eb_bal["components"]}
    assert bal_by_key["v0_mps"]["sensitivity_coeff"] > 0.0
    assert bal_by_key["form_factor"]["sensitivity_coeff"] < 0.0
    assert "u_num_rk4" in bal_by_key
    assert math.isfinite(eb_bal["u_expanded"]) and eb_bal["u_expanded"] > 0.0


def test_v29_topsis_fmea_alarp_and_vv_credibility() -> None:
    """Verify TOPSIS ranking across all 5 weight profiles, FMEA/ALARP triggers & ASME V&V 20 grades."""
    seen_profiles = {}
    for wp in TOPSIS_WEIGHT_PROFILES:
        res = evaluate_topsis_architecture_tradeoff(weight_profile=wp, seed=42)
        cands = res["candidates"]
        assert len(cands) == 7
        assert [c["rank"] for c in cands] == [1, 2, 3, 4, 5, 6, 7]
        assert all(0.0 <= c["closeness_c_star"] <= 1.0 for c in cands)
        assert len(res["pareto_front_names"]) >= 1
        seen_profiles[wp] = {c["architecture"]: c["closeness_c_star"] for c in cands}
    # Shifting from lethality_first to swap_constrained must materially alter closeness scores
    assert abs(
        seen_profiles["lethality_first"]["30mm AHEAD Airburst Autocannon"]
        - seen_profiles["swap_constrained"]["30mm AHEAD Airburst Autocannon"]
    ) > 0.05

    # Adverse scenario triggers elevated FMEA/ALARP hazards with mitigation reduction
    metrics_bad = {
        "min_safe_intercept_range_m": 46.0,
        "safe_corridor_m": 12.0,
        "zenith_blind_radius_m": 14.0,
        "peak_barrel_temp_c": 195.0,
        "turret_mass_kg": 105.0,
        "peak_recoil_kn": 5.2,
        "mc_rel_ci_pct": 6.5,
        "r_max_effective_m": 80.0,
    }
    fmea = build_fmea_alarp_risk_register(
        "cuas_mission",
        metrics_bad,
        attack_profile="steep_top_attack",
        weather="heavy_fog_rain",
        guidance_mode="fiber_optic_tethered",
        urban_collateral_limit="dense_urban",
        mc_verdict="UNDER_SAMPLED",
    )
    assert fmea["unacceptable_count"] >= 3
    assert fmea["safety_case_verdict"] == "HOLD — UNACCEPTABLE RISK PRESENT"
    assert all(h["rpn_residual"] <= h["rpn_initial"] for h in fmea["hazards"])

    # ASME V&V 20 credibility elevates V3 -> V4 when Digital Twin active
    v3 = build_vv_credibility_summary(calibration_profile=None)
    v4 = build_vv_credibility_summary(calibration_profile={"pattern_scale": 1.04})
    assert v3["all_benchmarks_passed"] is True and v3["benchmarks_total"] == 6
    assert v3["credibility_grade"].startswith("V3")
    assert v4["credibility_grade"].startswith("V4")


def test_v29_iso_a4_nato_latex_9sheet_excel_and_bundle() -> None:
    """Verify A4/Letter PDF, NATO STO LaTeX, 9-sheet Excel, 5 figures & SHA-256 ZIP integrity."""
    d_a4 = build_scientific_engineering_dossier(
        title="Layered Short-Range C-UAS Architecture Study",
        document_id="TR-SE-2026-009",
        project_id="PRJ-EU-2026-09",
        work_package="WP-4.1 Systems Verification",
        classification="UNCLASSIFIED // ENGINEERING REVIEW",
        reviewer="Lead Systems Architect",
        page_size="A4",
        weight_profile="all_weather_fiber_optic",
        conclusions="Adopt layered kinetic + EO architecture for all-weather fiber-optic threats.",
        n_mc_samples=32,
        seed=42,
    )
    assert d_a4["schema_version"] == "3.1.0"
    assert d_a4["document_control"]["page_size"] == "A4"
    assert "Adopt layered kinetic" in d_a4["conclusions"]
    # Confirm barrel temperature comes from live thermal solver, not legacy 112 + 4.5*n heuristic
    assert abs(d_a4["headline_metrics"]["peak_barrel_temp_c"] - (112.0 + 4.5 * 6)) > 20.0

    figs = render_publication_figures(d_a4, formats=("png", "svg", "pdf"), dpi=110)
    assert "fig5_topsis_and_risk_matrix" in figs and len(figs) == 5

    pdf_a4 = generate_scientific_report_pdf(d_a4, page_size="A4")
    pdf_let = generate_scientific_report_pdf(d_a4, page_size="Letter")
    assert pdf_a4.startswith(b"%PDF-") and pdf_let.startswith(b"%PDF-")
    assert pdf_a4 != pdf_let

    html_a4 = generate_scientific_report_html(d_a4)
    assert "@page { size: A4;" in html_a4
    assert "TOPSIS Architecture Trade-Off" in html_a4
    assert "UNCLASSIFIED // ENGINEERING REVIEW" in html_a4

    tex_nato = generate_latex_manuscript_package(d_a4, style="nato_sto", page_size="A4")
    assert r"\documentclass[11pt,a4paper]{article}" in tex_nato["manuscript_tex"]
    assert r"\usepackage{amsmath,amssymb,booktabs,graphicx,hyperref,fancyhdr}" in tex_nato["manuscript_tex"]
    assert "Report Documentation Page" in tex_nato["manuscript_tex"]
    assert "fig5_topsis_and_risk_matrix.pdf" in tex_nato["manuscript_tex"]
    for sid in tex_nato["cited_source_ids"]:
        assert f"ammo_{sid.lower()}_" in tex_nato["references_bib"]

    tex_let = generate_latex_manuscript_package(d_a4, style="article", page_size="Letter")
    assert r"\documentclass[11pt,letterpaper]{article}" in tex_let["manuscript_tex"]

    xlsx = generate_engineering_excel_dossier(d_a4)
    wb = load_workbook(io.BytesIO(xlsx), data_only=False)
    assert len(wb.sheetnames) == 9
    top_vals = [str(c.value or "") for row in wb["TOPSIS_TradeOff"].iter_rows() for c in row]
    assert any("=RANK(" in v for v in top_vals)
    hz_vals = [str(c.value or "") for row in wb["FMEA_ALARP_Risks"].iter_rows() for c in row]
    assert any("=COUNTIF(" in v for v in hz_vals)

    zip_bytes = build_reproducibility_bundle_zip(d_a4, latex_style="nato_sto", figure_dpi=100)
    with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
        names = set(zf.namelist())
        assert "data/topsis_tradeoff.csv" in names
        assert "data/fmea_alarp_risks.csv" in names
        assert "data/vv_benchmarks.csv" in names
        assert "figures/fig5_topsis_and_risk_matrix.pdf" in names
        ast.parse(zf.read("reproduce.py").decode("utf-8"))
        manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
        assert manifest["schema_version"] == "3.1.0"
        assert manifest["page_size"] == "A4"
        for fpath, expected_sha in manifest["files"].items():
            assert hashlib.sha256(zf.read(fpath)).hexdigest() == expected_sha


def test_v29_api_cli_and_reporting_studio_ui(tmp_path: Path) -> None:
    """Verify FastAPI /systems/*, CLI systems-tradeoff & report-dossier, and Streamlit Studio UI."""
    client = TestClient(fastapi_app)
    assert client.get("/health").json()["version"] == "3.1.0"

    r_top = client.post("/systems/topsis", json={"weight_profile": "swap_constrained"})
    assert r_top.status_code == 200 and len(r_top.json()["candidates"]) == 7

    r_fmea = client.post(
        "/systems/fmea",
        json={"document_id": "DOC-FMEA-01", "n_mc_samples": 24, "page_size": "A4", "weather": "heavy_fog_rain"},
    )
    assert r_fmea.status_code == 200
    assert "fmea_alarp" in r_fmea.json() and "vv_credibility" in r_fmea.json()

    r_tex = client.post(
        "/reports/latex",
        json={"document_id": "DOC-NATO-01", "latex_style": "nato_sto", "page_size": "A4", "n_mc_samples": 24},
    )
    assert r_tex.status_code == 200 and "Report Documentation Page" in r_tex.json()["manuscript_tex"]

    runner = CliRunner()
    res_top = runner.invoke(cli_app, ["systems-tradeoff", "--weight-profile", "lethality_first", "--json"])
    assert res_top.exit_code == 0, res_top.output
    assert len(json.loads(res_top.output)["candidates"]) == 7

    out_pdf = tmp_path / "a4_dossier.pdf"
    res_rep = runner.invoke(
        cli_app,
        ["report-dossier", "--page-size", "A4", "--weight-profile", "balanced", "--samples", "24", "--out-pdf", str(out_pdf), "--json"],
    )
    assert res_rep.exit_code == 0, res_rep.output
    assert out_pdf.is_file() and json.loads(res_rep.output)["page_size"] == "A4"

    at = AppTest.from_file(ROOT_APP, default_timeout=90)
    at.session_state["authenticated"] = True
    at.session_state["_active_cuas_profile"] = {
        "n_barrels": 8,
        "ammunition_preset": "12G_TSS_NO2_C_UAS",
        "drone_model": "fpv_7in_18cm_pg7m",
        "label": "8-bbl circular test",
    }
    at.query_params["wb"] = "reports"
    at.run()
    assert not at.exception
    assert at.session_state["active_workbench"] == "Audit & Sources"
    assert at.session_state["audit_active_subview"] == "Scientific & Engineering Reports"
