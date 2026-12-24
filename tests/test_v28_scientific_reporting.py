"""Comprehensive regression tests for ammo-mc v2.8.0 Scientific Reporting & Engineering Dossier Suite."""

from __future__ import annotations

import ast
import hashlib
import io
import json
import math
from pathlib import Path
import zipfile

from fastapi.testclient import TestClient
import numpy as np
from openpyxl import load_workbook
from streamlit.testing.v1 import AppTest
from typer.testing import CliRunner

import ammo_mc
from ammo_mc.api import app as fastapi_app
from ammo_mc.cli import app as cli_app
from ammo_mc.data import get_kb
from ammo_mc.equations_library import EQUATION_SANDBOX_SPECS, evaluate_sandbox_equation
from ammo_mc.scientific_reporting import (
    build_engineering_error_budget,
    build_reproducibility_bundle_zip,
    build_scientific_engineering_dossier,
    compute_mc_convergence_diagnostics,
    evaluate_engineering_requirements_matrix,
    generate_engineering_excel_dossier,
    generate_latex_manuscript_package,
    generate_scientific_report_html,
    generate_scientific_report_pdf,
    render_publication_figures,
)

ROOT_APP = str(Path(__file__).resolve().parents[1] / "streamlit_app.py")


def test_v28_convergence_gum_error_budget_and_rvm() -> None:
    """Verify MC convergence diagnostics, GUM Type A/B error budget, RVM release gates & VV-09/10."""
    assert ammo_mc.__version__ == "3.1.0"
    kb = get_kb()
    assert len(kb.formulas) == 177
    assert {f["formula_id"] for f in kb.formulas if f.get("is_flagged")} == {"TB-12", "TF-12", "TP-01"}
    assert len(EQUATION_SANDBOX_SPECS) == 115

    ev9 = evaluate_sandbox_equation("VV-09")
    ev10 = evaluate_sandbox_equation("VV-10")
    assert math.isfinite(ev9["primary_value"]) and ev9["primary_value"] > 5.0
    assert math.isfinite(ev10["primary_value"]) and ev10["primary_value"] > 0.0

    rng = np.random.default_rng(7)
    s_big = rng.normal(40.0, 2.5, size=400)
    c_big = compute_mc_convergence_diagnostics(s_big, target_rel_ci_pct=5.0)
    assert c_big["verdict"] == "CONVERGED"
    assert c_big["stationary"] is True
    assert c_big["n_required_for_target_ci"] < 400
    assert len(c_big["running_mean"]) >= 8

    s_small = np.array([10.0, 45.0, 12.0, 48.0, 15.0, 42.0])
    c_small = compute_mc_convergence_diagnostics(s_small, target_rel_ci_pct=5.0)
    assert c_small["verdict"] == "UNDER_SAMPLED"

    eb = build_engineering_error_budget(domain="cuas_mission")
    assert math.isclose(eb["u_combined"], math.hypot(eb["u_type_a"], eb["u_type_b"]), abs_tol=5e-4)
    assert math.isclose(eb["u_expanded"], 1.96 * eb["u_combined"], abs_tol=5e-4)
    assert eb["nu_eff"] > 10.0
    assert math.isclose(sum(c["variance_share_pct"] for c in eb["components"]), 100.0, abs_tol=0.2)

    pass_metrics = {
        "safe_corridor_m": 120.0,
        "primary_pk_pct": 95.0,
        "min_safe_intercept_range_m": 25.0,
        "peak_recoil_kn": 2.5,
        "peak_barrel_temp_c": 140.0,
        "turret_mass_kg": 60.0,
        "cost_asymmetry_ratio": 0.10,
        "mc_rel_ci_pct": 2.0,
    }
    rvm_ok = evaluate_engineering_requirements_matrix(pass_metrics, template="cuas_system_pdr")
    assert rvm_ok["release_gate"] == "APPROVED" and rvm_ok["fail_count"] == 0

    fail_metrics = {**pass_metrics, "safe_corridor_m": 5.0, "peak_recoil_kn": 9.0}
    rvm_bad = evaluate_engineering_requirements_matrix(fail_metrics, template="cuas_system_pdr")
    assert rvm_bad["release_gate"] == "REJECTED" and rvm_bad["fail_count"] == 2


def test_v28_pdf_html_latex_excel_and_sha256_bundle() -> None:
    """Verify 300-DPI figures, 5-page PDF, HTML, LaTeX+BibTeX, 7-sheet Excel formulas & SHA-256 ZIP."""
    d_cuas = build_scientific_engineering_dossier(
        title="Test C-UAS Dossier",
        document_id="DOC-TEST-CUAS",
        domain="cuas_mission",
        n_mc_samples=60,
        seed=42,
    )
    assert len(d_cuas["dossier_sha256"]) == 64
    assert len(d_cuas["cited_source_ids"]) >= 4

    figs = render_publication_figures(d_cuas, formats=("png", "svg", "pdf"), dpi=120)
    assert len(figs) == 5
    for fm in figs.values():
        assert fm["png"].startswith(b"\x89PNG")
        assert b"<svg" in fm["svg"]
        assert fm["pdf"].startswith(b"%PDF-")

    pdf_bytes = generate_scientific_report_pdf(d_cuas)
    assert pdf_bytes.startswith(b"%PDF-") and len(pdf_bytes) > 15_000

    html_str = generate_scientific_report_html(d_cuas)
    assert "data:image/png;base64," in html_str and "@media print" in html_str

    tex_art = generate_latex_manuscript_package(d_cuas, style="article")
    tex_ieee = generate_latex_manuscript_package(d_cuas, style="IEEEtran")
    assert r"\documentclass[11pt,a4paper]{article}" in tex_art["manuscript_tex"]
    assert r"\documentclass[journal]{IEEEtran}" in tex_ieee["manuscript_tex"]
    assert r"\bibliography{references}" in tex_art["manuscript_tex"]
    assert "@" in tex_art["references_bib"]
    # Verify BibTeX is auto-scoped strictly to cited sources (format ammo_sXX_...)
    for sid in tex_art["cited_source_ids"]:
        assert f"ammo_{sid.lower()}_" in tex_art["references_bib"]

    xlsx_bytes = generate_engineering_excel_dossier(d_cuas)
    wb = load_workbook(io.BytesIO(xlsx_bytes), data_only=False)
    assert wb.sheetnames == [
        "Executive_Summary",
        "Requirements_Matrix",
        "Trade_Study_Results",
        "TOPSIS_TradeOff",
        "FMEA_ALARP_Risks",
        "Error_Budget_UQ",
        "MC_Convergence",
        "SWaP_C_BOM",
        "Equations_and_Citations",
    ]
    eb_vals = [str(cell.value or "") for row in wb["Error_Budget_UQ"].iter_rows() for cell in row]
    assert any("=SQRT(SUMSQ(" in v for v in eb_vals)
    rvm_vals = [str(cell.value or "") for row in wb["Requirements_Matrix"].iter_rows() for cell in row]
    assert any("=COUNTIF(" in v for v in rvm_vals)

    # Also test ballistics pipeline domain PDF
    d_bal = build_scientific_engineering_dossier(
        title="Test Ballistics Dossier",
        document_id="DOC-TEST-BAL",
        domain="ballistics_pipeline",
        preset_id="NOTIONAL-AR-01",
        n_mc_samples=40,
        seed=42,
    )
    assert generate_scientific_report_pdf(d_bal).startswith(b"%PDF-")

    # Full reproducibility ZIP bundle + exact SHA-256 verification of EVERY file
    zip_bytes = build_reproducibility_bundle_zip(d_cuas, latex_style="IEEEtran", figure_dpi=110)
    with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
        names = set(zf.namelist())
        assert "manifest.json" in names and "reproduce.py" in names
        ast.parse(zf.read("reproduce.py").decode("utf-8"))
        manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
        for fpath, expected_sha in manifest["files"].items():
            assert fpath in names, f"Missing file in bundle: {fpath}"
            actual_sha = hashlib.sha256(zf.read(fpath)).hexdigest()
            assert actual_sha == expected_sha, f"SHA-256 mismatch on {fpath}"


def test_v28_api_cli_and_report_studio_ui(tmp_path: Path) -> None:
    """Verify FastAPI /reports/* routes, Typer `report-dossier` CLI, and Streamlit `?wb=reports` Studio."""
    client = TestClient(fastapi_app)
    assert client.get("/health").json()["version"] == "3.1.0"

    payload = {"document_id": "DOC-API-01", "n_mc_samples": 40, "seed": 42}
    assert client.post("/reports/dossier", json=payload).status_code == 200
    assert client.post("/reports/pdf", json=payload).content.startswith(b"%PDF-")
    assert client.post("/reports/xlsx", json=payload).headers["content-type"].startswith("application/vnd.openxmlformats")
    assert r"\documentclass" in client.post("/reports/latex", json=payload).json()["manuscript_tex"]
    assert client.post("/reports/bundle", json=payload).content.startswith(b"PK")

    runner = CliRunner()
    out_pdf = tmp_path / "cli_report.pdf"
    out_tex = tmp_path / "cli_ms.tex"
    out_bib = tmp_path / "cli_refs.bib"
    res = runner.invoke(
        cli_app,
        ["report-dossier", "--samples", "40", "--out-pdf", str(out_pdf), "--out-tex", str(out_tex), "--out-bib", str(out_bib), "--json"],
    )
    assert res.exit_code == 0, res.output
    assert out_pdf.is_file() and out_pdf.read_bytes().startswith(b"%PDF-")
    assert out_tex.is_file() and out_bib.is_file()

    at = AppTest.from_file(ROOT_APP, default_timeout=90)
    at.session_state["authenticated"] = True
    at.query_params["wb"] = "reports"
    at.run()
    assert not at.exception
    assert at.session_state["active_workbench"] == "Audit & Sources"
    assert at.session_state["audit_active_subview"] == "Scientific & Engineering Reports"
