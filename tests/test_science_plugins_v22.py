"""Regression tests for v2.2.0 Scientific Literature Plugin upgrades (Tracks 1, 2, 3)."""

from __future__ import annotations

import json

from fastapi.testclient import TestClient
from typer.testing import CliRunner

from ammo_mc.api import app as fastapi_app
from ammo_mc.cli import app as cli_app
from ammo_mc.cuas_rigor import get_curated_empirical_priors, run_workbook_validation_cases
from ammo_mc.data import get_kb
from ammo_mc.literature import (
    build_literature_audit_summary,
    get_citation_audit_summary,
    get_flagged_formula_resolutions,
)
from ammo_mc.validation import (
    generate_vv_certificate_html,
    generate_vv_certificate_markdown,
    run_extended_vv_benchmarks,
)


def test_track1_citation_audit_and_source_metadata_fixes() -> None:
    """Verify full 101-source CrossRef/OpenAlex audit & S08/S82/S96 metadata repairs."""
    summary = get_citation_audit_summary()
    assert summary["total_sources"] == 150
    assert len(summary["entries"]) == 150
    assert summary["fulltext_pdfs_retrieved"] >= 7
    assert summary["metadata_status_counts"].get("CORRECT", 0) >= 30
    assert set(summary["metadata_fixes_applied"]) == {"S08", "S82", "S96"}

    kb = get_kb()
    assert kb.sources_by_id["S08"]["doi"] == "10.25103/jestr.072.16"
    assert "Jie Wang" in kb.sources_by_id["S08"]["authors"]
    assert kb.sources_by_id["S82"]["doi"] == "10.2514/3.50387"
    assert kb.sources_by_id["S96"]["year"] == 2000
    assert kb.sources_by_id["S96"]["doi"] == "10.1080/08929880008426475"

    lit_summary = build_literature_audit_summary()
    assert lit_summary["total_sources"] == 150
    assert lit_summary["citation_audit"]["total_sources"] == 150
    assert lit_summary["flagged_resolutions_count"] == 3
    assert lit_summary["curated_empirical_priors_count"] >= 25


def test_track2_curated_empirical_priors_provenance() -> None:
    """Verify paper-grounded curated priors span all 4 domains with full provenance."""
    priors = get_curated_empirical_priors()
    assert len(priors) >= 15
    assert len(priors) == 25

    expected_domains = {
        "uas_rcs_sensor",
        "sphere_drag",
        "v50_cfrp",
        "cuas_ballistics_dispersion",
    }
    observed_domains = {p["domain"] for p in priors}
    assert expected_domains.issubset(observed_domains)

    for rec in priors:
        assert str(rec.get("paper_url", "")).startswith("https://")
        assert int(rec.get("page_number", 0)) >= 1
        assert len(str(rec.get("verbatim_quote", "")).strip()) >= 5
        assert rec.get("citation_short")

    v50 = get_curated_empirical_priors(domain="v50_cfrp")
    assert len(v50) >= 4
    assert all(r["domain"] == "v50_cfrp" for r in v50)

    wb_vv = run_workbook_validation_cases(tier="fast")
    assert wb_vv["summary"]["curated_empirical_priors_count"] == 25
    assert len(wb_vv["curated_empirical_priors"]) == 25


def test_track3_flagged_formula_resolutions_and_certificate() -> None:
    """Verify TB-12/TF-12/TP-01 retain is_flagged=True while carrying verified resolutions."""
    kb = get_kb()
    for fid in ("TB-12", "TF-12", "TP-01"):
        assert kb.formulas_by_id[fid]["is_flagged"] is True

    res_payload = get_flagged_formula_resolutions()
    resolutions = res_payload["resolutions"]
    assert {r["formula_id"] for r in resolutions} == {"TB-12", "TF-12", "TP-01"}
    for item in resolutions:
        assert item["resolution_status"]
        assert item["primary_source_url"].startswith("http")
        assert item["unit_verification"]
        assert item["code_vs_source_finding"]

    report = run_extended_vv_benchmarks(seed=42, n_mc_v08=2_000)
    md_cert = generate_vv_certificate_markdown(report)
    html_cert = generate_vv_certificate_html(report)
    for token in ("CrossRef / OpenAlex", "TB-12", "TF-12", "TP-01", "UNIT_CONVENTION_CONFIRMED"):
        assert token in md_cert
        assert token in html_cert


def test_v22_cli_and_api_endpoints() -> None:
    """Verify FastAPI endpoints and Typer CLI commands expose curated priors & audits."""
    runner = CliRunner()
    res_priors = runner.invoke(cli_app, ["cuas", "curated-priors", "--domain", "sphere_drag", "--json"])
    assert res_priors.exit_code == 0, res_priors.output
    priors_json = json.loads(res_priors.output)
    assert priors_json["total"] == 4
    assert all(r["domain"] == "sphere_drag" for r in priors_json["records"])

    res_audit = runner.invoke(cli_app, ["literature-audit", "--json"])
    assert res_audit.exit_code == 0, res_audit.output
    audit_json = json.loads(res_audit.output)
    assert audit_json["citation_audit"]["total_sources"] == 150
    assert len(audit_json["flagged_resolutions"]["resolutions"]) == 3

    client = TestClient(fastapi_app)
    r1 = client.get("/cuas/curated-priors?domain=cuas_ballistics_dispersion")
    assert r1.status_code == 200
    assert r1.json()["total"] == 4

    r2 = client.get("/literature/citation-audit")
    assert r2.status_code == 200
    assert r2.json()["total_sources"] == 150

    r3 = client.get("/literature/flagged-resolutions")
    assert r3.status_code == 200
    assert len(r3.json()["resolutions"]) == 3
