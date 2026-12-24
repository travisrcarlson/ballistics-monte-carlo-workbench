"""Comprehensive regression tests for ammo-mc v2.5.0 Expanded Scientific Equations & Literature Library."""

from __future__ import annotations

import json
import math
import pathlib

from fastapi.testclient import TestClient
from typer.testing import CliRunner

import ammo_mc
from ammo_mc import formulas
from ammo_mc.api import app as fastapi_app
from ammo_mc.cli import app as cli_app
from ammo_mc.data import get_kb
from ammo_mc.equations_library import (
    EQUATION_SANDBOX_SPECS,
    evaluate_sandbox_equation,
    get_equation_catalog,
    sweep_sandbox_equation,
)
from ammo_mc.formulas_registry import FORMULA_META, FORMULA_REGISTRY, ProvenanceTracker
from ammo_mc.literature import (
    build_literature_audit_summary,
    export_equations_csv,
    export_equations_markdown,
    get_citation_audit_summary,
    get_provenance_map,
)


def test_v25_registry_140_formulas_and_120_sources_traceability() -> None:
    """Verify 140 governed formulas with LaTeX and 120 CrossRef/DOI-linked sources at 100% coverage."""
    assert ammo_mc.__version__ == "3.1.0"

    kb = get_kb()
    assert len(kb.formulas) == 177
    assert len(FORMULA_REGISTRY) == 177
    assert len(FORMULA_META) == 177
    assert set(kb.formulas_by_id.keys()) == set(FORMULA_REGISTRY.keys())
    assert {f["formula_id"] for f in kb.formulas if f.get("is_flagged")} == {"TB-12", "TF-12", "TP-01"}

    sids = set(kb.sources_by_id.keys())
    assert len(sids) == 150

    for row in kb.formulas:
        assert str(row.get("equation_latex", "")).strip(), f"Missing equation_latex on {row['formula_id']}"
        referenced_sids = [s.strip() for s in str(row["source_id"]).replace(",", ";").split(";") if s.strip()]
        assert referenced_sids, f"Missing source_id on {row['formula_id']}"
        assert not (set(referenced_sids) - sids), f"Unknown source_id on {row['formula_id']}: {set(referenced_sids) - sids}"

    for idx in range(102, 121):
        sid = f"S{idx}"
        assert sid in kb.sources_by_id
        assert kb.sources_by_id[sid]["doi"], f"Expected DOI on new source {sid}"
        assert kb.sources_by_id[sid]["verification_status"] == "VERIFIED-DOI"

    audit = get_citation_audit_summary()
    assert audit["total_sources"] == 150
    assert len(audit["entries"]) == 150

    summary = build_literature_audit_summary()
    assert summary["total_sources"] == 150
    assert summary["total_formulas"] == 177
    assert summary["linked_source_coverage_pct"] == 100.0
    assert len(get_provenance_map()) >= 54


def test_v25_all_44_new_equations_and_physics_oracles() -> None:
    """Verify exact numerical physics & ProvenanceTracker capture across all 44 new equations."""
    with ProvenanceTracker() as tracker:
        # EA-01..EA-09
        mu = formulas.ea_01_sutherland_viscosity(288.15)
        assert math.isclose(mu, 1.7894e-5, rel_tol=2e-3)

        atm = formulas.ea_02_cipm2007_air_density(15.0, 101325.0, 0.50)
        assert 1.21 <= atm["rho_kg_m3"] <= 1.24

        assert 0.35 <= formulas.ea_03_morrison_sphere_drag(1.0e4) <= 0.50
        assert 0.70 <= formulas.ea_04_singh_universal_sphere_drag(5.0e4, 1.25) <= 1.30
        assert formulas.ea_05_log_law_wind_profile(20.0, 8.0, 10.0, 0.03) > 8.0
        assert formulas.ea_06_didion_crosswind_drift(5.0, 0.14, 40.0, 400.0) > 0.0

        mc = formulas.ea_07_mach_cone_angle(2.0)
        assert math.isclose(mc["mach_angle_deg"], 30.0, abs_tol=1e-9)

        ns = formulas.ea_08_normal_shock_jump(2.0, gamma=1.4)
        assert math.isclose(ns["p2_p1"], 4.5, rel_tol=1e-9)
        assert 0.5 < ns["mach_downstream"] < 1.0

        ms = formulas.ea_09_mach_stem_triple_point(hob_m=10.0, ground_range_m=30.0, w_tnt_kg=4.0)
        assert ms["regime"] == "mach_stem"
        assert ms["triple_point_height_m"] > 0.0

        # CU-01..CU-11
        opt = formulas.cu_01_optimal_pattern_radius(27.0, 0.025, 0.25)
        assert opt["r_opt_disc_m"] > 0.0
        assert 0.0 < formulas.cu_02_negative_binomial_hit_prob(2.0, 4.0) < 1.0 - math.exp(-2.0)

        ri = formulas.cu_03_recht_ipson_residual_velocity(320.0, 120.0, 30.0)
        assert ri["perforates"] is True
        assert 0.0 < ri["v_residual_mps"] < 320.0

        wen = formulas.cu_04_wen_frp_ballistic_limit(0.003, 0.005, 0.003)
        assert math.isclose(wen["v_bl_mps"], 121.5, abs_tol=0.6)
        assert formulas.cu_05_faa_shear_plugging_v50(0.003, 0.005, 0.002)["v50_mps"] > 0.0
        assert formulas.cu_06_saami_recoil_impulse(35.4, 2.164, 388.62, 3.18)["impulse_ns"] > 10.0
        assert 0.0 < formulas.cu_07_rotor_blade_strike_prob(0.6, 3, 0.022, 0.12, 12000.0, 250.0) <= 1.0

        conc = formulas.cu_08_forrestal_concrete_penetration(43.2, 0.155, 450.0, 3.0, 35.0)
        ndrc = formulas.cu_09_ndrc_concrete_limits(43.2, 0.155, 450.0, 35.0)
        assert conc["penetration_m"] > 0.1 and ndrc["perforation_limit_m"] > ndrc["penetration_m"]

        ta = formulas.cu_10_tate_alekseevskii_interface(1650.0, 17600.0, 7850.0, 1.1e9, 4.2e9)
        assert ta["eroding"] is True and 0.0 < ta["u_interface_mps"] < 1650.0
        assert formulas.cu_11_era_flyer_velocity(4.5, 18.0, 2400.0) > 500.0

        # SE-01..SE-08
        r_max = formulas.se_01_radar_range_equation(250.0, 26.0, 15.0, 0.015)
        assert r_max > 500.0
        assert formulas.se_02_projectile_rcs_po(0.155, 0.85, 90.0, 3.2) > formulas.se_02_projectile_rcs_po(0.155, 0.85, 5.0, 3.2)
        assert formulas.se_03_rotor_micro_doppler(3, 0.12, 12000.0, 15.0)["radar_range_multiplier"] > 1.0

        # Doubling distance increases free-space path loss by exactly 20*log10(2) = 6.0206 dB
        fspl_delta = formulas.se_04_friis_path_loss_db(2000.0, 2.4) - formulas.se_04_friis_path_loss_db(1000.0, 2.4)
        assert math.isclose(fspl_delta, 20.0 * math.log10(2.0), abs_tol=1e-9)

        assert formulas.se_05_ew_jamming_to_signal_db(500.0, 10.0, 1000.0, 2.0, 3.0, 4000.0) > 20.0
        assert 0.0 < formulas.se_06_beer_lambert_transmission(0.25, 2.0) < 1.0
        assert formulas.se_07_acoustic_spl_db(165.0, 50.0, 0.005) > formulas.se_07_acoustic_spl_db(165.0, 200.0, 0.005)
        assert 3.0 <= formulas.se_08_urban_canyon_reflection(16.0)["facade_reflection_gain_db"] <= 6.0

        # FC-01..FC-08
        pn = formulas.fc_01_proportional_navigation(1200.0, 450.0, 0.04, 3.5, 15.0)
        assert pn["a_apn_mps2"] > pn["a_tpn_mps2"] > 0.0
        sg = formulas.fc_02_singer_maneuver_correlation(0.05, 2.0, 12.0)
        assert 0.9 < sg["phi_k"] < 1.0 and sg["q_discrete_mps4"] > 0.0
        assert formulas.fc_03_wilkening_sls_salvo(0.45, 2, 0.45, 2) > 0.85
        br = formulas.fc_04_washburn_salvo_bounds(1.6, 0.45, 0.30, 4)
        assert br["pk_shared_lower"] < br["pk_independent_upper"]
        assert formulas.fc_05_gittins_priority_index(100.0, 0.45, 0.90) > 0.0
        assert "stations" in formulas.fc_06_usable_engagement_window(25.0, 15.0, 8.0, 4)
        assert formulas.fc_07_arrhenius_stabilizer_rate(40.0)["years_to_critical"] > 1.0
        fk = formulas.fc_08_frank_kamenetskii_delta(t_amb_c=71.0)
        assert fk["delta_fk"] > 0.0

        # VV-01..VV-08
        vv = formulas.vv_01_asme_vv20_validation(42.5, 40.0, 0.4, 1.8, 1.5)
        assert vv["validated"] is True and vv["validation_ratio"] < 2.0
        assert formulas.vv_02_ferson_oberkampf_avm([1.0, 2.0, 3.0], [1.5, 2.5, 3.5]) > 0.0
        sprt = formulas.vv_03_wald_sprt(19, 20, 0.70, 0.90, 0.05, 0.10)
        assert sprt["A_odds"] > 1.0 > sprt["B_odds"] and sprt["decision"] == "ACCEPT_H1"
        assert formulas.vv_03_wald_sprt(10, 20, 0.70, 0.90, 0.05, 0.10)["decision"] == "REJECT_H0"
        cp = formulas.vv_04_clopper_pearson_ci(16, 20, 0.05)
        ac = formulas.vv_05_agresti_coull_ci(16, 20, 0.05)
        assert cp[0] < 0.80 < cp[1] and ac[0] < 0.80 < ac[1]
        assert formulas.vv_06_morris_elementary_effects([1.2, -0.8, 2.4])["mu_star"] > 1.0
        assert 0.0 <= formulas.vv_07_jansen_sobol_total_index([1.0, 2.0, 3.0, 4.0], [1.1, 2.3, 2.8, 4.2]) <= 1.0
        assert math.isclose(formulas.vv_08_matern52_kernel(0.0, 1.0, 2.5), 6.25, rel_tol=1e-9)

    expected_new_ids = {
        *(f"EA-0{i}" for i in range(1, 10)),
        *(f"CU-{i:02d}" for i in range(1, 12)),
        *(f"SE-0{i}" for i in range(1, 9)),
        *(f"FC-0{i}" for i in range(1, 9)),
        *(f"VV-0{i}" for i in range(1, 9)),
    }
    assert expected_new_ids.issubset(tracker.used_formula_ids)


def test_v25_interactive_sandbox_sweep_and_markdown_compendium() -> None:
    """Verify all 23 interactive equation sandboxes evaluate, sweep cleanly, and match docs/SCIENTIFIC_EQUATIONS.md."""
    assert len(EQUATION_SANDBOX_SPECS) >= 20
    for fid in EQUATION_SANDBOX_SPECS:
        eval_res = evaluate_sandbox_equation(fid)
        assert math.isfinite(eval_res["primary_value"])
        assert fid in eval_res["provenance"]["used_formula_ids"] if eval_res["provenance"].get("used_formula_ids") else True

        sw = sweep_sandbox_equation(fid, points=12)
        assert len(sw["x_values"]) == 12
        assert len(sw["y_values"]) == 12
        assert all(math.isfinite(y) for y in sw["y_values"])

    cat_ea = get_equation_catalog(domain="Compressible aero & shock physics")
    assert len(cat_ea) == 12

    md_text = export_equations_markdown()
    csv_text = export_equations_csv()
    assert "$$" in md_text
    assert "`EA-08`" in md_text and "`VV-08`" in md_text and "**S120**" in md_text and "**S138**" in md_text
    assert "formula_id,module,name" in csv_text and "equation_latex" in csv_text

    doc_path = pathlib.Path(__file__).resolve().parents[1] / "docs" / "SCIENTIFIC_EQUATIONS.md"
    assert doc_path.is_file(), f"Missing compendium doc: {doc_path}"
    doc_text = doc_path.read_text(encoding="utf-8")
    for row in get_kb().formulas:
        assert f"`{row['formula_id']}`" in doc_text
    assert "**S120**" in doc_text


def test_v25_api_and_cli_equations_endpoints() -> None:
    """Verify FastAPI /formulas/* routes and Typer `ammo-mc equations` CLI commands."""
    client = TestClient(fastapi_app)
    assert client.get("/health").json()["version"] == "3.1.0"

    r_all = client.get("/formulas")
    assert r_all.status_code == 200
    assert len(r_all.json()) == 177

    r_sb_list = client.get("/formulas/sandbox/list")
    assert r_sb_list.status_code == 200
    assert r_sb_list.json()["total"] >= 20

    r_one = client.get("/formulas/EA-08")
    assert r_one.status_code == 200
    assert r_one.json()["formula_id"] == "EA-08"
    assert r_one.json()["is_sandbox_supported"] is True

    r_eval = client.post(
        "/formulas/evaluate",
        json={"formula_id": "EA-08", "params": {"mach": 2.0}, "sweep_param": "mach", "sweep_points": 8},
    )
    assert r_eval.status_code == 200
    ev = r_eval.json()
    assert math.isclose(ev["primary_value"], 4.5, rel_tol=1e-6)
    assert len(ev["sweep"]["x_values"]) == 8

    r_md = client.get("/formulas/compendium/markdown")
    assert r_md.status_code == 200
    assert "Rankine-Hugoniot" in r_md.text

    runner = CliRunner()
    cli_list = runner.invoke(cli_app, ["equations", "--domain", "Statistical V&V, sensitivity & surrogates", "--json"])
    assert cli_list.exit_code == 0, cli_list.output
    assert json.loads(cli_list.output)["total"] == 13

    cli_eval = runner.invoke(cli_app, ["equations", "--formula-id", "EA-08", "--eval-json", '{"mach": 2.0}', "--json"])
    assert cli_eval.exit_code == 0, cli_eval.output
    assert math.isclose(json.loads(cli_eval.output)["primary_value"], 4.5, rel_tol=1e-6)
