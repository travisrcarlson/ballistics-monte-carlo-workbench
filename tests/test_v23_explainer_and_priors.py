"""Comprehensive test suite for ammo-mc v2.3.0 Visual Explainer Studio & Paper-Grounded Solver Priors."""

from __future__ import annotations

import json
import math

from fastapi.testclient import TestClient
from typer.testing import CliRunner

import ammo_mc
from ammo_mc.aero_sphere import (
    compare_sphere_drag_models,
    sphere_drag_singh_2020,
    sphere_drag_singh_2020_array,
)
from ammo_mc.api import app as fastapi_app
from ammo_mc.briefing_export import generate_executive_briefing_pdf, generate_executive_briefing_pptx
from ammo_mc.cli import app as cli_app
from ammo_mc.cuas_ballistics_v2 import integrate_pellet_trajectory_rk4
from ammo_mc.cuas_calibration_twin import (
    build_literature_informed_twin,
    get_literature_twin_prior_presets,
)
from ammo_mc.cuas_mission import (
    apply_paper_grounded_sensor_preset,
    get_paper_grounded_sensor_presets,
    simulate_cuas_kill_chain_mc,
)
from ammo_mc.physics_explainer import (
    EXPLAINER_MODES,
    build_explainer_plotly_figures,
    export_explainer_gif,
    export_explainer_html,
    run_physics_explainer,
)
from ammo_mc.validation import run_extended_vv_benchmarks


def test_singh_2020_sphere_drag_and_rk4_wiring() -> None:
    """Verify Singh et al. (2020) generalized Cd correlation, vectorized array, and RK4 integration."""
    assert ammo_mc.__version__ == "2.5.0"

    cd_sup = sphere_drag_singh_2020(1000.0, 2.0)
    assert math.isclose(cd_sup, 1.1006, abs_tol=2e-3)

    # Transonic continuity around M=1 & Stokes low-Re creeping limit
    cd_m099 = sphere_drag_singh_2020(1000.0, 0.99)
    cd_m101 = sphere_drag_singh_2020(1000.0, 1.01)
    assert abs(cd_m101 - cd_m099) < 0.03
    cd_stokes = sphere_drag_singh_2020(0.1, 1e-5)
    assert 210.0 <= cd_stokes <= 275.0

    arr = sphere_drag_singh_2020_array([1000.0, 5000.0], [0.5, 2.0])
    assert arr.shape == (2,)
    assert abs(float(arr[1]) - sphere_drag_singh_2020(5000.0, 2.0)) < 1e-12

    cmp_cd = compare_sphere_drag_models(re=10_000.0)
    assert len(cmp_cd["rows"]) == 10
    assert cmp_cd["paper_reference"]["global_l2_error"]["singh_2020"] == 7.6

    rk = integrate_pellet_trajectory_rk4(
        v0_mps=370.0,
        diam_mm=6.09,
        density_kg_m3=11200.0,
        range_m=50.0,
        drag_law="singh_2020",
        pellet_mass_g=1.32,
    )
    assert 0.14 <= rk["tof_s"] <= 0.18
    assert 200.0 <= rk["v_retained_mps"] <= 340.0


def test_paper_grounded_sensor_presets_and_informed_twin() -> None:
    """Verify v2.2 empirical priors wire cleanly into Stage 3 sensors and Stage 4 Digital Twin."""
    s_presets = get_paper_grounded_sensor_presets()
    assert {
        "semkin_2019_dji_p4_pro_15ghz",
        "semkin_2019_trimble_zx5_25ghz",
        "farlik_2019_tarot_f650_multispectral",
        "svanstrom_2020_fused_ir_eo_audio",
    }.issubset(s_presets.keys())

    applied = apply_paper_grounded_sensor_preset("semkin_2019_dji_p4_pro_15ghz")
    assert math.isclose(applied["effective_rcs_dbsm"], -15.03, abs_tol=1e-6)
    assert len(applied["evidence_records"]) == 2

    kc = simulate_cuas_kill_chain_mc(
        n_trials=40,
        seed=42,
        paper_sensor_preset="farlik_2019_tarot_f650_multispectral",
    )
    assert kc["summary"]["presented_area_cm2"] == 355.0

    t_presets = get_literature_twin_prior_presets()
    assert len(t_presets) == 3
    twin = build_literature_informed_twin("balla_2026_buckshot_micro_uav")
    assert twin["prior_preset"] == "balla_2026_buckshot_micro_uav"
    assert twin["spread_factor"] > 1.0
    assert twin["prior_record_ids"] == ["EP-22", "EP-23", "EP-24", "EP-25"]


def test_physics_explainers_plotly_html_and_gif_exporters() -> None:
    """Verify all 4 visual physics explainers, Plotly figures, offline HTML5, and GIF output."""
    eot = run_physics_explainer("eotvos", latitude_deg=45.0, visual_exaggeration=12.0)
    assert eot["metrics"]["east_minus_west_range_m"] > 0.0
    assert eot["metrics"]["east_minus_west_apex_m"] > 0.0

    cor = run_physics_explainer("coriolis", latitude_deg=45.0, visual_exaggeration=12.0)
    assert cor["metrics"]["north_right_drift_m"] > 0.0
    assert cor["metrics"]["south_right_drift_m"] < 0.0

    mag_rh = run_physics_explainer("magnus", twist_direction="RH")
    mag_lh = run_physics_explainer("magnus", twist_direction="LH")
    assert mag_rh["metrics"]["spin_drift_terminal_m"] > 0.0
    assert mag_lh["metrics"]["spin_drift_terminal_m"] < 0.0

    cuas = run_physics_explainer("cuas_lead", drag_law="singh_2020")
    assert cuas["metrics"]["zero_lead_miss_m"] > 1.0
    assert cuas["metrics"]["lead_angle_deg"] > 1.0

    for m in EXPLAINER_MODES:
        res = run_physics_explainer(m)
        figs = build_explainer_plotly_figures(res)
        assert len(figs["main_3d"].data) >= 3
        assert len(figs["inset_2d"].data) >= 1

    html_9_16 = export_explainer_html(eot, aspect="9:16")
    assert "<!DOCTYPE html>" in html_9_16
    assert "requestAnimationFrame" in html_9_16
    assert "https://cdn" not in html_9_16.lower()

    gif_bytes = export_explainer_gif(eot, aspect="16:9", n_frames=8, fps=8)
    assert gif_bytes.startswith(b"GIF89a")
    assert len(gif_bytes) > 5_000


def test_v23_vv_benchmarks_briefings_api_and_cli() -> None:
    """Verify B-23..B-25 benchmarks, briefing provenance slide, REST API, and Typer CLI."""
    report = run_extended_vv_benchmarks(seed=42, n_mc_v08=2_000)
    assert report["summary"]["physics_total"] == 25
    assert report["summary"]["physics_passed"] == 25
    b_ids = {b["benchmark_id"] for b in report["physics_benchmarks"]}
    assert {"B-23", "B-24", "B-25"}.issubset(b_ids)

    pdf_b = generate_executive_briefing_pdf()
    pptx_b = generate_executive_briefing_pptx()
    assert pdf_b.startswith(b"%PDF")
    assert len(pptx_b) > 10_000

    client = TestClient(fastapi_app)
    assert client.get("/health").json()["version"] == "2.5.0"
    assert client.get("/aero/sphere-drag-compare?re=5000").status_code == 200
    pp = client.get("/cuas/paper-presets")
    assert pp.status_code == 200
    assert len(pp.json()["sensor_presets"]) == 4

    exp_json = client.get("/physics/explainer/eotvos")
    assert exp_json.status_code == 200
    assert exp_json.json()["metrics"]["east_minus_west_range_m"] > 0.0
    exp_html = client.get("/physics/explainer/cuas_lead?format=html&aspect=9:16")
    assert exp_html.status_code == 200 and "<!DOCTYPE html>" in exp_html.text
    exp_gif = client.get("/physics/explainer/magnus?format=gif")
    assert exp_gif.status_code == 200 and exp_gif.content.startswith(b"GIF89a")
    assert client.get("/physics/explainer/invalid_mode").status_code == 400

    runner = CliRunner()
    r_exp = runner.invoke(cli_app, ["explainer", "--mode", "eotvos", "--json"])
    assert r_exp.exit_code == 0, r_exp.output
    assert json.loads(r_exp.output)["mode"] == "eotvos"

    r_pri = runner.invoke(cli_app, ["cuas", "paper-priors", "--preset", "semkin_2019_dji_p4_pro_15ghz", "--twin-prior", "balla_2026_buckshot_micro_uav", "--json"])
    assert r_pri.exit_code == 0, r_pri.output
    p_out = json.loads(r_pri.output)
    assert p_out["applied_sensor_preset"]["effective_rcs_dbsm"] == -15.03
    assert p_out["initialized_twin"]["prior_preset"] == "balla_2026_buckshot_micro_uav"
