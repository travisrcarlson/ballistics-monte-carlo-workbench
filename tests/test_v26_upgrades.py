"""Comprehensive regression tests for ammo-mc v2.7.0 upgrades."""

from __future__ import annotations

import json
import math
import pathlib

from fastapi.testclient import TestClient
import numpy as np
from typer.testing import CliRunner

import ammo_mc
from ammo_mc import formulas
from ammo_mc.api import app as fastapi_app
from ammo_mc.cli import app as cli_app
from ammo_mc.cuas_safety_envelope import (
    evaluate_acoustic_ray_refraction,
    evaluate_cuas_collateral_safety_envelope,
)
from ammo_mc.equations_library import (
    EQUATION_SANDBOX_SPECS,
    evaluate_sandbox_equation,
    sweep_sandbox_equation_2d,
)
from ammo_mc.literature import export_equations_markdown
from ammo_mc.physics_explainer import (
    EXPLAINER_MODES,
    build_explainer_plotly_figures,
    export_explainer_gif,
    export_explainer_html,
    run_physics_explainer,
)
from ammo_mc.site_builder import build_static_docs_site
from ammo_mc.six_dof import _compute_6dof_derivatives, _deriv_scalar_impl, get_6dof_backend_info


def test_v26_56_sandboxes_2d_sweeps_and_new_gas_acoustics() -> None:
    """Verify all 56 sandboxes evaluate, 2D contour sweeps work, and EA-10/EA-11/SE-09 match theory."""
    assert ammo_mc.__version__ == "2.7.0"
    assert len(EQUATION_SANDBOX_SPECS) >= 52

    for fid in EQUATION_SANDBOX_SPECS:
        ev = evaluate_sandbox_equation(fid)
        assert math.isfinite(ev["primary_value"]), f"Non-finite result for {fid}"

    # 2D trade surface checks
    for fid in ("EA-04", "EA-10", "CU-08", "SE-01", "SE-09"):
        surf = sweep_sandbox_equation_2d(fid, nx=6, ny=6)
        assert len(surf["x_values"]) == 6
        assert len(surf["y_values"]) == 6
        assert len(surf["z_matrix"]) == 6
        assert all(math.isfinite(val) for row in surf["z_matrix"] for val in row)

    # EA-10 oblique shock theta-beta-M
    sh = formulas.ea_10_oblique_shock_theta_beta_m(mach=2.5, wedge_deg=12.0, gamma=1.4)
    mu_deg = math.degrees(math.asin(1.0 / 2.5))
    assert sh["attached"] is True
    assert mu_deg < sh["beta_deg"] < 65.0
    assert sh["p2_p1"] > 1.8

    sh_det = formulas.ea_10_oblique_shock_theta_beta_m(mach=2.5, wedge_deg=40.0, gamma=1.4)
    assert sh_det["attached"] is False
    assert sh_det["beta_deg"] == 90.0

    # EA-11 Prandtl-Meyer expansion
    pm = formulas.ea_11_prandtl_meyer_expansion(mach=2.0, turn_deg=10.0, gamma=1.4)
    assert math.isclose(pm["nu1_deg"], 26.3798, abs_tol=0.05)
    assert pm["mach_downstream"] > 2.0
    assert pm["p2_p1"] < 1.0

    # SE-09 atmospheric acoustic ray refraction & safety envelope wiring
    inv = evaluate_acoustic_ray_refraction(range_m=300.0, source_height_m=2.0, temp_grad_c_per_100m=2.0)
    assert inv["regime"] == "downward_ducting"
    assert inv["spl_refraction_delta_db"] > 0.0

    lap = evaluate_acoustic_ray_refraction(range_m=800.0, source_height_m=2.0, temp_grad_c_per_100m=-1.5)
    assert lap["regime"] == "upward_shadow"
    assert lap["shadow_onset_range_m"] is not None and lap["shadow_onset_range_m"] > 0.0
    assert lap["spl_refraction_delta_db"] < 0.0

    env = evaluate_cuas_collateral_safety_envelope(n_sample_pellets=60, seed=42, temp_lapse_c_per_100m=1.5)
    assert env["acoustic_refraction"]["regime"] == "downward_ducting"


def test_v26_6dof_fast_parity_epicyclic_explainer_and_gif() -> None:
    """Verify fast scalar/Numba 6-DoF parity, 6dof_epicyclic explainer, HTML5 & showcase GIF."""
    info = get_6dof_backend_info()
    assert info["backend"] in ("numba_jit", "scalar_python_fast")

    st = np.array([10.0, 2.0, 50.0, 600.0, 10.0, 150.0, 0.99, 0.02, -0.1, 0.03, 1600.0, 0.8, -0.5])
    area = 0.25 * math.pi * (0.155 ** 2)
    prms = dict(
        calibre_m=0.155, mass_kg=43.5, area=area, ix=0.145, it=1.35,
        cd0=0.22, cd_alpha2=3.5, cl_alpha=2.4, cm_alpha=4.2, cm_q=-14.0,
        c_lp=-0.025, c_yp_alpha=-0.65, c_np_alpha=0.85,
        omega_earth_vec=np.array([5e-5, 0.0, 5e-5]),
    )
    d_ref = _compute_6dof_derivatives(st, prms)
    d_fast = np.array(_deriv_scalar_impl(
        *st.tolist(), 0.155, 43.5, area, 0.145, 1.35,
        0.22, 3.5, 2.4, 4.2, -14.0, -0.025, -0.65, 0.85,
        5e-5, 0.0, 5e-5,
    ))
    assert float(np.max(np.abs(d_ref - d_fast))) < 1e-10

    assert "6dof_epicyclic" in EXPLAINER_MODES
    ep = run_physics_explainer("6dof_epicyclic", max_t_s=4.0)
    assert ep["metrics"]["stable_muzzle_sg"] > 1.3
    assert ep["metrics"]["unstable_muzzle_sg"] < 1.0
    assert ep["metrics"]["unstable_max_aoa_deg"] > ep["metrics"]["stable_max_aoa_deg"]
    figs = build_explainer_plotly_figures(ep)
    assert len(figs["inset_2d"].data) == 2

    html_out = export_explainer_html(ep, aspect="16:9")
    assert "MediaRecorder" in html_out
    gif_bytes = export_explainer_gif(ep, aspect="16:9", n_frames=6, fps=8, dpi=70)
    assert gif_bytes.startswith(b"GIF89a")

    root = pathlib.Path(__file__).resolve().parents[1]
    gif_path = root / "docs" / "assets" / "epicyclic_6dof.gif"
    assert gif_path.is_file()
    raw = gif_path.read_bytes()
    assert raw.startswith(b"GIF89a") and 5_000 < len(raw) < 600_000


def test_v26_static_portal_packaging_api_cli_and_compendium_freshness(tmp_path: pathlib.Path) -> None:
    """Verify static scientific portal build, Docker/Pages files, compendium freshness, API & CLI."""
    root = pathlib.Path(__file__).resolve().parents[1]
    got_md = (root / "docs" / "SCIENTIFIC_EQUATIONS.md").read_text(encoding="utf-8").replace("\r\n", "\n")
    exp_md = export_equations_markdown().replace("\r\n", "\n")
    assert got_md == exp_md, "docs/SCIENTIFIC_EQUATIONS.md is out of sync with formulas.json / sources.json"

    for rel in ("Dockerfile", "docker-compose.yml", ".dockerignore", ".github/workflows/pages.yml"):
        assert (root / rel).is_file(), f"Missing packaging file: {rel}"

    docker_txt = (root / "docker-compose.yml").read_text(encoding="utf-8")
    assert "8501:8501" in docker_txt and "8000:8000" in docker_txt

    manifest = build_static_docs_site(tmp_path / "site", fast_vv=True, include_explainers=True)
    assert manifest["equations_count"] == 148
    assert manifest["sources_count"] == 120
    for expected in (
        "index.html",
        "equations.html",
        "literature.html",
        "explainers.html",
        "vv_certificate.html",
        "SCIENTIFIC_EQUATIONS.md",
        "ammo_mc_references.bib",
        "explainer_6dof_epicyclic.html",
    ):
        assert (tmp_path / "site" / expected).is_file(), f"Missing generated site file: {expected}"

    client = TestClient(fastapi_app)
    assert client.get("/health").json()["version"] == "2.7.0"

    r_eval = client.post(
        "/formulas/evaluate",
        json={"formula_id": "EA-10", "params": {"mach": 2.5, "wedge_deg": 12.0}, "sweep_param": "mach", "sweep_param_y": "wedge_deg", "sweep_points": 6, "sweep_ny": 6},
    )
    assert r_eval.status_code == 200
    assert len(r_eval.json()["surface_2d"]["z_matrix"]) == 6

    r_ref = client.get("/cuas/acoustic-refraction?range_m=300&temp_grad_c_per_100m=2.0")
    assert r_ref.status_code == 200 and r_ref.json()["regime"] == "downward_ducting"
    assert client.get("/physics/explainer/6dof_epicyclic").status_code == 200

    runner = CliRunner()
    cli_2d = runner.invoke(cli_app, ["equations", "--formula-id", "EA-10", "--sweep-2d", "mach,wedge_deg", "--json"])
    assert cli_2d.exit_code == 0, cli_2d.output
    assert len(json.loads(cli_2d.output)["surface_2d"]["z_matrix"]) == 12

    cli_site = runner.invoke(cli_app, ["build-site", "--out-dir", str(tmp_path / "cli_site"), "--fast", "--no-explainers", "--json"])
    assert cli_site.exit_code == 0, cli_site.output
    assert json.loads(cli_site.output)["equations_count"] == 148
