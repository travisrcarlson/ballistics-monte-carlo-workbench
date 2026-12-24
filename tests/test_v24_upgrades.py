"""Comprehensive regression tests for ammo-mc v2.4.0 upgrades."""

from __future__ import annotations

import json
import pathlib

from fastapi.testclient import TestClient
import numpy as np
from typer.testing import CliRunner

import ammo_mc
from ammo_mc.api import app as fastapi_app
from ammo_mc.cli import app as cli_app
from ammo_mc.cuas_mission import simulate_cuas_kill_chain_mc
from ammo_mc.cuas_raid import simulate_unified_tactical_raid_mc
from ammo_mc.cuas_safety_envelope import (
    evaluate_cuas_collateral_safety_envelope,
    evaluate_urban_canyon_facades,
)
from ammo_mc.physics_explainer import (
    EXPLAINER_MODES,
    build_explainer_plotly_figures,
    export_explainer_gif,
    export_explainer_html,
    run_physics_explainer,
)
from ammo_mc.small_arms import compute_rotor_micro_doppler_signature


def test_v24_explainer_modes_webm_and_showcase_gifs() -> None:
    """Verify transonic_shock & mach_stem explainers, WebM HTML5 capture, and README GIFs."""
    assert ammo_mc.__version__ == "3.1.0"
    assert set(EXPLAINER_MODES) == {
        "eotvos",
        "coriolis",
        "magnus",
        "cuas_lead",
        "transonic_shock",
        "mach_stem",
        "6dof_epicyclic",
        "drone_intercept_killchain",
    }

    shock = run_physics_explainer("transonic_shock", re=10_000.0, mach_max=2.6)
    assert shock["metrics"]["transonic_drag_jump_pct"] > 50.0
    assert 15.0 < shock["metrics"]["mach_cone_deg_at_max"] < 35.0
    shock_figs = build_explainer_plotly_figures(shock)
    assert len(shock_figs["main_3d"].data) >= 3
    assert len(shock_figs["inset_2d"].data) >= 3

    mach = run_physics_explainer("mach_stem", w_tnt_kg=25.0, hob_m=8.0, max_range_m=65.0)
    assert mach["metrics"]["peak_amplification_ratio"] > 1.1
    assert mach["metrics"]["mach_stem_onset_range_m"] < 65.0
    mach_figs = build_explainer_plotly_figures(mach)
    assert len(mach_figs["inset_2d"].data) >= 4

    html_out = export_explainer_html(mach, aspect="16:9")
    assert "captureStream" in html_out
    assert "MediaRecorder" in html_out
    assert "https://cdn" not in html_out.lower()

    gif_out = export_explainer_gif(shock, aspect="16:9", n_frames=8, fps=8, dpi=80)
    assert gif_out.startswith(b"GIF89a")

    root_dir = pathlib.Path(__file__).resolve().parents[1]
    for asset_name in ("eotvos_duel.gif", "cuas_lead_shotcloud.gif", "mach_stem_blast.gif"):
        p = root_dir / "docs" / "assets" / asset_name
        assert p.is_file(), f"Missing showcase GIF: {p}"
        raw = p.read_bytes()
        assert raw.startswith(b"GIF89a")
        assert 5_000 < len(raw) < 600_000


def test_v24_micro_doppler_urban_canyon_and_networked_c2() -> None:
    """Verify blade-pass micro-Doppler, urban canyon facade/backstop, and raid C2 lockouts."""
    sig_lo = compute_rotor_micro_doppler_signature(n_blades=2, rotor_radius_m=0.11, rpm=8000.0, radar_freq_ghz=15.0)
    sig_hi = compute_rotor_micro_doppler_signature(n_blades=3, rotor_radius_m=0.14, rpm=16000.0, radar_freq_ghz=15.0)
    assert sig_hi["blade_pass_freq_hz"] > sig_lo["blade_pass_freq_hz"]
    assert sig_hi["micro_doppler_bandwidth_hz"] > sig_lo["micro_doppler_bandwidth_hz"]
    assert sig_hi["radar_range_multiplier"] > 1.0

    kc_base = simulate_cuas_kill_chain_mc(enabled_sensors=("micro_doppler_radar",), n_trials=40, seed=42)
    kc_md = simulate_cuas_kill_chain_mc(
        enabled_sensors=("micro_doppler_radar",),
        n_trials=40,
        seed=42,
        use_micro_doppler_gain=True,
    )
    assert kc_md["micro_doppler_signature"] is not None
    assert kc_md["summary"]["fused_detection_range_m"] >= kc_base["summary"]["fused_detection_range_m"]

    uc_fac = evaluate_urban_canyon_facades(
        firing_azimuth_deg=0.0,
        firing_elevation_deg=25.0,
        muzzle_peak_1m_db=172.0,
        fallout_x_m=np.array([90.0, 140.0, 210.0, 130.0]),
        fallout_y_m=np.array([0.0, 2.0, -3.0, 15.0]),
        corridor_width_m=14.0,
    )
    assert 3.0 <= uc_fac["facade_reflection_gain_db"] <= 6.0
    assert uc_fac["arrested_pellets"] >= 1

    env_uc = evaluate_cuas_collateral_safety_envelope(
        environment_type="urban_canyon",
        firing_elevation_deg=25.0,
        corridor_width_m=14.0,
        n_sample_pellets=120,
        seed=42,
    )
    assert env_uc["urban_canyon_analysis"] is not None
    assert env_uc["urban_canyon_analysis"]["facade_reflection_gain_db"] >= 3.0

    raid = simulate_unified_tactical_raid_mc(
        n_drones=6,
        n_mc_trials=6,
        seed=42,
        c2_network_jitter_s=0.15,
        track_fusion_range_gain=1.15,
        friendly_sector_lockout_deg=18.0,
    )
    sm = raid["summary"]
    assert sm["c2_network_jitter_s"] == 0.15
    assert sm["track_fusion_range_gain"] == 1.15
    assert sm["friendly_sector_lockout_deg"] == 18.0
    assert sm["friendly_fire_lockouts_count"] >= 0


def test_v24_api_and_cli_endpoints() -> None:
    """Verify v2.4 FastAPI routes and Typer CLI subcommands."""
    client = TestClient(fastapi_app)
    assert client.get("/health").json()["version"] == "3.1.0"
    assert client.get("/physics/explainer/transonic_shock").status_code == 200
    assert client.get("/physics/explainer/mach_stem").status_code == 200

    md_r = client.get("/cuas/micro-doppler?n_blades=3&rpm=14000")
    assert md_r.status_code == 200
    assert md_r.json()["blade_pass_freq_hz"] == 700.0

    uc_r = client.post("/cuas/urban-canyon", json={"corridor_width_m": 16.0, "firing_elevation_deg": 28.0})
    assert uc_r.status_code == 200
    assert uc_r.json()["urban_canyon_analysis"]["facade_reflection_gain_db"] >= 3.0

    runner = CliRunner()
    for args in (
        ["explainer", "--mode", "mach_stem", "--json"],
        ["cuas", "micro-doppler", "--rpm", "12000", "--json"],
        ["cuas", "urban-canyon", "--width", "16", "--json"],
    ):
        res = runner.invoke(cli_app, args)
        assert res.exit_code == 0, res.output
        json.loads(res.stdout)
