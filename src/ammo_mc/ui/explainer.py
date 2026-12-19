"""Interactive 'How It Works' Ballistics Visual Explainer & Storyboard Studio UI."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

from ammo_mc.aero_sphere import compare_sphere_drag_models
from ammo_mc.physics_explainer import (
    build_explainer_plotly_figures,
    export_explainer_gif,
    export_explainer_html,
    run_physics_explainer,
)
from ammo_mc.ui.common import _render_sidebar_header

_MODE_LABELS: dict[str, str] = {
    "eotvos": "🌍 Eötvös Effect (Firing East vs. West)",
    "coriolis": "🧭 Coriolis Effect (North vs. South Hemisphere)",
    "magnus": "🌀 Magnus & Gyroscopic Spin Drift (STANAG 4355)",
    "cuas_lead": "🛸 C-UAS Shot-Cloud, Lead Triangle & Oblique Ricochet",
    "transonic_shock": "🌊 Transonic Bow-Shock & Drag Wall (Singh 2020)",
    "mach_stem": "💥 Airburst Mach-Stem & Triple-Point Formation",
    "6dof_epicyclic": "🛰️ 6-DoF Epicyclic Nutation & Spin Stability",
    "drone_intercept_killchain": "🛡️ Drone Intercept & Dead-Drone Carry Cutoff",
}


@st.cache_data(ttl=600, show_spinner=False)
def _cached_explainer_run(mode: str, kwargs_items: tuple[tuple[str, object], ...]) -> dict[str, object]:
    """Cache deterministic explainer solver outputs across UI redraws."""
    return run_physics_explainer(mode, **dict(kwargs_items))


def tab_explainer() -> None:
    """Render the high-contrast Monochrome + Crimson-Red Physics Explainer Studio."""
    with st.sidebar:
        _render_sidebar_header(
            "🎬 How It Works (Visual Explainer)",
            "Isolate Earth rotation, Magnus spin drift & C-UAS intercept geometry straight from real solvers.",
        )
        mode = st.selectbox(
            "Physics Mechanism",
            list(_MODE_LABELS.keys()),
            format_func=lambda k: _MODE_LABELS[k],
            key="explainer_mode",
        )
        aspect = st.radio(
            "Export Aspect Ratio",
            ["16:9", "9:16"],
            horizontal=True,
            key="explainer_aspect",
        )

        kwargs: dict[str, object] = {}
        if mode in ("eotvos", "coriolis", "magnus"):
            preset_id = st.selectbox(
                "Projectile Preset",
                ["NOTIONAL-AR-01", "NOTIONAL-SA-01", "NOTIONAL-AR-02"],
                key="explainer_preset_id",
            )
            default_v0 = 850.0 if mode == "eotvos" else 827.0
            default_qe = 20.0 if mode == "eotvos" else 25.0
            v0_mps = st.slider("Muzzle Velocity (m/s)", 300.0, 1200.0, default_v0, 10.0, key="explainer_v0")
            elev_deg = st.slider("Elevation Angle (deg)", 5.0, 55.0, default_qe, 1.0, key="explainer_qe")
            lat_deg = st.slider("Launch Latitude (deg)", -75.0, 75.0, 45.0, 5.0, key="explainer_lat")
            exag = st.slider("Visual Exaggeration (Teaching Aid)", 1.0, 25.0, 15.0, 1.0, key="explainer_exag")
            kwargs.update(
                preset_id=preset_id,
                v0_mps=v0_mps,
                elev_deg=elev_deg,
                latitude_deg=lat_deg,
                visual_exaggeration=exag,
            )
            if mode == "coriolis":
                kwargs["az_deg"] = st.slider("Fire Azimuth (deg)", 0.0, 355.0, 0.0, 15.0, key="explainer_az")
            elif mode == "magnus":
                kwargs["twist_direction"] = st.radio("Rifling Twist Direction", ["RH", "LH"], horizontal=True, key="explainer_twist")
        elif mode == "transonic_shock":
            re_val = st.slider("Reynolds Number (Re)", 100, 100_000, 10_000, 500, key="explainer_shock_re")
            mach_max = st.slider("Peak Mach Number", 1.2, 4.0, 2.6, 0.1, key="explainer_shock_mmax")
            kwargs.update(re=float(re_val), mach_max=float(mach_max))
        elif mode == "mach_stem":
            w_tnt = st.slider("Charge Mass (kg TNT)", 1.0, 200.0, 25.0, 1.0, key="explainer_mach_w")
            hob_m = st.slider("Height of Burst (m)", 2.0, 25.0, 8.0, 0.5, key="explainer_mach_hob")
            kwargs.update(w_tnt_kg=float(w_tnt), hob_m=float(hob_m))
        elif mode == "6dof_epicyclic":
            s_twist = st.slider("Stable Twist (cal/turn)", 14.0, 28.0, 20.0, 1.0, key="explainer_6dof_st")
            u_twist = st.slider("Under-Spun Twist (cal/turn)", 32.0, 58.0, 42.0, 2.0, key="explainer_6dof_ut")
            kwargs.update(stable_twist_cal=float(s_twist), unstable_twist_cal=float(u_twist))
        elif mode == "drone_intercept_killchain":
            from ammo_mc.small_arms import get_drone_target_specs

            d_specs_ex = get_drone_target_specs()
            d_mod = st.selectbox("Threat Drone", list(d_specs_ex.keys()), format_func=lambda k: d_specs_ex[k]["name"], index=0, key="explainer_kc_drone")
            d_spd = st.slider("Approach Speed (m/s)", 12.0, 75.0, 32.0, 2.0, key="explainer_kc_spd")
            d_dive = st.slider("Dive Angle (deg)", 5.0, 70.0, 25.0, 5.0, key="explainer_kc_dive")
            d_rng = st.slider("Early Intercept Range (m)", 20.0, 120.0, 48.0, 4.0, key="explainer_kc_rng")
            kwargs.update(drone_model=d_mod, approach_speed_mps=float(d_spd), dive_angle_deg=float(d_dive), intercept_range_m=float(d_rng))
        else:
            ammo_preset = st.selectbox(
                "Shotgun Payload",
                ["12G_NO4_BUCK_C_UAS", "12G_TSS_NO2_C_UAS", "12G_T_SHOT_STEEL_C_UAS"],
                key="explainer_cuas_ammo",
            )
            choke = st.selectbox("Choke Constriction", ["Cylinder", "Improved Cylinder", "Modified", "Full"], index=2, key="explainer_cuas_choke")
            range_m = st.slider("Slant Range (m)", 15.0, 90.0, 45.0, 5.0, key="explainer_cuas_range")
            drone_spd = st.slider("Target Crossing Speed (m/s)", 5.0, 45.0, 20.0, 1.0, key="explainer_cuas_spd")
            obliq = st.slider("CFRP Obliquity Angle (deg)", 0.0, 65.0, 35.0, 5.0, key="explainer_cuas_obliq")
            drag_law = st.selectbox("Sphere Drag Model", ["singh_2020", "walsh_1976", "loth_2008"], key="explainer_drag_law")
            kwargs.update(
                ammo_preset=ammo_preset,
                choke=choke,
                range_m=range_m,
                drone_speed_mps=drone_spd,
                impact_obliquity_deg=obliq,
                drag_law=drag_law,
            )

    res = _cached_explainer_run(mode, tuple(sorted(kwargs.items())))
    figs = build_explainer_plotly_figures(res)

    st.header(f"🎬 {res['title']}")
    st.caption(
        f"{res['subtitle']}  —  Notice: numerical KPIs below report **exact 1x true solver physics**; "
        "3D arc offsets apply Visual Exaggeration solely so subtle effects are visible."
    )

    metrics = list(res["metrics"].items())
    k_cols = st.columns(min(5, max(1, len(metrics[:5]))))
    for col, (m_key, m_val) in zip(k_cols, metrics[:5]):
        col.metric(m_key.replace("_", " ").title(), str(m_val))

    c_left, c_right = st.columns([1.45, 1.0])
    with c_left:
        st.plotly_chart(figs["main_3d"], width="stretch")
    with c_right:
        st.plotly_chart(figs["inset_2d"], width="stretch")

    html_16_9 = export_explainer_html(res, aspect="16:9")
    html_9_16 = export_explainer_html(res, aspect="9:16")
    html_active = html_9_16 if aspect == "9:16" else html_16_9

    with st.expander("🎞️ Interactive HTML5 Animated Storyboard Player (Offline Zero-CDN)", expanded=True):
        components.html(html_active, height=920 if aspect == "9:16" else 670, scrolling=False)
        d1, d2, d3 = st.columns(3)
        with d1:
            st.download_button(
                "⬇️ Download 16:9 HTML5 Explainer",
                data=html_16_9,
                file_name=f"ammo_mc_explainer_{mode}_16x9.html",
                mime="text/html",
                width="stretch",
                key="explainer_dl_html_16_9",
            )
        with d2:
            st.download_button(
                "📱 Download 9:16 Vertical Reel HTML5",
                data=html_9_16,
                file_name=f"ammo_mc_explainer_{mode}_9x16.html",
                mime="text/html",
                width="stretch",
                key="explainer_dl_html_9_16",
            )
        with d3:
            if st.button("🎞️ Render Animated GIF", width="stretch", key="explainer_make_gif_btn"):
                st.session_state["_explainer_gif_bytes"] = export_explainer_gif(res, aspect=aspect, n_frames=20, fps=10)
                st.session_state["_explainer_gif_name"] = f"ammo_mc_explainer_{mode}_{aspect.replace(':', 'x')}.gif"
            if st.session_state.get("_explainer_gif_bytes"):
                st.download_button(
                    "⬇️ Save Rendered GIF",
                    data=st.session_state["_explainer_gif_bytes"],
                    file_name=st.session_state.get("_explainer_gif_name", f"ammo_mc_explainer_{mode}.gif"),
                    mime="image/gif",
                    width="stretch",
                    key="explainer_dl_gif",
                )

    with st.expander("🌬️ Singh et al. (2020) Universal Sphere Drag vs. Loth (2008) & Walsh (1976)", expanded=False):
        re_val = st.slider("Reynolds Number (Re)", 100, 100_000, 10_000, 500, key="explainer_cd_re")
        cmp_cd = compare_sphere_drag_models(re=float(re_val))
        fig_cd = go.Figure()
        for col_name, lbl, col_hex in (
            ("singh_2020", "Singh et al. (2020) arXiv:2012.04813 (L2=7.6)", "#EF4444"),
            ("loth_2008", "Loth (2008) Compressible (L2=12.1)", "#38BDF8"),
            ("walsh_1976", "Walsh (1976) NASA TN D-8120", "#F59E0B"),
            ("morrison_compressible", "Morrison (2013) + Bailey-Hiatt", "#94A3B8"),
        ):
            fig_cd.add_trace(
                go.Scatter(x=cmp_cd["mach"], y=cmp_cd[col_name], mode="lines+markers", name=lbl, line=dict(color=col_hex, width=2.5))
            )
        fig_cd.update_layout(
            title=f"Sphere Drag Coefficient Cd(M) at Re = {int(re_val):,}",
            xaxis_title="Mach Number",
            yaxis_title="Drag Coefficient Cd",
            paper_bgcolor="#0B0F17",
            plot_bgcolor="#0B0F17",
            font=dict(color="#F8FAFC"),
            height=360,
        )
        st.plotly_chart(fig_cd, width="stretch")
        st.dataframe(pd.DataFrame(cmp_cd["rows"]), width="stretch", hide_index=True)
