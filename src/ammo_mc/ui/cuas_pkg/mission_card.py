"""1-Screen Drone Defense Mission Card & 7-Effector Physics Comparison UI."""

from __future__ import annotations

import json
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ammo_mc.small_arms import get_drone_target_specs
from ammo_mc.ui.common import _cached_drone_mission_card

_PALETTE = ("#EF4444", "#38BDF8", "#F59E0B", "#10B981", "#A855F7", "#06B6D4", "#94A3B8")


def render_drone_mission_card(compact: bool = False) -> None:
    """Render the unified 1-screen Drone Defense Mission Card with ATAK CoT XML export."""
    drone_specs = get_drone_target_specs()
    prefix = "mc_home_" if compact else "mc_tab_"

    if not compact:
        st.subheader("🛡️ Drone Defense Mission Card")
        st.caption(
            "Single-screen operational planner combining dead-drone carry ($R_{\\text{min,safe}}$), "
            "7 physics-backed effectors (incl. HPM), acoustics (`CU-15`), HEL turbulence/blooming (`SE-12`–`SE-14`), "
            "EO/IR & Swerling radar (`SE-17`–`SE-21`), zenith blind-cone check, moving-convoy OTM, and ATAK/WinTAK CoT XML export."
        )
    else:
        st.markdown("### 🛡️ Quick Drone Defense Mission Card")
        st.caption("Answer *how to defend against this drone* in one screen — switch to Standard/Expert for deep ballistics.")

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        asset_type = st.selectbox(
            "Protected Asset",
            ["fixed_site", "moving_convoy", "patrol_unit", "maritime_vessel"],
            format_func=lambda k: {
                "fixed_site": "Fixed Site / FOB",
                "moving_convoy": "Moving Convoy / Vehicle",
                "patrol_unit": "Dismounted Patrol",
                "maritime_vessel": "Maritime Vessel",
            }.get(k, k),
            index=0,
            key=f"{prefix}asset",
        )
    with c2:
        drone_model = st.selectbox(
            "Threat Drone",
            list(drone_specs.keys()),
            format_func=lambda k: drone_specs[k]["name"],
            index=0,
            key=f"{prefix}drone",
        )
    with c3:
        attack_profile = st.selectbox(
            "Attack Profile",
            ["head_on_fast", "steep_top_attack", "noe_low_pop"],
            format_func=lambda k: {
                "head_on_fast": "Head-On Fast Approach",
                "steep_top_attack": "Steep Top-Attack Dive (60°)",
                "noe_low_pop": "NOE Low Terrain Pop-Up",
            }.get(k, k),
            index=0,
            key=f"{prefix}profile",
        )
    with c4:
        weather = st.selectbox(
            "Weather / Collateral",
            ["clear_day", "overcast_dusk", "night_clear", "heavy_fog_rain"],
            format_func=lambda k: k.replace("_", " ").title(),
            index=0,
            key=f"{prefix}weather",
        )

    ec1, ec2, ec3 = st.columns(3)
    with ec1:
        guidance_override = st.selectbox(
            "Guidance / EW Resilience",
            ["default", "rf_piloted", "fiber_optic", "terminal_ai_optical"],
            format_func=lambda k: {
                "default": "Use Drone Default",
                "rf_piloted": "RF-Piloted (Jam-Vulnerable)",
                "fiber_optic": "Fiber-Optic Tether (RF-Immune)",
                "terminal_ai_optical": "Terminal AI / Optical (RF-Immune)",
            }.get(k, k),
            index=0,
            key=f"{prefix}guidance",
        )
    with ec2:
        collateral = st.selectbox(
            "Collateral / ROE Limit",
            ["open_range", "suburban", "dense_urban"],
            format_func=lambda k: k.replace("_", " ").title(),
            index=1,
            key=f"{prefix}collateral",
        )
    with ec3:
        veh_spd = (
            st.slider("Vehicle Speed (m/s)", 0.0, 30.0, 15.0 if asset_type == "moving_convoy" else 0.0, 1.0, key=f"{prefix}vspd")
            if asset_type == "moving_convoy"
            else 0.0
        )
        if asset_type != "moving_convoy":
            st.caption("Tip: Select **Moving Convoy** for On-the-Move (OTM) stabilization & closing-speed math.")

    card = _cached_drone_mission_card(
        asset_type=str(asset_type),
        drone_model=str(drone_model),
        guidance_mode="" if guidance_override == "default" else str(guidance_override),
        attack_profile=str(attack_profile),
        weather=str(weather),
        urban_collateral_limit=str(collateral),
        vehicle_speed_mps=float(veh_spd),
    )

    verdict = str(card["readiness_verdict"])
    if verdict == "GREEN":
        st.success(f"**Readiness Verdict: GREEN** — Primary: **{card['recommended_primary']}** | Backup: **{card['recommended_backup']}** | {card['limiting_bottleneck']}")
    elif verdict == "AMBER":
        st.warning(f"**Readiness Verdict: AMBER** — Primary: **{card['recommended_primary']}** | Backup: **{card['recommended_backup']}** | Bottleneck: {card['limiting_bottleneck']}")
    else:
        st.error(f"**Readiness Verdict: RED** — Primary: **{card['recommended_primary']}** | Backup: **{card['recommended_backup']}** | Bottleneck: {card['limiting_bottleneck']}")

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Safe Intercept Corridor", f"{card['safe_corridor_m']:.0f} m", delta=f"R_max={card['r_max_effective_m']:.0f} m")
    k2.metric("Dead-Drone R_min,safe", f"{card['min_safe_intercept_range_m']:.1f} m", delta=f"Blast R={card['warhead_blast_safe_radius_m']:.1f} m")
    cpk_txt = f"${card['primary_cost_per_kill_usd']:.2f}" if card.get("primary_cost_per_kill_usd") is not None else "N/A"
    k3.metric("Primary $/Kill", cpk_txt, delta=f"Threat: ${card['threat_unit_cost_usd']:.0f}")
    k4.metric("Zenith Blind Radius", f"{card['zenith_blind_radius_m']:.1f} m", delta=f"Guidance: {card['guidance_mode']}")

    ac = card.get("acoustic_signature") or {}
    ha = card.get("hel_atmosphere") or {}
    sp = card.get("sensor_physics") or {}
    if ac or ha or sp:
        t1, t2, t3 = st.columns(3)
        if ac:
            t1.caption(
                f"🔊 **Acoustics (`CU-15`):** SPL@1m `{ac.get('spl_1m_db', 0.0):.1f} dB` · "
                f"Passive Detect `{ac.get('acoustic_detect_range_m', 0.0):.0f} m`"
            )
        if ha:
            t2.caption(
                f"⚡ **HEL Atmos (`SE-12–14`):** r₀ `{ha.get('fried_r0_cm', 0.0):.1f} cm` · "
                f"σ_R² `{ha.get('rytov_variance', 0.0):.3f}` · Strehl `{ha.get('blooming_strehl', 1.0):.2f}`"
            )
        if sp:
            t3.caption(
                f"📡 **EO/IR & Radar (`SE-17–21`):** TTP R₅₀ `{sp.get('eoir_r50_detect_m', 0.0):.0f} m` · "
                f"Sw-1 Pd `{sp.get('radar_swerling1_pd', 0.0) * 100.0:.0f}%` · F⁴ `{sp.get('multipath_f4_db', 0.0):+.1f} dB`"
            )

    suite = card["effector_suite"]
    fig = go.Figure()
    r_min = float(card["min_safe_intercept_range_m"])
    fig.add_vrect(
        x0=0.0,
        x1=r_min,
        fillcolor="rgba(239,68,68,0.20)",
        line_width=0,
        annotation_text="Dead-Drone Carry Cutoff",
        annotation_position="top left",
    )
    for idx, (eff_name, pts) in enumerate(suite["curves"].items()):
        fig.add_trace(
            go.Scatter(
                x=[p["range_m"] for p in pts],
                y=[p["pk"] * 100.0 for p in pts],
                mode="lines+markers",
                name=eff_name,
                line=dict(color=_PALETTE[idx % len(_PALETTE)], width=2.5),
            )
        )
    fig.update_layout(
        title=f"7-Effector Kill Probability vs. Slant Range — {card['drone_name']}",
        xaxis_title="Slant Range (m)",
        yaxis_title="Engagement Pk (%)",
        yaxis_range=[0, 105],
        paper_bgcolor="#0B0F17",
        plot_bgcolor="#0B0F17",
        font=dict(color="#F8FAFC"),
        height=370 if not compact else 320,
        legend=dict(orientation="h", y=-0.22),
    )
    st.plotly_chart(fig, width="stretch", key=f"{prefix}fig")

    st.dataframe(pd.DataFrame(suite["summary_table"]), width="stretch", hide_index=True)

    if card.get("convoy_otm"):
        otm = card["convoy_otm"]
        st.info(
            f"**Moving-Convoy OTM:** Closing speed **{otm['closing_speed_mps']:.1f} m/s** | "
            f"OTM jitter **{otm['otm_jitter_mrad']:.2f} mrad** | "
            f"Window **{otm['time_window_s']:.2f} s** ({otm['salvos_available']} salvos) | "
            f"Asset Survival **{otm['asset_survival_pct']:.1f}%**"
            + (" — **Zenith Blind-Cone Alert!**" if otm["zenith_blind_risk"] else "")
        )

    for act in card.get("recommended_actions", []):
        st.caption(f"• {act}")

    dl1, dl2 = st.columns(2)
    export_dict = {k: v for k, v in card.items() if k != "cot_xml"}
    dl1.download_button(
        "⬇️ Download Mission Card (.json)",
        data=json.dumps(export_dict, indent=2),
        file_name=f"mission_card_{card['drone_model']}.json",
        mime="application/json",
        width="stretch",
        key=f"{prefix}dl_json",
    )
    dl2.download_button(
        "📡 Export ATAK / WinTAK CoT (.xml)",
        data=card["cot_xml"],
        file_name=f"cuas_mission_{card['drone_model']}.cot.xml",
        mime="application/xml",
        width="stretch",
        key=f"{prefix}dl_cot",
    )
    if not compact:
        from ammo_mc.scientific_reporting import (
            generate_engineering_excel_dossier,
            generate_scientific_report_pdf,
        )
        from ammo_mc.ui.common import _cached_scientific_dossier

        if st.button("📄 Prepare Print-Ready ISO A4 PDF & 9-Sheet Excel Dossier", key=f"{prefix}prep_dossier", width="stretch"):
            d_obj = _cached_scientific_dossier(
                title=f"C-UAS Mission Dossier: {card['drone_name']}",
                domain="cuas_mission",
                drone_model=str(card["drone_model"]),
                attack_profile=str(card["attack_profile"]),
                weather=str(card["weather"]),
            )
            st.session_state[f"{prefix}pdf_bytes"] = generate_scientific_report_pdf(d_obj)
            st.session_state[f"{prefix}xlsx_bytes"] = generate_engineering_excel_dossier(d_obj)
        if st.session_state.get(f"{prefix}pdf_bytes"):
            dp1, dp2 = st.columns(2)
            dp1.download_button("📑 Download Technical PDF", st.session_state[f"{prefix}pdf_bytes"], f"mission_dossier_{card['drone_model']}.pdf", "application/pdf", width="stretch", key=f"{prefix}dl_pdf")
            dp2.download_button("📊 Download Excel Dossier (.xlsx)", st.session_state[f"{prefix}xlsx_bytes"], f"mission_dossier_{card['drone_model']}.xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", width="stretch", key=f"{prefix}dl_xlsx")
