"""Scientific & Systems Engineering Reports Studio UI (v2.9.0).

Generates standards-aligned, publication-grade deliverables:
  - 6-page ISO A4 (default) or US Letter white-background technical PDF
  - Compilable `article`, `IEEEtran`, or `nato_sto` LaTeX manuscript + scoped BibTeX
  - 9-sheet live-formula `openpyxl` Engineering Excel Dossier
  - 5 publication-grade 300-DPI white-background Okabe-Ito figures (PNG / SVG / PDF)
  - SHA-256 Reproducibility Bundle (.zip) with `reproduce.py` and `manifest.json`
  - Live interactive authoring: active C-UAS profile import, requirements overrides,
    GUM input uncertainty tuning, TOPSIS weighting profiles & custom conclusions
"""

from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from ammo_mc.presets import list_presets
from ammo_mc.scientific_reporting import (
    build_reproducibility_bundle_zip,
    generate_engineering_excel_dossier,
    generate_latex_manuscript_package,
    generate_scientific_report_html,
    generate_scientific_report_pdf,
    render_capability_gap_heatmap,
    render_publication_figures,
)
from ammo_mc.small_arms import get_drone_target_specs, get_shotgun_presets
from ammo_mc.systems_engineering import (
    TOPSIS_WEIGHT_PROFILES,
    compare_engineering_dossiers,
    evaluate_capability_gap_matrix,
    recommend_system_mitigations,
)
from ammo_mc.ui.common import (
    _cached_scientific_dossier,
    _render_sidebar_header,
    get_active_calibration_profile,
)


def tab_reporting() -> None:
    """Render the dedicated Scientific & Systems Engineering Reports Studio."""
    drone_specs = get_drone_target_specs()
    shotgun_presets = list(get_shotgun_presets().keys())
    presets = list_presets()
    preset_ids = [p["preset_id"] if isinstance(p, dict) else str(p) for p in presets] if presets else ["NOTIONAL-AR-01"]
    if "NOTIONAL-AR-01" not in preset_ids:
        preset_ids.insert(0, "NOTIONAL-AR-01")
    active_twin = get_active_calibration_profile()

    with st.sidebar:
        _render_sidebar_header(
            "📄 Scientific & Engineering Reports",
            "ISO A4/Letter PDF, LaTeX+BibTeX, 9-sheet Excel, TOPSIS, FMEA/ALARP & SHA-256 bundle.",
        )
        domain = st.selectbox(
            "Analysis Domain",
            ["cuas_mission", "ballistics_pipeline"],
            format_func=lambda k: "C-UAS Drone Defense Dossier" if k == "cuas_mission" else "Exterior Ballistics MC Dossier",
            key="rpt_domain",
        )
        template = st.selectbox(
            "Report Template",
            ["engineering_pdr_cdr", "imrad_paper", "cuas_mission_dossier", "ballistics_vv_report"],
            format_func=lambda k: {
                "engineering_pdr_cdr": "Engineering PDR / CDR Dossier",
                "imrad_paper": "IMRaD Scientific Paper",
                "cuas_mission_dossier": "C-UAS Mission Briefing Dossier",
                "ballistics_vv_report": "Ballistics V&V Technical Report",
            }.get(k, k),
            key="rpt_template",
        )
        page_size = st.radio("Page Size", ["A4", "Letter"], horizontal=True, index=0, key="rpt_page_size")
        latex_style = st.radio("LaTeX Style", ["article", "IEEEtran", "nato_sto"], horizontal=True, index=0, key="rpt_latex_style")
        weight_profile = st.selectbox(
            "TOPSIS Weight Profile",
            list(TOPSIS_WEIGHT_PROFILES.keys()),
            format_func=lambda k: k.replace("_", " ").title(),
            index=0,
            key="rpt_weight_profile",
        )
        n_samples = st.slider("Live MC Samples (N)", 40, 200, 80, 20, key="rpt_nsamples")
        seed = st.number_input("Deterministic Seed", min_value=1, max_value=99999, value=42, step=1, key="rpt_seed")

    st.header("📄 Scientific & Systems Engineering Reporting Studio")
    st.caption(
        "ISO A4 / US Letter technical dossiers driven by **live physics-solver uncertainty propagation**, "
        "**finite-difference JCGM 100 (GUM) sensitivity budgets**, **TOPSIS multi-criteria trade-offs**, "
        "**quantitative FMEA / ALARP safety cases**, **ASME V&V 20 credibility audits**, and **SHA-256 reproducibility bundles**."
    )

    # 1-Click import of active Stage 1 C-UAS Workbench profile + Digital Twin
    imp_c1, imp_c2 = st.columns([1.4, 2.6])
    active_prof = st.session_state.get("_active_cuas_profile")
    if imp_c1.button("🔗 Import Active C-UAS Workbench Profile", key="rpt_import_profile_btn", width="stretch"):
        if isinstance(active_prof, dict) and active_prof:
            st.session_state["rpt_domain"] = "cuas_mission"
            if active_prof.get("drone_model") in drone_specs:
                st.session_state["rpt_drone"] = str(active_prof["drone_model"])
            if active_prof.get("n_barrels"):
                st.session_state["rpt_n_barrels"] = int(active_prof["n_barrels"])
            if active_prof.get("ammunition_preset") in shotgun_presets:
                st.session_state["rpt_ammo_preset"] = str(active_prof["ammunition_preset"])
            imp_c2.success(f"Imported active profile: **{active_prof.get('label', 'C-UAS Turret')}**" + (" + active Digital Twin" if active_twin else ""))
        else:
            imp_c2.info("No active Stage 1 C-UAS profile saved yet — using current scenario selections.")
    elif active_twin:
        imp_c2.caption("🧬 Active Calibrated Digital Twin detected — ASME V&V 20 grade elevated to **V4**.")

    with st.expander("📝 Document Control & Scenario Configuration", expanded=True):
        c1, c2, c3, c4 = st.columns([1.6, 1.0, 1.0, 0.8])
        title = c1.text_input("Document Title", value="Counter-UAS Kinetic Defense Engineering Trade Study", key="rpt_title")
        author = c2.text_input("Author / Analyst", value="Ballistics Engineering Team", key="rpt_author")
        org = c3.text_input("Organization", value="ammo-mc Research Lab", key="rpt_org")
        doc_id = c4.text_input("Document ID", value="DOC-AMMO-2026-001", key="rpt_doc_id")

        m1, m2, m3, m4 = st.columns([1.1, 1.3, 1.0, 1.0])
        project_id = m1.text_input("Project / Contract No.", value="PRJ-DEF-2026-01", key="rpt_project_id")
        work_package = m2.text_input("Work Package", value="WP-3.2 Systems Engineering & Lethality", key="rpt_wp")
        reviewer = m3.text_input("Technical Reviewer", value="Principal Systems Engineer", key="rpt_reviewer")
        classification = m4.text_input("Classification / Marking", value="UNCLASSIFIED // RESEARCH & ENGINEERING", key="rpt_cls")

        s1, s2, s3, s4 = st.columns(4)
        guidance_mode = ""
        urban_limit = "suburban"
        if domain == "cuas_mission":
            drone_model = s1.selectbox("Threat Drone", list(drone_specs.keys()), format_func=lambda k: drone_specs[k]["name"], index=0, key="rpt_drone")
            weather = s2.selectbox("Weather Regime", ["clear_day", "overcast_dusk", "night_clear", "heavy_fog_rain"], index=0, key="rpt_weather")
            attack_profile = s3.selectbox("Attack Profile", ["head_on_fast", "steep_top_attack", "noe_low_pop"], index=0, key="rpt_attack")
            guidance_mode = s4.selectbox(
                "Guidance Override",
                ["", "rf_piloted", "fiber_optic_tethered", "terminal_ai_optical"],
                format_func=lambda k: "Threat Default" if not k else k,
                key="rpt_guidance",
            )
            a1, a2, a3 = st.columns(3)
            n_barrels = a1.slider("Turret Barrel Count", 2, 12, 6, 1, key="rpt_n_barrels")
            default_ammo_idx = shotgun_presets.index("12G_NO4_BUCK_C_UAS") if "12G_NO4_BUCK_C_UAS" in shotgun_presets else 0
            ammunition_preset = a2.selectbox("Ammunition Load", shotgun_presets, index=default_ammo_idx, key="rpt_ammo_preset")
            urban_limit = a3.selectbox("Collateral Regime", ["open_rural", "suburban", "dense_urban"], index=1, key="rpt_urban_limit")
            preset_id = "NOTIONAL-AR-01"
        else:
            preset_id = s1.selectbox("Munition Preset", preset_ids, index=0, key="rpt_preset")
            drone_model = "fpv_7in_18cm_pg7m"
            weather = "clear_day"
            attack_profile = "head_on_fast"
            n_barrels = 6
            ammunition_preset = "12G_NO4_BUCK_C_UAS"

        custom_conclusions = st.text_area(
            "Engineering Conclusions & Recommendations (leave blank for auto-generated summary)",
            value="",
            height=68,
            key="rpt_conclusions",
        )

    req_overrides: dict[str, float] = {}
    u_overrides: dict[str, float] = {}
    with st.expander("⚙️ Interactive Requirements Thresholds & GUM Input Uncertainties", expanded=False):
        if domain == "cuas_mission":
            oc1, oc2, oc3 = st.columns(3)
            req_overrides["safe_corridor_m"] = float(oc1.number_input("Min Safe Corridor (m)", 5.0, 500.0, 20.0, 5.0, key="rpt_ov_corridor"))
            req_overrides["primary_pk_pct"] = float(oc2.number_input("Min Primary Pk (%)", 30.0, 99.0, 75.0, 5.0, key="rpt_ov_pk"))
            req_overrides["min_safe_intercept_range_m"] = float(oc3.number_input("Max R_min,safe (m)", 10.0, 150.0, 45.0, 5.0, key="rpt_ov_rmin"))
            uc1, uc2, uc3 = st.columns(3)
            u_overrides["approach_speed_mps"] = float(uc1.number_input("u(Approach Speed) [m/s]", 0.5, 15.0, 2.5, 0.5, key="rpt_u_speed"))
            u_overrides["dive_angle_deg"] = float(uc2.number_input("u(Dive Angle) [deg]", 0.5, 15.0, 3.0, 0.5, key="rpt_u_dive"))
            u_overrides["intercept_altitude_m"] = float(uc3.number_input("u(Altitude) [m]", 0.5, 15.0, 2.0, 0.5, key="rpt_u_alt"))
        else:
            oc1, oc2 = st.columns(2)
            req_overrides["cep_m"] = float(oc1.number_input("Max CEP (m)", 5.0, 250.0, 35.0, 5.0, key="rpt_ov_cep"))
            req_overrides["fuze_reliability_pct"] = float(oc2.number_input("Min Fuze Reliability (%)", 50.0, 99.9, 95.0, 1.0, key="rpt_ov_fuze"))
            uc1, uc2 = st.columns(2)
            u_overrides["v0_mps"] = float(uc1.number_input("u(Muzzle Velocity) [m/s]", 0.2, 20.0, 2.5, 0.2, key="rpt_u_v0"))
            u_overrides["wind_range_mps"] = float(uc2.number_input("u(Range Wind) [m/s]", 0.2, 10.0, 1.0, 0.2, key="rpt_u_wind"))

    dossier = _cached_scientific_dossier(
        title=str(title),
        author=str(author),
        organization=str(org),
        document_id=str(doc_id),
        revision="Rev A",
        template=str(template),
        domain=str(domain),
        drone_model=str(drone_model),
        attack_profile=str(attack_profile),
        weather=str(weather),
        preset_id=str(preset_id),
        n_mc_samples=int(n_samples),
        seed=int(seed),
        page_size=str(page_size),
        classification=str(classification),
        project_id=str(project_id),
        work_package=str(work_package),
        reviewer=str(reviewer),
        weight_profile=str(weight_profile),
        conclusions=str(custom_conclusions),
        n_barrels=int(n_barrels),
        ammunition_preset=str(ammunition_preset),
        guidance_mode=str(guidance_mode),
        urban_collateral_limit=str(urban_limit),
        requirement_overrides_json=json.dumps(req_overrides, sort_keys=True) if req_overrides else "",
        input_uncertainties_json=json.dumps(u_overrides, sort_keys=True) if u_overrides else "",
        calibration_profile_json=json.dumps(active_twin, sort_keys=True) if active_twin else "",
    )

    rvm = dossier["requirements_matrix"]
    eb = dossier["error_budget"]
    conv = dossier["convergence"]
    topsis = dossier["topsis_tradeoff"]
    fmea = dossier["fmea_alarp"]
    vvc = dossier["vv_credibility"]
    gate = rvm["release_gate"]

    if gate == "APPROVED":
        st.success(f"**Release Gate: APPROVED** — {rvm['pass_count']}/{rvm['total_requirements']} PASS ({rvm['compliance_pct']:.0f}%) | Safety Case: **{fmea['safety_case_verdict']}** | SHA-256 `{dossier['dossier_sha256'][:16]}...`")
    elif gate == "CONDITIONAL":
        st.warning(f"**Release Gate: CONDITIONAL** — {rvm['pass_count']} PASS, {rvm['marginal_count']} MARGINAL | Safety Case: **{fmea['safety_case_verdict']}** | SHA-256 `{dossier['dossier_sha256'][:16]}...`")
    else:
        st.error(f"**Release Gate: REJECTED** — {rvm['fail_count']} FAIL, {rvm['marginal_count']} MARGINAL | Safety Case: **{fmea['safety_case_verdict']}** | SHA-256 `{dossier['dossier_sha256'][:16]}...`")

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Compliance", f"{rvm['compliance_pct']:.0f}%", delta=f"{rvm['pass_count']} PASS / {rvm['fail_count']} FAIL")
    k2.metric("Live GUM U_95", f"±{eb['u_expanded']:.2f} {eb['unit']}", delta=f"u_c={eb['u_combined']:.2f} | ν={eb['nu_eff']:.0f}")
    k3.metric("TOPSIS #1", f"C*={topsis['recommended_closeness']:.3f}", delta=str(topsis["recommended_architecture"])[:24])
    k4.metric("ALARP Risk", f"Max RPN {fmea['max_rpn_initial']}", delta=f"Res. {fmea['max_rpn_residual']} | {fmea['unacceptable_count']} unacc.")
    k5.metric("ASME V&V 20", vvc["credibility_grade"].split(" — ")[0], delta=f"{vvc['benchmarks_passed']}/{vvc['benchmarks_total']} bench. PASS")

    (
        t_rvm,
        t_topsis,
        t_fmea,
        t_vv,
        t_figs,
        t_uq,
        t_pdr,
        t_tex,
        t_exp,
    ) = st.tabs([
        "📋 Requirements Matrix",
        "⚖️ TOPSIS Trade-Off",
        "🛡️ FMEA & ALARP Safety Case",
        "🔬 ASME V&V 20 Credibility",
        "📊 Publication Figures (300-DPI)",
        "📐 GUM Error Budget & MC",
        "🗺️ PDR/CDR Matrix & Mitigations",
        "📝 LaTeX & Scoped BibTeX",
        "📦 One-Click Export Center",
    ])

    figs = render_publication_figures(dossier, formats=("png", "svg", "pdf"), dpi=170)
    figs_png = {k: v["png"] for k, v in figs.items()}

    with t_rvm:
        st.dataframe(pd.DataFrame(rvm["rows"]), width="stretch", hide_index=True)
        st.image(figs["fig4_requirements_margins"]["png"], caption="Figure 4. Requirements Verification Margins (Okabe-Ito White-Background)", width="stretch")

    with t_topsis:
        st.markdown(
            f"**Weight Profile:** `{topsis['weight_profile']}` &nbsp;|&nbsp; "
            f"**Recommended Architecture:** **{topsis['recommended_architecture']}** ($C^*={topsis['recommended_closeness']:.3f}$) &nbsp;|&nbsp; "
            f"**Pareto-Optimal Set ({len(topsis['pareto_front_names'])}):** {', '.join(topsis['pareto_front_names'])}"
        )
        st.dataframe(pd.DataFrame(topsis["candidates"]), width="stretch", hide_index=True)
        sw = dossier.get("swarm_attrition")
        if sw:
            st.caption(
                f"**Hughes–Armstrong Salvo Swarm Check (CU-16):** Attackers={sw['n_attackers']} | Shots={sw['defender_shots']} | "
                f"Saturation N_sat={sw['saturation_threshold']} | E[Leakers]={sw['expected_leakers']:.2f} | "
                f"P(0 leakers)={sw['zero_leaker_prob'] * 100.0:.1f}% | CER={sw['cost_exchange_ratio']:.4f}"
            )
        st.image(figs["fig5_topsis_and_risk_matrix"]["png"], caption="Figure 5. TOPSIS Multi-Criteria Ranking (left) & 5×5 ALARP Risk Matrix (right)", width="stretch")

    with t_fmea:
        if fmea["unacceptable_count"] > 0:
            st.error(f"**Safety Case Verdict:** {fmea['safety_case_verdict']} ({fmea['unacceptable_count']} UNACCEPTABLE, {fmea['tolerable_count']} TOLERABLE_ALARP)")
        elif fmea["tolerable_count"] > 0:
            st.warning(f"**Safety Case Verdict:** {fmea['safety_case_verdict']} ({fmea['tolerable_count']} TOLERABLE_ALARP, {fmea['acceptable_count']} ACCEPTABLE)")
        else:
            st.success(f"**Safety Case Verdict:** {fmea['safety_case_verdict']} ({fmea['acceptable_count']} ACCEPTABLE)")
        st.dataframe(pd.DataFrame(fmea["hazards"]), width="stretch", hide_index=True)
        st.image(figs["fig5_topsis_and_risk_matrix"]["png"], caption="Figure 5. 5×5 FMEA / ALARP Risk Matrix (Initial Severity × Likelihood)", width="stretch")

    with t_vv:
        st.markdown(
            f"**Credibility Grade:** **{vvc['credibility_grade']}** &nbsp;|&nbsp; "
            f"**Standard:** {vvc['standard']} &nbsp;|&nbsp; "
            f"**Digital Twin:** {vvc['digital_twin_summary']} &nbsp;|&nbsp; "
            f"**KB Governance:** {vvc['kb_equations_count']} equations, {vvc['kb_sources_count']} sources, flagged={vvc['kb_flagged_ids']}"
        )
        st.dataframe(pd.DataFrame(vvc["benchmarks"]), width="stretch", hide_index=True)

    with t_figs:
        fc1, fc2 = st.columns(2)
        with fc1:
            st.image(figs["fig1_effector_corridor"]["png"], caption="Figure 1. Primary Physics Trade-Space", width="stretch")
            st.download_button("⬇️ Fig 1 (.svg)", figs["fig1_effector_corridor"]["svg"], "fig1_effector_corridor.svg", "image/svg+xml", key="rpt_dl_f1_svg", width="stretch")
        with fc2:
            st.image(figs["fig2_mc_convergence"]["png"], caption="Figure 2. Live-Solver MC Convergence & 95% CI", width="stretch")
            st.download_button("⬇️ Fig 2 (.svg)", figs["fig2_mc_convergence"]["svg"], "fig2_mc_convergence.svg", "image/svg+xml", key="rpt_dl_f2_svg", width="stretch")
        fc3, fc4 = st.columns(2)
        with fc3:
            st.image(figs["fig3_error_budget_pareto"]["png"], caption="Figure 3. Live Finite-Difference GUM Pareto", width="stretch")
            st.download_button("⬇️ Fig 3 (.svg)", figs["fig3_error_budget_pareto"]["svg"], "fig3_error_budget_pareto.svg", "image/svg+xml", key="rpt_dl_f3_svg", width="stretch")
        with fc4:
            st.image(figs["fig4_requirements_margins"]["png"], caption="Figure 4. Requirements Margin Plot", width="stretch")
            st.download_button("⬇️ Fig 4 (.svg)", figs["fig4_requirements_margins"]["svg"], "fig4_requirements_margins.svg", "image/svg+xml", key="rpt_dl_f4_svg", width="stretch")
        st.image(figs["fig5_topsis_and_risk_matrix"]["png"], caption="Figure 5. TOPSIS Trade-Off & 5×5 ALARP Risk Matrix", width="stretch")
        st.download_button("⬇️ Fig 5 (.svg)", figs["fig5_topsis_and_risk_matrix"]["svg"], "fig5_topsis_and_risk_matrix.svg", "image/svg+xml", key="rpt_dl_f5_svg", width="stretch")

    with t_uq:
        st.markdown(
            f"**Propagation Method:** `{eb.get('propagation_method', 'live_fd')}` &nbsp;|&nbsp; "
            f"**Student-t U_95,t:** `±{eb.get('u_expanded_t95', eb['u_expanded']):.2f} {eb['unit']}` (k_t={eb.get('k_student_t95', eb['coverage_k']):.3f}, ν_eff={eb['nu_eff']:.1f}) &nbsp;|&nbsp; "
            f"**Dominant Source:** {eb['dominant_source']} ({eb['dominant_share_pct']:.1f}% variance share) &nbsp;|&nbsp; "
            f"Type A: **{eb['type_a_share_pct']:.1f}%** | Type B: **{eb['type_b_share_pct']:.1f}%**"
        )
        st.dataframe(pd.DataFrame(eb["components"]), width="stretch", hide_index=True)
        st.caption(
            f"MC Split-Half Stationarity z = {conv['split_half_z_score']:+.2f} (Stationary: {conv['stationary']}) | "
            f"Skew={conv['skewness']:.2f} | Kurtosis={conv['excess_kurtosis']:.2f} | N_req for target CI = {conv['n_required_for_target_ci']}"
        )

    with t_pdr:
        st.subheader("🗺️ Capability Gap Matrix (13 Drones × 4 Weathers × 3 Profiles = 156 Cells)")
        if st.button("▶️ Run 156-Cell Threat × Environment Stress Test", key="rpt_run_cap_matrix", width="stretch"):
            st.session_state["_rpt_cap_matrix"] = evaluate_capability_gap_matrix(urban_collateral_limit=str(urban_limit))
        cap_mat = st.session_state.get("_rpt_cap_matrix")
        if cap_mat:
            mc1, mc2, mc3, mc4 = st.columns(4)
            mc1.metric("Readiness %", f"{cap_mat['readiness_pct']:.1f}%", delta=f"{cap_mat['total_cells']} cells")
            mc2.metric("GREEN", str(cap_mat["green_count"]))
            mc3.metric("AMBER", str(cap_mat["amber_count"]))
            mc4.metric("RED Blind Spots", str(cap_mat["red_count"]))
            hm_img = render_capability_gap_heatmap(cap_mat, formats=("png",), dpi=160)["png"]
            st.image(hm_img, caption="Threat × Weather × Attack Profile Safe Corridor Heatmap (m)", width="stretch")
            st.dataframe(pd.DataFrame(cap_mat["worst_blind_spots"]), width="stretch", hide_index=True)
        else:
            st.caption("Click the button above to compute the full 156-cell PDR/CDR Capability Gap Matrix and unlock the 10-sheet Excel export.")

        st.divider()
        st.subheader("🛠️ Close the Red Cells — Minimum-SWaP-C Mitigations")
        mit = recommend_system_mitigations(dossier)
        st.caption(f"Baseline Gate: **{mit['baseline_gate']}** | Best Min-SWaP-C Upgrade: **{mit['best_minimum_swap_c_option']}**")
        st.dataframe(pd.DataFrame(mit["options"]), width="stretch", hide_index=True)

        st.divider()
        st.subheader("🔀 Rev A vs. Rev B Engineering Dossier Comparator")
        rc1, rc2 = st.columns([1.4, 2.6])
        if rc1.button("📌 Pin Current Dossier as Rev A", key="rpt_pin_rev_a", width="stretch"):
            st.session_state["_rpt_rev_a"] = dossier
            rc2.success(f"Pinned Rev A: `{dossier['document_control']['document_id']}` (SHA-256 `{dossier['dossier_sha256'][:12]}`)")
        rev_a = st.session_state.get("_rpt_rev_a")
        if rev_a:
            diff = compare_engineering_dossiers(rev_a, dossier)
            st.info(diff["change_summary"])
            if diff["requirements_flipped"]:
                st.dataframe(pd.DataFrame(diff["requirements_flipped"]), width="stretch", hide_index=True)
            else:
                st.caption("No requirements changed status between Rev A and current dossier — tweak scenario inputs above to compare.")

    tex_pkg = generate_latex_manuscript_package(dossier, style=str(latex_style), page_size=str(page_size))
    with t_tex:
        st.caption(f"Compiled for `{tex_pkg['style']}` (`{tex_pkg['page_size']}`) — auto-scoped to **{len(tex_pkg['cited_source_ids'])}** cited sources: `{', '.join(tex_pkg['cited_source_ids'])}`")
        tc1, tc2 = st.columns(2)
        tc1.download_button("⬇️ Download manuscript.tex", tex_pkg["manuscript_tex"], "manuscript.tex", "application/x-tex", width="stretch", key="rpt_dl_tex")
        tc2.download_button("⬇️ Download references.bib", tex_pkg["references_bib"], "references.bib", "application/x-bibtex", width="stretch", key="rpt_dl_bib")
        st.code(tex_pkg["manuscript_tex"][:3400], language="latex")

    with t_exp:
        e1, e2, e3 = st.columns(3)
        pdf_bytes = generate_scientific_report_pdf(dossier, page_size=str(page_size), figures_png=figs_png)
        cap_mat_opt = st.session_state.get("_rpt_cap_matrix")
        xlsx_bytes = generate_engineering_excel_dossier(dossier, capability_matrix=cap_mat_opt)
        html_str = generate_scientific_report_html(dossier, figures_png=figs_png)
        xlsx_lbl = "📊 10-Sheet Excel w/ Matrix (.xlsx)" if cap_mat_opt else "📊 9-Sheet Live-Formula Excel (.xlsx)"
        e1.download_button(f"📑 Print-Ready 6-Page {page_size} PDF", pdf_bytes, f"{doc_id}.pdf", "application/pdf", type="primary", width="stretch", key="rpt_dl_pdf")
        e2.download_button(xlsx_lbl, xlsx_bytes, f"{doc_id}_engineering_dossier.xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", width="stretch", key="rpt_dl_xlsx")
        e3.download_button("🌐 Print-CSS HTML Report", html_str, f"{doc_id}.html", "text/html", width="stretch", key="rpt_dl_html")

        b1, b2 = st.columns(2)
        if b1.button("📦 Build Full SHA-256 Reproducibility Bundle (.zip)", width="stretch", key="rpt_build_zip_btn"):
            st.session_state["_rpt_zip_bytes"] = build_reproducibility_bundle_zip(dossier, latex_style=str(latex_style), figure_dpi=200)
        if st.session_state.get("_rpt_zip_bytes"):
            b2.download_button("⬇️ Save Reproducibility Bundle (.zip)", st.session_state["_rpt_zip_bytes"], f"{doc_id}_reproducibility_bundle.zip", "application/zip", width="stretch", key="rpt_dl_zip")
        st.download_button("🧾 Download Dossier JSON", json.dumps(dossier, indent=2), f"{doc_id}_dossier.json", "application/json", width="stretch", key="rpt_dl_json")
