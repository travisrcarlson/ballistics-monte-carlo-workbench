"""Scientific & Engineering Reports Studio UI (v2.8.0).

Generates publication-grade, print-ready deliverables:
  - 5-page US Letter white-background technical PDF
  - Compilable IMRaD `article` / `IEEEtran` LaTeX manuscript + auto-scoped BibTeX
  - 7-sheet live-formula `openpyxl` Engineering Excel Dossier
  - 300-DPI white-background Okabe-Ito publication figures (PNG / SVG / PDF)
  - SHA-256 Reproducibility Bundle (.zip) with `reproduce.py` and `manifest.json`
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
    render_publication_figures,
)
from ammo_mc.small_arms import get_drone_target_specs
from ammo_mc.ui.common import _cached_scientific_dossier, _render_sidebar_header


def tab_reporting() -> None:
    """Render the dedicated Scientific & Engineering Reports Studio."""
    drone_specs = get_drone_target_specs()
    presets = list_presets()
    preset_ids = [p["preset_id"] if isinstance(p, dict) else str(p) for p in presets] if presets else ["NOTIONAL-AR-01"]
    if "NOTIONAL-AR-01" not in preset_ids:
        preset_ids.insert(0, "NOTIONAL-AR-01")

    with st.sidebar:
        _render_sidebar_header(
            "📄 Scientific & Engineering Reports",
            "Print-ready PDF, LaTeX+BibTeX, 7-sheet Excel & SHA-256 bundle.",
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
        latex_style = st.radio("LaTeX Class", ["article", "IEEEtran"], horizontal=True, key="rpt_latex_style")
        n_samples = st.slider("MC Samples (N)", 40, 250, 120, 20, key="rpt_nsamples")
        seed = st.number_input("Deterministic Seed", min_value=1, max_value=99999, value=42, step=1, key="rpt_seed")

    st.header("📄 Scientific & Engineering Reporting Studio")
    st.caption(
        "Publication-grade, white-background technical reports with formal **Document Control**, "
        "**Requirements Verification Matrix (RVM)**, **JCGM 100 (GUM) Type A/B Error Budget**, "
        "**MC Convergence Diagnostics**, **Auto-Scoped BibTeX**, **Live-Formula Excel**, and **SHA-256 Reproducibility Bundles**."
    )

    with st.expander("📝 Document Control & Scenario Configuration", expanded=True):
        c1, c2, c3, c4 = st.columns([1.6, 1.0, 1.0, 0.8])
        title = c1.text_input("Document Title", value="Counter-UAS Kinetic Defense Engineering Trade Study", key="rpt_title")
        author = c2.text_input("Author / Analyst", value="Ballistics Engineering Team", key="rpt_author")
        org = c3.text_input("Organization", value="ammo-mc Research Lab", key="rpt_org")
        doc_id = c4.text_input("Document ID", value="DOC-AMMO-2026-001", key="rpt_doc_id")

        s1, s2, s3 = st.columns(3)
        if domain == "cuas_mission":
            drone_model = s1.selectbox("Threat Drone", list(drone_specs.keys()), format_func=lambda k: drone_specs[k]["name"], index=0, key="rpt_drone")
            weather = s2.selectbox("Weather Regime", ["clear_day", "overcast_dusk", "night_clear", "heavy_fog_rain"], index=0, key="rpt_weather")
            attack_profile = s3.selectbox("Attack Profile", ["head_on_fast", "steep_top_attack", "noe_low_pop"], index=0, key="rpt_attack")
            preset_id = "NOTIONAL-AR-01"
        else:
            preset_id = s1.selectbox("Munition Preset", preset_ids, index=0, key="rpt_preset")
            drone_model = "fpv_7in_18cm_pg7m"
            weather = "clear_day"
            attack_profile = "head_on_fast"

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
    )

    rvm = dossier["requirements_matrix"]
    eb = dossier["error_budget"]
    conv = dossier["convergence"]
    gate = rvm["release_gate"]

    if gate == "APPROVED":
        st.success(f"**Release Gate: APPROVED** — {rvm['pass_count']}/{rvm['total_requirements']} requirements PASS ({rvm['compliance_pct']:.0f}%) | SHA-256 `{dossier['dossier_sha256'][:16]}...`")
    elif gate == "CONDITIONAL":
        st.warning(f"**Release Gate: CONDITIONAL** — {rvm['pass_count']} PASS, {rvm['marginal_count']} MARGINAL | SHA-256 `{dossier['dossier_sha256'][:16]}...`")
    else:
        st.error(f"**Release Gate: REJECTED** — {rvm['fail_count']} FAIL, {rvm['marginal_count']} MARGINAL | SHA-256 `{dossier['dossier_sha256'][:16]}...`")

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Compliance", f"{rvm['compliance_pct']:.0f}%", delta=f"{rvm['pass_count']} PASS / {rvm['fail_count']} FAIL")
    k2.metric("GUM Expanded U_95", f"±{eb['u_expanded']:.2f} {eb['unit']}", delta=f"u_c={eb['u_combined']:.2f} {eb['unit']} | ν={eb['nu_eff']:.0f}")
    k3.metric("MC Convergence", conv["verdict"], delta=f"rel CI={conv['rel_halfwidth_pct']:.2f}% (N={conv['n_samples']})")
    k4.metric("Auto-Scoped Citations", f"{len(dossier['cited_source_ids'])} sources", delta=f"{len(dossier['used_formula_ids'])} governing equations")

    t_rvm, t_figs, t_uq, t_tex, t_exp = st.tabs([
        "📋 Requirements Matrix",
        "📊 Publication Figures (300-DPI)",
        "📐 GUM Error Budget & MC",
        "📝 LaTeX & Scoped BibTeX",
        "📦 One-Click Export Center",
    ])

    figs = render_publication_figures(dossier, formats=("png", "svg", "pdf"), dpi=180)

    with t_rvm:
        st.dataframe(pd.DataFrame(rvm["rows"]), width="stretch", hide_index=True)
        st.image(figs["fig4_requirements_margins"]["png"], caption="Figure 4. Requirements Verification Margins (Okabe-Ito White-Background)", width="stretch")

    with t_figs:
        fc1, fc2 = st.columns(2)
        with fc1:
            st.image(figs["fig1_effector_corridor"]["png"], caption="Figure 1. Primary Physics Trade-Space", width="stretch")
            st.download_button("⬇️ Fig 1 (.svg)", figs["fig1_effector_corridor"]["svg"], "fig1_effector_corridor.svg", "image/svg+xml", key="rpt_dl_f1_svg", width="stretch")
        with fc2:
            st.image(figs["fig2_mc_convergence"]["png"], caption="Figure 2. Monte Carlo Convergence & 95% CI", width="stretch")
            st.download_button("⬇️ Fig 2 (.svg)", figs["fig2_mc_convergence"]["svg"], "fig2_mc_convergence.svg", "image/svg+xml", key="rpt_dl_f2_svg", width="stretch")
        fc3, fc4 = st.columns(2)
        with fc3:
            st.image(figs["fig3_error_budget_pareto"]["png"], caption="Figure 3. JCGM 100 GUM Error Budget Pareto", width="stretch")
            st.download_button("⬇️ Fig 3 (.svg)", figs["fig3_error_budget_pareto"]["svg"], "fig3_error_budget_pareto.svg", "image/svg+xml", key="rpt_dl_f3_svg", width="stretch")
        with fc4:
            st.image(figs["fig4_requirements_margins"]["png"], caption="Figure 4. Requirements Margin Plot", width="stretch")
            st.download_button("⬇️ Fig 4 (.svg)", figs["fig4_requirements_margins"]["svg"], "fig4_requirements_margins.svg", "image/svg+xml", key="rpt_dl_f4_svg", width="stretch")

    with t_uq:
        st.markdown(f"**Dominant Source:** {eb['dominant_source']} ({eb['dominant_share_pct']:.1f}% variance share) | Type A: **{eb['type_a_share_pct']:.1f}%** | Type B: **{eb['type_b_share_pct']:.1f}%**")
        st.dataframe(pd.DataFrame(eb["components"]), width="stretch", hide_index=True)
        st.caption(f"MC Split-Half Stationarity z = {conv['split_half_z_score']:+.2f} (Stationary: {conv['stationary']}) | Skew={conv['skewness']:.2f} | Kurtosis={conv['excess_kurtosis']:.2f} | N_req for target CI = {conv['n_required_for_target_ci']}")

    tex_pkg = generate_latex_manuscript_package(dossier, style=str(latex_style))
    with t_tex:
        st.caption(f"Compiled for `{tex_pkg['style']}` — auto-scoped to **{len(tex_pkg['cited_source_ids'])}** cited sources: `{', '.join(tex_pkg['cited_source_ids'])}`")
        tc1, tc2 = st.columns(2)
        tc1.download_button("⬇️ Download manuscript.tex", tex_pkg["manuscript_tex"], "manuscript.tex", "application/x-tex", width="stretch", key="rpt_dl_tex")
        tc2.download_button("⬇️ Download references.bib", tex_pkg["references_bib"], "references.bib", "application/x-bibtex", width="stretch", key="rpt_dl_bib")
        st.code(tex_pkg["manuscript_tex"][:3200], language="latex")

    with t_exp:
        e1, e2, e3 = st.columns(3)
        pdf_bytes = generate_scientific_report_pdf(dossier)
        xlsx_bytes = generate_engineering_excel_dossier(dossier)
        html_str = generate_scientific_report_html(dossier, figures_png={k: v["png"] for k, v in figs.items()})
        e1.download_button("📑 Print-Ready 5-Page PDF", pdf_bytes, f"{doc_id}.pdf", "application/pdf", type="primary", width="stretch", key="rpt_dl_pdf")
        e2.download_button("📊 7-Sheet Live-Formula Excel (.xlsx)", xlsx_bytes, f"{doc_id}_engineering_dossier.xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", width="stretch", key="rpt_dl_xlsx")
        e3.download_button("🌐 Print-CSS HTML Report", html_str, f"{doc_id}.html", "text/html", width="stretch", key="rpt_dl_html")

        b1, b2 = st.columns(2)
        if b1.button("📦 Build Full SHA-256 Reproducibility Bundle (.zip)", width="stretch", key="rpt_build_zip_btn"):
            st.session_state["_rpt_zip_bytes"] = build_reproducibility_bundle_zip(dossier, latex_style=str(latex_style), figure_dpi=200)
        if st.session_state.get("_rpt_zip_bytes"):
            b2.download_button("⬇️ Save Reproducibility Bundle (.zip)", st.session_state["_rpt_zip_bytes"], f"{doc_id}_reproducibility_bundle.zip", "application/zip", width="stretch", key="rpt_dl_zip")
        st.download_button("🧾 Download Dossier JSON", json.dumps(dossier, indent=2), f"{doc_id}_dossier.json", "application/json", width="stretch", key="rpt_dl_json")
