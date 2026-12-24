"""Static Scientific Portal Generator for GitHub Pages (`ammo-mc build-site`).

Zero-build generator creating responsive HTML5 pages for:
  - `index.html` (Portal landing page, live V&V KPIs, animated showcase GIFs)
  - `equations.html` (Searchable 143-equation LaTeX compendium with domain filters)
  - `literature.html` (Searchable 150-source DOI bibliography + `.bib` download)
  - `explainers.html` + standalone interactive HTML5 physics explainers
  - `vv_certificate.html` (Live ASME/workbook V&V audit certificate)
  - `SCIENTIFIC_EQUATIONS.md` & `ammo_mc_references.bib`
"""

from __future__ import annotations

import html
import shutil
from pathlib import Path
from typing import Any

from ammo_mc import __version__
from ammo_mc.equations_library import EQUATION_SANDBOX_SPECS, get_equation_catalog
from ammo_mc.literature import (
    build_literature_audit_summary,
    export_equations_markdown,
    export_literature_bibtex,
    get_literature_catalog,
)
from ammo_mc.physics_explainer import export_explainer_html, run_physics_explainer
from ammo_mc.validation import generate_vv_certificate_html, run_extended_vv_benchmarks

_SHARED_CSS = """
:root { --bg:#070b14; --card:#0f172a; --ink:#f8fafc; --muted:#94a3b8; --accent:#ef4444; --blue:#38bdf8; --line:#1e293b; }
* { box-sizing:border-box; }
body { margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; background:var(--bg); color:var(--ink); line-height:1.5; }
a { color:var(--blue); text-decoration:none; }
a:hover { text-decoration:underline; }
nav { background:#0b1120; border-bottom:1px solid var(--line); padding:12px 24px; display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:12px; position:sticky; top:0; z-index:10; }
nav .brand { font-weight:800; letter-spacing:0.03em; color:#fff; }
nav .brand span { color:var(--accent); }
nav .links a { margin-left:16px; font-size:0.9rem; font-weight:600; color:#cbd5e1; }
nav .links a:hover { color:#fff; }
main { max-width:1240px; margin:0 auto; padding:28px 20px 60px; }
.hero { background:linear-gradient(135deg,#0f172a,#1e293b); border:1px solid var(--line); border-radius:14px; padding:28px; margin-bottom:24px; }
.hero h1 { margin:0 0 8px; font-size:1.85rem; }
.hero p { margin:0; color:#cbd5e1; max-width:850px; }
.kpis { display:grid; grid-template-columns:repeat(auto-fit,minmax(190px,1fr)); gap:14px; margin:20px 0; }
.kpi { background:var(--card); border:1px solid var(--line); border-radius:10px; padding:16px; }
.kpi small { color:var(--muted); text-transform:uppercase; font-size:0.72rem; letter-spacing:0.05em; display:block; }
.kpi b { font-size:1.5rem; color:#fff; }
.grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(270px,1fr)); gap:16px; }
.card { background:var(--card); border:1px solid var(--line); border-radius:12px; padding:18px; }
.card h3 { margin:0 0 8px; font-size:1.05rem; }
.card img { width:100%; border-radius:8px; border:1px solid var(--line); margin-top:8px; }
.controls { display:flex; gap:10px; flex-wrap:wrap; margin-bottom:16px; }
input[type=search], select { background:#0f172a; color:#fff; border:1px solid #334155; border-radius:8px; padding:8px 12px; font-size:0.9rem; }
input[type=search] { flex:1; min-width:240px; }
.eq-card { background:var(--card); border:1px solid var(--line); border-radius:10px; padding:14px 16px; margin-bottom:12px; }
.eq-card code { color:#93c5fd; font-size:0.82rem; }
.badge { display:inline-block; font-size:0.7rem; padding:2px 7px; border-radius:999px; background:#1e293b; color:#cbd5e1; margin-left:6px; font-weight:600; }
.badge.flag { background:#7f1d1d; color:#fecaca; }
.badge.sb { background:#14532d; color:#bbf7d0; }
table { width:100%; border-collapse:collapse; font-size:0.84rem; background:var(--card); border:1px solid var(--line); border-radius:10px; overflow:hidden; }
th, td { border-bottom:1px solid var(--line); padding:9px 10px; text-align:left; vertical-align:top; }
th { background:#111827; color:#e2e8f0; position:sticky; top:50px; }
footer { text-align:center; color:var(--muted); font-size:0.8rem; padding:24px; border-top:1px solid var(--line); }
"""


def _nav(title: str) -> str:
    return (
        f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'/>"
        f"<meta name='viewport' content='width=device-width,initial-scale=1'/>"
        f"<title>{html.escape(title)} — ammo_mc v{html.escape(__version__)}</title>"
        f"<style>{_SHARED_CSS}</style></head><body>"
        f"<nav><div class='brand'>ammo<span>_mc</span> Scientific Portal v{html.escape(__version__)}</div>"
        f"<div class='links'>"
        f"<a href='index.html'>Overview</a>"
        f"<a href='equations.html'>Equations</a>"
        f"<a href='literature.html'>Literature</a>"
        f"<a href='explainers.html'>Explainers</a>"
        f"<a href='vv_certificate.html'>V&amp;V Certificate</a>"
        f"</div></nav><main>"
    )


_FOOTER = (
    "</main><footer>Engineering estimates based strictly on unclassified peer-reviewed literature &amp; standards "
    "(UNODA IATG, NATO STANAG, ASME V&amp;V 20). Not a substitute for competent-authority safety approvals.</footer>"
    "</body></html>"
)


def _render_equations_page(equations: list[dict[str, Any]]) -> str:
    domains = list(dict.fromkeys(str(r["module"]) for r in equations))
    opts = "".join(f"<option value='{html.escape(d)}'>{html.escape(d)}</option>" for d in domains)
    cards = []
    for eq in equations:
        fid = html.escape(str(eq["formula_id"]))
        mod = html.escape(str(eq["module"]))
        name = html.escape(str(eq["name"]))
        latex = html.escape(str(eq.get("equation_latex") or eq.get("equation_math") or ""))
        code_f = html.escape(str(eq.get("code_form", "")))
        sids = html.escape(str(eq.get("source_id", "")))
        var_u = html.escape(str(eq.get("variables_units", "")))
        badges = ""
        if eq.get("is_flagged"):
            badges += "<span class='badge flag'>FLAG</span>"
        if eq.get("is_sandbox_supported"):
            badges += "<span class='badge sb'>Sandbox 1D/2D</span>"
        hay = html.escape(f"{eq['formula_id']} {eq['module']} {eq['name']} {eq.get('equation_math', '')} {eq.get('source_id', '')}".lower())
        cards.append(
            f"<div class='eq-card' data-domain='{mod}' data-search='{hay}'>"
            f"<div><strong><code>{fid}</code> — {name}</strong>{badges} <span class='badge'>{mod}</span></div>"
            f"<div style='margin:10px 0;padding:8px 12px;background:#0b1120;border-radius:6px;overflow-x:auto;'>\\[{latex}\\]</div>"
            f"<div style='font-size:0.82rem;color:#cbd5e1;'><strong>Variables:</strong> {var_u}</div>"
            f"<div style='font-size:0.8rem;color:#94a3b8;margin-top:4px;'>Code: <code>{code_f}</code> &bull; Sources: <code>{sids}</code></div>"
            f"</div>"
        )
    js = """
<script>
const q = document.getElementById('eqSearch'), d = document.getElementById('eqDomain');
const items = Array.from(document.querySelectorAll('.eq-card'));
function filt() {
  const qv = q.value.trim().toLowerCase(), dv = d.value;
  let shown = 0;
  for (const el of items) {
    const ok = (!dv || el.dataset.domain === dv) && (!qv || el.dataset.search.includes(qv));
    el.style.display = ok ? '' : 'none';
    if (ok) shown++;
  }
  document.getElementById('eqCount').textContent = shown + ' / ' + items.length;
}
q.addEventListener('input', filt); d.addEventListener('change', filt);
</script>
<script>window.MathJax={tex:{inlineMath:[['\\\\(','\\\\)']],displayMath:[['\\\\[','\\\\]']]}};</script>
<script async src='https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-mml-chtml.js'></script>
"""
    return (
        _nav("Equations Compendium")
        + f"<div class='hero'><h1>Governed Scientific Equations ({len(equations)})</h1>"
        + f"<p>Every equation carries units, validity bounds, executable Python binding, and primary-source linkage. "
        + f"Also available as raw Markdown: <a href='SCIENTIFIC_EQUATIONS.md'>SCIENTIFIC_EQUATIONS.md</a>.</p></div>"
        + f"<div class='controls'><input id='eqSearch' type='search' placeholder='Search ID, name, variable, or source (e.g. EA-10, shock, S105)...'/>"
        + f"<select id='eqDomain'><option value=''>All Domains</option>{opts}</select>"
        + f"<span class='badge' id='eqCount' style='align-self:center;'>{len(equations)} / {len(equations)}</span></div>"
        + "".join(cards)
        + js
        + _FOOTER
    )


def _render_literature_page(sources: list[dict[str, Any]]) -> str:
    rows = []
    for s in sources:
        sid = html.escape(str(s["source_id"]))
        yr = html.escape(str(s["year"] or "n/a"))
        cat = html.escape(str(s["category"]))
        title = html.escape(str(s["title"]))
        auth = html.escape(str(s["authors"]))
        doi = str(s.get("doi") or "").strip()
        ref = f"<a href='https://doi.org/{html.escape(doi)}' target='_blank' rel='noopener'>{html.escape(doi)}</a>" if doi else f"<a href='{html.escape(str(s['url']))}' target='_blank' rel='noopener'>Link</a>"
        hay = html.escape(f"{sid} {yr} {cat} {title} {auth} {doi}".lower())
        rows.append(f"<tr data-search='{hay}'><td><strong>{sid}</strong></td><td>{yr}</td><td>{title}<br/><small style='color:#94a3b8;'>{auth}</small></td><td>{cat}</td><td>{ref}</td></tr>")
    js = """
<script>
const q = document.getElementById('litSearch');
const rows = Array.from(document.querySelectorAll('tbody tr'));
q.addEventListener('input', () => {
  const v = q.value.trim().toLowerCase();
  let n = 0;
  for (const r of rows) {
    const ok = !v || r.dataset.search.includes(v);
    r.style.display = ok ? '' : 'none';
    if (ok) n++;
  }
  document.getElementById('litCount').textContent = n + ' / ' + rows.length;
});
</script>
"""
    return (
        _nav("Literature & Sources")
        + f"<div class='hero'><h1>Scientific Literature &amp; Standards ({len(sources)})</h1>"
        + f"<p>CrossRef/OpenAlex audited primary references with 100% module traceability. <a href='ammo_mc_references.bib'>Download BibTeX (.bib)</a>.</p></div>"
        + f"<div class='controls'><input id='litSearch' type='search' placeholder='Search author, title, DOI, or source ID...'/>"
        + f"<span class='badge' id='litCount' style='align-self:center;'>{len(sources)} / {len(sources)}</span></div>"
        + "<table><thead><tr><th>ID</th><th>Year</th><th>Title &amp; Authors</th><th>Domain</th><th>DOI / Link</th></tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table>"
        + js
        + _FOOTER
    )


def build_static_docs_site(
    output_dir: Path | str,
    *,
    fast_vv: bool = True,
    include_explainers: bool = True,
) -> dict[str, Any]:
    """Generate the complete static scientific portal directory for GitHub Pages."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    assets_out = out / "assets"
    assets_out.mkdir(parents=True, exist_ok=True)

    files_written: list[str] = []

    # Copy showcase GIFs if present in repository docs/assets
    repo_assets = Path(__file__).resolve().parents[2] / "docs" / "assets"
    gif_names: list[str] = []
    if repo_assets.is_dir():
        for gif_path in sorted(repo_assets.glob("*.gif")):
            dst = assets_out / gif_path.name
            shutil.copy2(gif_path, dst)
            gif_names.append(gif_path.name)
            files_written.append(f"assets/{gif_path.name}")

    # Write raw Markdown compendium & BibTeX
    (out / "SCIENTIFIC_EQUATIONS.md").write_text(export_equations_markdown(), encoding="utf-8")
    files_written.append("SCIENTIFIC_EQUATIONS.md")
    (out / "ammo_mc_references.bib").write_text(export_literature_bibtex(), encoding="utf-8")
    files_written.append("ammo_mc_references.bib")

    # V&V certificate HTML
    vv_report = run_extended_vv_benchmarks(seed=42, n_mc_v08=2_000 if fast_vv else 25_000)
    (out / "vv_certificate.html").write_text(generate_vv_certificate_html(vv_report), encoding="utf-8")
    files_written.append("vv_certificate.html")

    # Equations & Literature pages
    equations = get_equation_catalog()
    (out / "equations.html").write_text(_render_equations_page(equations), encoding="utf-8")
    files_written.append("equations.html")

    sources = get_literature_catalog()
    (out / "literature.html").write_text(_render_literature_page(sources), encoding="utf-8")
    files_written.append("literature.html")

    # Interactive HTML5 Physics Explainers
    explainer_specs = [
        ("eotvos", "Eötvös East vs. West Lift", "explainer_eotvos.html"),
        ("cuas_lead", "C-UAS Lead & Oblique CFRP Ricochet", "explainer_cuas_lead.html"),
        ("mach_stem", "Airburst Mach-Stem Triple-Point", "explainer_mach_stem.html"),
        ("6dof_epicyclic", "6-DoF Epicyclic Nutation & Spin Stability", "explainer_6dof_epicyclic.html"),
    ]
    exp_cards = []
    if include_explainers:
        for mode, label, fname in explainer_specs:
            res = run_physics_explainer(mode)
            (out / fname).write_text(export_explainer_html(res, aspect="16:9"), encoding="utf-8")
            files_written.append(fname)
            exp_cards.append(
                f"<div class='card'><h3>{html.escape(label)}</h3>"
                f"<p style='color:#94a3b8;font-size:0.86rem;'>{html.escape(str(res['subtitle']))}</p>"
                f"<a href='{fname}'>Launch Interactive HTML5 Player &rarr;</a></div>"
            )
    (out / "explainers.html").write_text(
        _nav("Interactive Explainers")
        + "<div class='hero'><h1>Interactive HTML5 Physics Explainers</h1>"
        + "<p>Zero-CDN solver-backed trajectory, shock, and 6-DoF stability animations with local WebM recording.</p></div>"
        + f"<div class='grid'>{''.join(exp_cards) if exp_cards else '<p>Explainer generation skipped.</p>'}</div>"
        + _FOOTER,
        encoding="utf-8",
    )
    files_written.append("explainers.html")

    # Landing page
    summary = build_literature_audit_summary()
    vv_sum = vv_report["summary"]
    gif_cards = "".join(
        f"<div class='card'><h3>{html.escape(g.replace('_', ' ').replace('.gif', '').title())}</h3>"
        f"<img src='assets/{html.escape(g)}' alt='{html.escape(g)}'/></div>"
        for g in gif_names
    )
    index_html = (
        _nav("Overview")
        + f"<div class='hero'><h1>Ballistics, Dispersion &amp; Counter-UAS Workbench</h1>"
        + f"<p>Open scientific portal for <strong>ammo_mc v{html.escape(__version__)}</strong>: explore {len(equations)} governed equations, "
        + f"{len(sources)} primary literature citations, interactive HTML5 physics explainers, and the live V&amp;V audit certificate.</p></div>"
        + "<div class='kpis'>"
        + f"<div class='kpi'><small>Governed Equations</small><b>{len(equations)}</b></div>"
        + f"<div class='kpi'><small>Interactive Sandboxes</small><b>{len(EQUATION_SANDBOX_SPECS)}</b></div>"
        + f"<div class='kpi'><small>Literature Sources</small><b>{len(sources)} ({summary['doi_sources']} DOIs)</b></div>"
        + f"<div class='kpi'><small>Physics V&amp;V Passed</small><b>{vv_sum['physics_passed']} / {vv_sum['physics_total']}</b></div>"
        + f"<div class='kpi'><small>Workbook Checks</small><b>{vv_sum['workbook_excel_passed']} / {vv_sum['workbook_total']}</b></div>"
        + "</div>"
        + "<div class='grid'>"
        + "<div class='card'><h3>Equations Compendium</h3><p>Filter all 177 LaTeX equations, variables, validity envelopes, and Python symbols.</p><a href='equations.html'>Open Equations &rarr;</a></div>"
        + "<div class='card'><h3>Literature &amp; BibTeX</h3><p>Browse 150 CrossRef/OpenAlex-verified standards, textbooks, and papers.</p><a href='literature.html'>Open Literature &rarr;</a></div>"
        + "<div class='card'><h3>HTML5 Physics Explainers</h3><p>Interactive Eötvös, C-UAS Lead, Mach-Stem, and 6-DoF Epicyclic animations.</p><a href='explainers.html'>Open Explainers &rarr;</a></div>"
        + "<div class='card'><h3>V&amp;V Audit Certificate</h3><p>Inspect B-01..B-30 and V-01a..V-12 verification tolerances and residuals.</p><a href='vv_certificate.html'>Open Certificate &rarr;</a></div>"
        + "</div>"
        + (f"<h2 style='margin-top:28px;'>Animated Physics Gallery</h2><div class='grid'>{gif_cards}</div>" if gif_cards else "")
        + _FOOTER
    )
    (out / "index.html").write_text(index_html, encoding="utf-8")
    files_written.append("index.html")

    return {
        "output_dir": str(out),
        "files_written": sorted(files_written),
        "equations_count": len(equations),
        "sandboxes_count": len(EQUATION_SANDBOX_SPECS),
        "sources_count": len(sources),
        "vv_physics_passed": int(vv_sum["physics_passed"]),
        "vv_physics_total": int(vv_sum["physics_total"]),
    }
