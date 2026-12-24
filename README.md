# Ballistics, Dispersion & Counter-UAS Monte Carlo Workbench (`ammo_mc`)

![CI](https://github.com/travisrcarlson/ballistics-monte-carlo-workbench/actions/workflows/ci.yml/badge.svg)

A physics-grounded stochastic Monte Carlo simulation engine and Streamlit workbench for **artillery/small-arms ballistics**, **multi-barrel & shotgun dispersion**, **3D target drone vulnerability**, **verified scientific provenance**, and a **4-Stage Counter-UAS (C-UAS) Multi-Shotgun Turret Engineering Suite**.

> **GOVERNANCE & USE LIMITATION NOTICE:**
> Models and estimators herein are for engineering analysis, range safety planning, and academic research based strictly on unclassified, peer-reviewed literature and standards (IATG, STANAG, McCoy, Lowry-Journée, BRL). All bundled munition presets represent NOTIONAL generic class archetypes.

### 🎬 Interactive Visual Physics Explainer Gallery (`v2.8`)

| Eötvös East vs. West Lift (`eb_10`) | C-UAS 3D Lead & Oblique CFRP Ricochet | Airburst Mach-Stem Triple-Point (`UFC 3-340-02`) | 6-DoF Epicyclic Nutation & Stability (`STANAG 4355`) | Drone Intercept & Dead-Drone Carry (`CU-12`) |
| :---: | :---: | :---: | :---: | :---: |
| ![Eötvös East vs West Duel](docs/assets/eotvos_duel.gif) | ![C-UAS Lead and Shot-Cloud](docs/assets/cuas_lead_shotcloud.gif) | ![Airburst Mach-Stem Blast](docs/assets/mach_stem_blast.gif) | ![6-DoF Epicyclic Nutation](docs/assets/epicyclic_6dof.gif) | ![Drone Intercept Killchain](docs/assets/drone_intercept_killchain.gif) |

---

## 🌟 Key Capabilities

### 1. 3-Tier App Simplicity (`Simple / Standard / Expert`), Mission Card & Counter-UAS 4-Stage Workflow
- **3-Tier Interface Simplicity + 1-Screen Drone Defense Mission Card (`v2.7`–`v3.1`)**: Switch seamlessly between **`Simple`** (Mission Quick — streamlined 3-item top nav, compact **1-Screen Drone Defense Mission Card**, and 4 core drone tools), **`Standard`** (full engineering workbench across all 6 domains & 4 C-UAS stages), and **`Expert`** (all error budgets, FMEA overrides, aero diagnostics & equations). The Mission Card pairs **dead-drone ballistic carry & $R_{\text{min,safe}}$**, **7 physics-backed effectors** (12G Multi-Shotgun, Smart-Optic Rifle, 30mm AHEAD Airburst, PN Kinetic Interceptor Drone, 15 kW HEL Laser with Fried/Rytov/blooming, Friis RF/EW Jammer, and **25 GW High-Power Microwave (HPM)**), **multirotor acoustics (`CU-15`) & EO/IR TTP + Swerling radar (`SE-17`–`SE-21`)**, **13 modern 2025–2026 drone threat profiles** (including fiber-optic FPV, Group 2 delta-wing OWA, cruciform X-wing, foam wing & redundant hexacopter), **moving-convoy OTM & zenith blind-cone check**, and 1-click **ATAK/WinTAK CoT XML** export.
- **Interactive "How It Works" Visual Physics Explainer Studio v2 (`?wb=explainer`)**: High-contrast **Monochrome + Crimson-Red** trajectory visualizer & zero-CDN animated **16:9 / 9:16 HTML5 + GIF + client-side WebM (`MediaRecorder`)** exporter across **8 solver-backed mechanisms**: **Eötvös East-vs-West lift**, **Coriolis Hemisphere deflection**, **STANAG 4355 Magnus spin drift**, **C-UAS shot-cloud / 3D lead / oblique CFRP ricochet**, **Transonic Bow-Shock Wave-Drag Wall (`Singh 2022`)**, **Airburst Mach-Stem Triple-Point Coalescence**, **6-DoF Epicyclic Nutation & Spin Stability (`Sg < 1` tumble)**, and **Drone Intercept & Dead-Drone Carry Cutoff (`CU-12`)**.
- **Defence Research, Systems Engineering & Scientific Reporting Suite (`?wb=reports`, `v3.1`)**: Generate print-ready **6-page ISO A4 (default) or US Letter white-background technical PDFs** (with cached pre-rendered vector figure reuse for faster export) with classification/distribution markings, compilable **`article`, `IEEEtran`, or `nato_sto` LaTeX manuscripts + auto-scoped BibTeX**, **9-sheet (or 10-sheet w/ `Capability_Matrix`) live-formula Excel Engineering Dossiers (`.xlsx`)**, **5 publication-grade 300-DPI colorblind-safe Okabe–Ito vector figures**, **live-solver Monte Carlo propagation & central finite-difference JCGM 100 (GUM) error budgets** (with exact **Student-$t$ $U_{95,t}$** coverage), **7-architecture TOPSIS multi-criteria trade-offs with Pareto screening**, **156-cell Threat × Weather × Attack Capability Gap Matrix (`13 × 4 × 3`)**, **Rev A vs. Rev B Engineering Dossier Comparator**, **Minimum-SWaP-C Mitigation Optimizer ("Close the Red Cells")**, **Hughes–Armstrong swarm salvo attrition**, **quantitative FMEA / ALARP safety cases**, **ASME V&V 20 credibility pedigrees (`V1`–`V4`)**, and deterministic **SHA-256 Reproducibility Bundles (`.zip`)**.
- **Scientific Literature, V&V Certificates & Paper-Grounded Priors (`v2.2`–`v3.1`)**: Full CrossRef/OpenAlex **150-source** citation audit (`S01`–`S150`, **93 DOIs**, 100% traceability), **`177` governed LaTeX & executable equations** (adding **Johnson/NVTherm TTP EO-IR `SE-17`, thermal contrast/NETD SNR `SE-18`, Marcum Case 0 & Swerling Case 1/3 radar `SE-19`/`SE-20`, two-ray multipath `SE-21`, blast-wall diffraction `TB-18`, confined quasi-static pressure `TB-19`, ground-shock PPV `TB-20`, Le Duc interior ballistics `IB-11`, dynamic stability `EB-18`, and Fay–Riddell stagnation heating `EA-12`**, with **115 interactive 1D/2D trade-surface sandboxes**), **25 provenance-verified empirical priors (`EP-01`–`EP-25`)**, **52 core V&V checks (`B-01..B-30` + `V-01a..V-12`)**, and **110/110 canonical C-UAS workbook oracles**. See the full [**Scientific Equations & Literature Compendium**](docs/SCIENTIFIC_EQUATIONS.md).
- **v2.1 Scientific Rigor, Epistemic UQ, Doctrine Lab & Surrogate Pareto**: Every C-UAS stage carries **`V1`–`V4` weakest-link verification depth grading**, inline contextual **Counter-Evidence & Open Gaps** disclosures, **nested L0/L1 epistemic P5–P95 bands + Morris & Sobol global sensitivity**, **closing-target Usable Engagement Windows `[R_min_safe, R_max]`** with wreck carry-on inertia, **Interactive Engagement Doctrine Lab (Simultaneous, Ripple, Wilkening SLS, Whistler SAS + Gittins WTA)**, **True 3-DoF RK4 trajectory / altitude / log-law wind / iterative 3D lead solver / UXO carry-on GIS overlays**, **SHA-256 JSON/YAML Scenario & Provenance Manifests**, and a **pure-SciPy Matérn-5/2 GP Surrogate Pareto Optimizer**.
- **Stage 1 — Multi-Shotgun Array Designer, Hardware SWaP-C/OTM, 3D `.stl` CAD Ray-Cast & Muzzle-Plate CAD (`?wb=cuas&mod=array`)**:
  - Flexible muzzle mount geometries (`circular`, `grid`, `concentric`, `honeycomb`, `fan_horizontal`, `fan_vertical`, `v_shape`, and custom `(Y, Z, choke)` coordinates), homogeneous or **hybrid dual-ring mixed-load barrels**, convergent/parallel/splay/staggered pointing, ripple schedules, 3-axis Euler drone cross-section projection ($\psi, \theta, \phi$), **vectorized batch pellet impact kinematics**, **Recht-Ipson oblique ricochet $V_{50}(\theta)$ cutoff**, **short-range shot-cup/wad separation**, **watertight ASCII/binary `.stl` drone CAD mesh ray-casting**, and a **global High-Fidelity Physics Mode sidebar toggle** synced across Stages 1–4.
  - **Custom Drone & Custom Shell Builders**: Define custom quadcopter, hexacopter, octocopter, or fixed-wing threat geometries/lethality thresholds and custom pellet materials/diameters/charges/40-yd pattern percentages with JSON preset round-tripping.
  - **Effective Range ($R_{80}$ / $R_{50}$), Hardware SWaP-C, OTM Stabilization, Bolt-Shear FEA & 2D/3D CAD**: Compute single-load and multi-load $P_{\text{kill}}(R)$ curves, 2D crossing-speed $\times$ slant-range contours, full sub-assembly mass/inertia/servo power/BOM estimates, bolt-shear & ligament FEA sanity checks, off-road UGV/4×4 gyro stabilization envelopes, and 1-click **AutoCAD `.dxf`, `.svg`, and extruded 3D `.stl` muzzle-clamp manufacturing files**.
- **Stage 2 — Tracking, Swarms, Airburst & Structural Recoil**:
  - **Closed-Loop FCS & Evasive Drones (`?wb=cuas&mod=fcs`)**: Radar / EO-IR / Fused $\alpha\text{-}\beta\text{-}\gamma$ Kalman lead prediction, servo slew/acceleration limits, and sinusoidal/corkscrew/pop-up jink evasion.
  - **Multi-Drone Swarm Saturation (`?wb=cuas&mod=swarm`)**: Timeline budgets, priority policies, sub-salvo allocation, and reload endurance.
  - **Advanced Payloads & Programmable Airburst (`?wb=cuas&mod=payloads`)**: Lead #4 Buckshot, Steel T-Shot, Bismuth BB, Tungsten Super-Shot (TSS), Duplex, Saboted Flechettes, and time-fuzed airburst canisters.
  - **Turret Recoil, Gimbal Loads & Constrained Pareto Optimizer (`?wb=cuas&mod=recoil`)**: 2nd-order recoil buffers, 2-axis gimbal walk ODEs, and structural-limit-constrained optimization.
- **Stage 3 — Safety Envelopes, Kill Chain, Site Defense & 3D Raid**:
  - **Elevated-Fire Pellet Fallout, Acoustic Blast & Urban Collateral Safety (`?wb=cuas&mod=sdz`)**: Vectorized 3-DoF missed-pellet ballistics with ISA 1976 atmosphere, directional 140/165/175 dB muzzle-blast contours, friendly direct-fire danger cones, falling-pellet KE tiers (`Lethal >15 J`..`Safe <0.5 J`), and urban clearance verdicts.
  - **Multi-Sensor Acquisition & Kill-Chain Timeline (`?wb=cuas&mod=kill_chain`)**: Aspect-RCS Ku-band radar, weather-attenuated EO/IR, acoustic array, and passive RF/C2 ESM (`0 m` vs fiber-optic threats).
  - **Multi-Turret Site Defense, DEM Terrain LOS Masking & GIS Map (`?wb=cuas&mod=site_defense`)**: Custom turret/obstacle/NFZ builder, synthetic/uploaded CSV & `.asc` / live Open-Meteo SRTM DEM ridge masking, terrain-adjusted Fallout SDZs, and GeoJSON/KML export.
  - **Unified Dynamic 3D Tactical Raid & Intercept Replay (`?wb=cuas&mod=raid`)**: Time-stepped 3D cooperative multi-turret battlespace supporting heterogeneous mixed swarm packages, optional outer layered effectors (`RF Jammer`, `HPM Screen`, `35mm Airburst`), and animated 3D ripple shot-stringing replay.
- **Stage 4 — Trade Studies, Closed-Loop Test Recalibration, Autonomy & Briefings**:
  - **A/B Comparator, Layered Defense & Sensitivity Tornado (`?wb=cuas&mod=comparator`, `sensitivity`)**: Multi-criteria scorecard, paired Outer Soft/Hard-Kill vs Inner Multi-Shotgun waves, and one-at-a-time Tornado sweeps.
  - **Sustained Logistics, Scenario Library & Briefings (`.html`, `.pdf`, `.pptx`)**: Thermal cook-off margins, `$/Kill`, SQLite Scenario Library save/diff, multi-page PDF + 16:9 PowerPoint decks (including evolved Nash ML scorecard, Empirical Calibration Certificate, and Scientific V&V / Live SPRT slides).
  - **Closed-Loop Test Recalibration, Native Range-Instrument Auto-Import, 4-Fiducial Photo Rectification & Scientific V&V (`?wb=cuas&mod=calibration`)**: Organized into **4 clean workflow pillars** (`Ballistics & Range Instruments`, `Targets, Flight Tracks & Hardware`, `Digital Twin, Drift & Test Planner`, `Scientific V&V, UQ & Live SPRT`). Supports native auto-detection & ingestion for **LabRadar CSV**, **Garmin Xero C1 Pro (`.csv`/`.xlsx`)**, **Kestrel LiNK**, and **PX4/ArduPilot flight logs**, printable **4-fiducial checkerboard target board PDF** with pure-NumPy corner auto-detection & DLT rectification, **interactive Live Range-Day Wald SPRT tap-tracker** with exact Clopper-Pearson confidence intervals, ASME V&V 20 blind holdout validation, Ferson-Oberkampf AVM, and 2-loop LHS epistemic UQ P-boxes.
  - **Adversarial Red-vs-Blue Competing Monte Carlo, RL Fire Control & Live HIL Inspector (`?wb=cuas&mod=adversarial`)**: Co-evolve homogeneous or hybrid dual-ring shotgun platforms against evasive drone threats under calibrated/weather/OTM CVaR-20% uncertainty using Gaussian Process (Matérn-5/2) Bayesian surrogates and exact LP Nash equilibria. Includes **Antithetic ES Dynamic Shot-by-Shot RL Fire Control**, **Live Millisecond HIL Policy Telemetry Replay**, **Multi-Turret 3D Battlespace Co-Evolution** (with 1-click Raid handoff), and **Interactive "Beat the AI" Duel Root-Cause Attribution**.

### 2. Multi-Stage Exterior, Interior & IATG Safety Engine (Dedicated Workbenches)
- **Stages 0–8 Ballistics Pipeline**: Lumped-parameter STANAG 4367 interior ballistics, L0–L3 exterior trajectories (3-DoF + STANAG 4355 Modified Point Mass with spin/Coriolis drift + terrain), McCoy MCDRAG (Mach 0.5–5.0), fuze reliability & Beta epistemic UXO estimation, Kingery-Bulmash blast, Gurney/Mott fragmentation, Carleton SSPK, and two-loop epistemic/aleatory UQ (LHS, Sobol, MC).
- **UNODA IATG 01.80 / 02.20 Safety Workbench**: Quantity-Distance (`PBD`, `PTRD`, `IBD`, `VBD`, `TB-15`), `TB-10` brick-house structural damage, `TB-11` Swiss glazing, `TF-10`/`TF-14` stack/RC debris, `TB-13` Axelsson thoracic biomechanics, propellant aging (`AOP-48`), and KML/CZML GIS export.

---

## 📐 Core Governing Equations & Scientific Library (`150` Equations • `120` Sources)

Every governing equation in `ammo_mc` is registered via `@register_formula` with its mathematical LaTeX expression, validity bounds, and primary citation in the [**Full 150-Equation LaTeX Compendium**](docs/SCIENTIFIC_EQUATIONS.md):

1. **STANAG 4355 Modified Point-Mass Motion (`EB-05` / `S13`)**:
   $$\frac{d\mathbf{u}}{dt} = \mathbf{DF} + \mathbf{LF} + \mathbf{MF} + \mathbf{g} - 2\,\boldsymbol{\Omega}\times\mathbf{u}$$
2. **Singh et al. (2022) Universal Compressible-Rarefied Sphere Drag (`EA-04` / `S105`)**:
   $$C_d(\mathrm{Re}, M) = \left[C_{d,c}(\mathrm{Re}_s, M) - C_{d,\mathrm{fm}}(s)\right]\phi(\mathrm{Kn}_s) + C_{d,\mathrm{fm}}(s)$$
3. **Rankine–Hugoniot Normal Shock Jump (`EA-08` / `S11; S27`)**:
   $$\frac{p_2}{p_1} = 1 + \frac{2\gamma}{\gamma+1}(M^2 - 1), \quad \frac{\rho_2}{\rho_1} = \frac{(\gamma+1)M^2}{2 + (\gamma-1)M^2}$$
4. **Kingery–Bulmash Hemispherical Surface Burst Polynomial (`TB-03` / `S02; S03`)**:
   $$T = \log_{10} Z, \quad U = K_0 + K_1 T, \quad \log_{10} Y = \sum_{i} C_i U^i \quad \left(Z = \frac{R}{W^{1/3}}\right)$$
5. **Wen (2000) CFRP Composite Ballistic Limit (`CU-04` / `S92; S106`)**:
   $$V_{50} = \frac{\pi \Gamma \sqrt{\rho_t \sigma_e}\,D^2 T}{4 m_p} + \sqrt{\left(\frac{\pi \Gamma \sqrt{\rho_t \sigma_e}\,D^2 T}{4 m_p}\right)^2 + \frac{\pi \Gamma \sigma_e D^2 T}{2 m_p}}$$
6. **Rotor Blade-Pass Micro-Doppler Coherent Range Gain (`SE-03` / `S46; S108`)**:
   $$v_{\mathrm{tip}} = \frac{2\pi R_{\mathrm{rot}}\,\mathrm{RPM}}{60}, \quad \Delta f_{\mathrm{mD}} = \frac{4 v_{\mathrm{tip}}}{\lambda}, \quad g_R = 10^{\Delta\mathrm{SNR}_{\mathrm{dB}}/40}$$
7. **Forrestal–Frew Concrete Cavity-Expansion Penetration (`CU-08` / `S73; S111; S118`)**:
   $$P = 4a + \frac{M}{2\pi a^2 N^*\rho}\ln\!\left(1 + \frac{N^*\rho V_1^2}{S f_c^\prime}\right), \quad S = 82.6\,(f_{c,\mathrm{MPa}}^\prime)^{-0.544}$$
8. **Wald (1945) Sequential Probability Ratio Test (`VV-03` / `S86`)**:
   $$\Lambda_n = d \ln\!\frac{p_1}{p_0} + (n-d)\ln\!\frac{1-p_1}{1-p_0}, \quad \ln\!\left(\frac{\beta}{1-\alpha}\right) < \Lambda_n < \ln\!\left(\frac{1-\beta}{\alpha}\right)$$

---

## ☁️ Deploying to Streamlit Community Cloud

See [DEPLOYMENT.md](DEPLOYMENT.md) for full Streamlit Community Cloud & FastAPI production deployment notes.
1. Connect repository `travisrcarlson/ballistics-monte-carlo-workbench` (branch `main`, main file path `streamlit_app.py`) on `share.streamlit.io`.
2. **Access Password**: `src/ammo_mc/auth.py` enforces rate-limited password verification via `st.secrets["APP_PASSWORD"]` → `AMMO_MC_PASSWORD` environment variable → salted `PBKDF2-HMAC-SHA256` fallback digest (zero plaintext secrets stored in Git). Set `APP_PASSWORD = "..."` under **App settings → Secrets**.

---

## 🚀 Local Quick Start

```bash
# Install in editable mode (including pytest/httpx dev tools)
pip install -e ".[dev]"

# Launch the password-gated Streamlit workbench locally
streamlit run streamlit_app.py

# Or launch both Streamlit Workbench (:8501) and FastAPI (:8000) via Docker Compose
docker compose up --build
```

### CLI & FastAPI REST Server

```bash
# Legacy ballistics & validation
ammo-mc simulate --preset NOTIONAL-AR-01 --fidelity L2 --trials 200
ammo-mc validate

# Counter-UAS CLI workflows (kill-chain, GIS exports, A/B comparator, layered, unified-raid, sweep, literature)
ammo-mc cuas kill-chain --fiber-optic
ammo-mc cuas site-defense --out-geojson exports/site.geojson --out-kml exports/site.kml
ammo-mc cuas compare-ab --out-csv exports/scorecard.csv
ammo-mc cuas layered --outer rf_gnss_jammer --fo-frac 0.30
ammo-mc cuas unified-raid --terrain rolling_hills_fob --drones 12
ammo-mc cuas sweep --param speed --start 15 --stop 40 --steps 6
ammo-mc cuas adversarial --generations 5 --episodes 18 --hybrid --robust --out-csv exports/adversarial_dataset.csv
ammo-mc cuas rl-policy --generations 10 --barrels 8 --hybrid
ammo-mc cuas battlespace-ml --terrain rolling_hills_fob --generations 2
ammo-mc cuas track-replay --scenario evasive_fpv_dive --barrels 6
ammo-mc cuas swap-c --barrels 8 --layout concentric --out-dxf exports/muzzle_plate.dxf --out-stl exports/muzzle_plate.stl
ammo-mc cuas wizard --drone fpv_quad_small --range-m 45 --mount light_ugv
ammo-mc cuas calibrate-twin --drone fpv_quad_small --range-m 45 --save-name Proto-V2
ammo-mc cuas safety-envelope --barrels 6 --elevation 35 --env urban_permissive
ammo-mc cuas hil-trace --scenario evasive_fpv_dive --dt-ms 100
ammo-mc cuas salvo-brackets --n-shots 4
ammo-mc cuas engagement-window --speed 25 --altitude 15 --drone-class fpv_cfrp
ammo-mc cuas rigor-check --ammo 12G_NO4_BUCK_C_UAS --barrels 6
ammo-mc cuas workbook-vv
ammo-mc cuas curated-priors --domain v50_cfrp
ammo-mc cuas paper-priors
ammo-mc explainer --mode eotvos --aspect 9:16 --out-html exports/eotvos_reel.html
ammo-mc explainer --mode mach_stem --out-gif docs/assets/mach_stem_blast.gif
ammo-mc cuas micro-doppler --blades 3 --rpm 12000 --json
ammo-mc cuas urban-canyon --width 16 --json
ammo-mc literature --workbench cuas
ammo-mc literature-audit
ammo-mc equations --domain "Compressible aero & shock physics" --json
ammo-mc equations --formula-id EA-08 --eval-json '{"mach": 2.0}'
ammo-mc equations --formula-id EA-10 --sweep-2d mach,wedge_deg --json
ammo-mc build-site --out-dir _site --fast

# FastAPI REST server (/cuas/calibrate/*, /cuas/cad/stl, /physics/explainer/{mode}, /formulas, /formulas/{id}, /formulas/evaluate, /formulas/compendium/markdown, /cuas/micro-doppler, /cuas/urban-canyon, /cuas/acoustic-refraction)
# Optional Bearer / X-API-Key guard: set AMMO_MC_API_REQUIRE_AUTH=true and AMMO_MC_PASSWORD=<secret>
uvicorn ammo_mc.api:app --reload
```

---

## 🧪 Testing & Continuous Integration

Run the full test suite (all unit, calculator, Knowledge Base `V-01a..V-12`, 3D visualization, C-UAS turret, and authentication tests):

```bash
pytest
```

GitHub Actions (`.github/workflows/ci.yml`) runs syntax verification and `pytest` automatically on every push and pull request to `main`.

---

## 📁 Repository Layout

```text
.
├── .github/workflows/ci.yml    # GitHub Actions CI (pytest + py_compile)
├── .streamlit/config.toml      # Dark-mode & headless server defaults
├── requirements.txt            # Streamlit Community Cloud runtime dependencies
├── streamlit_app.py            # Cloud & local root Streamlit entrypoint
├── DEPLOYMENT.md               # Streamlit Cloud & FastAPI deployment guide
├── pyproject.toml              # Package metadata and dependencies
├── Ammunition Monte Carlo Knowledge Base.xlsx
├── src/ammo_mc/
│   ├── data_tables/            # Knowledge Base JSON tables (120 sources, 143 formulas, provenance map)
│   ├── auth.py                 # Rate-limited password verification (Secrets / Env / PBKDF2)
│   ├── equations_library.py    # 47 Extended Governing Equations (EA/CU/SE/FC/VV) & 56 1D/2D Sandboxes
│   ├── site_builder.py         # Static GitHub Pages Scientific Portal & HTML5 Explainer Builder
│   ├── literature.py           # Scientific Literature Catalog, Provenance & BibTeX/CSV/Markdown Exporters
│   ├── terrain_dem.py          # DEM Terrain Grids, 3D Ridge LOS Masking & Slope Fallout SDZ
│   ├── cuas_defense.py         # 5-module C-UAS FCS, swarms, airburst, recoil & SDZ
│   ├── cuas_mission.py         # Kill chain, site defense, 3D replay, logistics, JSON & HTML reports
│   ├── cuas_analytics.py       # A/B comparator, layered defense, GeoJSON/KML & Tornado sensitivity
│   ├── cuas_raid.py            # Unified Dynamic 3D Cooperative Multi-Turret Raid Simulator (Heterogeneous & Layered)
│   ├── cuas_adversarial.py     # Competing Monte Carlo Co-Evolution, Hybrid/Robust & GP ML Protection Optimizer
│   ├── cuas_rl_policy.py       # Dynamic Shot-by-Shot Neural Fire-Control Policy (Antithetic ES Trainer)
│   ├── cuas_battlespace_ml.py  # Multi-Turret 3D Battlespace & Mixed Swarm Co-Evolution Engine
│   ├── cuas_track_replay.py    # Recorded ENU / GPS-MAVLink / PX4-ArduPilot Track Engagement Replay Engine
│   ├── cuas_hardware.py        # SWaP-C Estimator, On-the-Move Gyro Stabilization, Bolt-Shear FEA & DXF/SVG/STL CAD
│   ├── cuas_calibration_twin.py # Closed-Loop Multi-Range/Fiducial-Photo/Bayesian/Bench Calibration & Persistent SQLite Digital Twin
│   ├── cuas_scientific_vv.py   # ASME V&V 20 Holdout, UQ P-Boxes, Live Wald SPRT, E-01..E-06 & Native Instrument Parsers
│   ├── cuas_safety_envelope.py # Directional Muzzle-Blast Acoustic Contours, Friendly Cone & Urban Collateral Safety
│   ├── cuas_wizard.py          # 3-Click Turret Sizing Wizard & Beat-the-AI Duel Root-Cause Diagnostics
│   ├── calibration.py          # Field-Test Pattern, Chronograph & Exterior Drag Form-Factor Fitting
│   ├── scenario_library.py     # SQLite Persistent Scenario Library (Save / Load / Diff / JSON Sync)
│   ├── briefing_export.py      # Multi-Page Landscape PDF (incl. Scientific V&V), Spec Sheet PDF & 16:9 PPTX Engine
│   ├── small_arms_pkg/         # Vectorized small-arms, oblique ricochet, STL ray-cast & range/speed envelopes (+ small_arms.py)
│   ├── vis_3d_pkg/             # Modular 3D/2D WebGL Plotly builders (+ facade vis_3d.py)
│   ├── vis_cuas*.py            # C-UAS mission, analytics, range/heatmap, raid, calibration, adversarial & V&V visualizations
│   ├── streamlit_app.py        # Contextual 6-domain workbench router & Global HF Physics / Digital Twin toggles
│   ├── ui/cuas_pkg/            # Modular 4-stage C-UAS UI package (+ facade ui/cuas.py)
│   └── ...                     # Core Stages 0–8 ballistics, IATG, V&V certificates, API & CLI modules
└── tests/                      # Automated pytest verification suites
```
