# Scientific Equations & Literature Library Compendium (`ammo_mc`)

> **Registry Scope:** **177** governed equations across **17** engineering domains • **150** primary literature & standards citations (`93` peer-reviewed DOIs, `100%` traceability coverage) • Flagged equations: `TB-12, TF-12, TP-01`

> **GOVERNANCE & USE LIMITATION:** Models and estimators herein are engineering approximations anchored to unclassified peer-reviewed literature and international standards (UNODA IATG, NATO STANAG, ASME V&V 20, DoD/Army). Flagged equations (`TB-12`, `TF-12`, `TP-01`) carry explicit primary-source governance notices and cannot serve as the sole basis of a safety-distance output.

## Table of Contents

- [Interior ballistics (11)](#interior-ballistics)
- [Exterior ballistics (18)](#exterior-ballistics)
- [Fuze & reliability (7)](#fuze-reliability)
- [Delivery accuracy (9)](#delivery-accuracy)
- [Terminal - blast (19)](#terminal-blast)
- [Terminal - thermal (1)](#terminal-thermal)
- [Terminal - fragmentation (16)](#terminal-fragmentation)
- [Terminal - penetration (8)](#terminal-penetration)
- [Target vulnerability (8)](#target-vulnerability)
- [MC statistics (8)](#mc-statistics)
- [MC numerics (2)](#mc-numerics)
- [Compressible aero & shock physics (12)](#compressible-aero-shock-physics)
- [C-UAS ballistics & armor terminal effects (13)](#c-uas-ballistics-armor-terminal-effects)
- [Sensors, radar, optics & EW (21)](#sensors-radar-optics-ew)
- [Fire control, doctrine & surveillance (8)](#fire-control-doctrine-surveillance)
- [Statistical V&V, sensitivity & surrogates (13)](#statistical-v-v-sensitivity-surrogates)
- [C-UAS & advanced terminal mechanics (3)](#c-uas-advanced-terminal-mechanics)
- [Bibliography & Primary Sources Appendix (`S01`–`S150`)](#bibliography--primary-sources-appendix-s01s150)

---

## Interior ballistics

### `IB-01` — Vieille / Saint Robert burning law

$$
r = \beta \, p^{\alpha}
$$

- **Variables & Units:** r burn rate (m/s); p chamber pressure (Pa); beta (m/s/Pa^alpha); alpha pressure exponent (-)
- **Code Form:** `r = beta * p**alpha`
- **Validity & Assumptions:** Quasi-steady burning; beta, alpha from closed-vessel tests per propellant lot
- **Monte Carlo / Solver Role:** Sample beta (lot-to-lot); temperature-dependent beta
- **Primary Sources:** `S30; S26` | **Status:** `STD-FORM`

### `IB-02` — Form function (fraction of charge burnt)

$$
z = \kappa \phi \left(1 + \lambda \phi + \mu \phi^2\right), \quad \frac{d\phi}{dt} = \frac{r}{e_1}
$$

- **Variables & Units:** z mass fraction burnt; phi burnt web fraction; e1 half-web (m); kappa, lambda, mu grain-shape constants
- **Code Form:** `z = kap*phi*(1 + lam*phi + mu*phi**2); dphi_dt = r/e1`
- **Validity & Assumptions:** Geometric burning; constants from grain geometry (single, 7-perf, 19-perf, etc.)
- **Monte Carlo / Solver Role:** Sample web tolerance
- **Primary Sources:** `S26; S28` | **Status:** `STD-FORM`

### `IB-03` — Noble-Abel equation of state

$$
p \left(V_g - \eta C z\right) = C z F
$$

- **Variables & Units:** F impetus (J/kg) = R*T0/M; eta covolume (m3/kg); C charge mass (kg); V_g gas volume (m3)
- **Code Form:** `p = C*z*F / (V_g - eta*C*z)`
- **Validity & Assumptions:** Real-gas covolume correction; uniform gas
- **Monte Carlo / Solver Role:** Sample F (lot), C (charge weight tolerance)
- **Primary Sources:** `S26; S28` | **Status:** `STD-FORM`

### `IB-04` — Resal energy equation (lumped)

$$
p\left[V_0 + A x - \frac{C}{\rho_p}(1 - z) - \eta C z\right] = F C z - (\gamma - 1)\left(\frac{1}{2} m_e v^2 + E_{\mathrm{loss}}\right)
$$

- **Variables & Units:** V0 chamber volume (m3); A bore area (m2); x travel (m); rho_p propellant density (kg/m3); gamma ratio of specific heats; m_e effective mass (kg); E_loss heat/friction/engraving (J)
- **Code Form:** `p = (F*C*z - (gam-1)*(0.5*m_e*v**2 + E_loss)) / (V0 + A*x - (C/rho_p)*(1-z) - eta*C*z)`
- **Validity & Assumptions:** Lumped-parameter (STANAG 4367 type); add shot-start pressure & resistance
- **Monte Carlo / Solver Role:** Couples with IB-01..05; integrate to muzzle
- **Primary Sources:** `S28; S26; S29` | **Status:** `STD-FORM`

### `IB-05` — Projectile equation of motion & Lagrange gradient

$$
m_p \frac{dv}{dt} = A (p_{\mathrm{base}} - p_{\mathrm{res}}), \quad p_{\mathrm{mean}} = p_{\mathrm{base}}\left(1 + \frac{C}{3 m_p}\right), \quad p_{\mathrm{breech}} = p_{\mathrm{base}}\left(1 + \frac{C}{2 m_p}\right)
$$

- **Variables & Units:** p_res bore resistance (Pa); m_p projectile mass (kg)
- **Code Form:** `dv_dt = A*(p_base - p_res)/m_p; p_base = p_mean/(1 + C/(3*m_p)); p_breech = p_base*(1 + C/(2*m_p))`
- **Validity & Assumptions:** Lagrange assumption (uniform gas density, linear velocity profile)
- **Monte Carlo / Solver Role:** Outputs max pressure (safety) and MV
- **Primary Sources:** `S26; S29` | **Status:** `STD-FORM`

### `IB-06` — Muzzle energy & ballistic efficiency

$$
E_m = \frac{1}{2} m_p v_m^2, \quad \eta_{\mathrm{IB}} = \frac{E_m}{C F / (\gamma - 1)}
$$

- **Variables & Units:** v_m muzzle velocity (m/s)
- **Code Form:** `E_m = 0.5*m_p*v_m**2; eff = E_m/(C*F/(gam-1))`
- **Validity & Assumptions:** -
- **Monte Carlo / Solver Role:** Sanity check of IB model
- **Primary Sources:** `S26` | **Status:** `STD-FORM`

### `IB-07` — Propellant temperature correction to MV (firing-table method)

$$
\mathrm{MV}(T) = \mathrm{MV}_{\mathrm{std}} + \frac{d\mathrm{MV}}{dT}\,(T_{\mathrm{prop}} - T_{\mathrm{std}})
$$

- **Variables & Units:** T_std = 70 F (21.1 C) standard propellant temperature; k_T from firing table Table E (m/s per deg)
- **Code Form:** `mv = mv_std + k_T*(T_prop - T_std)`
- **Validity & Assumptions:** Linearised; use tabulated non-linear Table E values when available
- **Monte Carlo / Solver Role:** Sample T_prop per occasion (shared by rounds stored together)
- **Primary Sources:** `S31; S32` | **Status:** `VERIFIED-SRC (standard temp & Table E method); k_T values are user data`

### `IB-08` — Muzzle-velocity error budget

$$
\sigma_{\mathrm{MV}}^2 = \sigma_{\mathrm{lot}}^2 + \sigma_{\mathrm{wear}}^2 + \sigma_{\mathrm{temp}}^2 + \sigma_{\mathrm{rr}}^2
$$

- **Variables & Units:** Components in m/s
- **Code Form:** `sig_mv = sqrt(s_lot**2 + s_wear**2 + s_temp**2 + s_rr**2)`
- **Validity & Assumptions:** Independent components; lot & wear are bias (per occasion), rr is per round
- **Monte Carlo / Solver Role:** Defines bias vs random split for DA-01
- **Primary Sources:** `S32; S36` | **Status:** `STD-FORM`

### `IB-09` — Lawton (2001) Arrhenius thermo-chemical gun barrel erosion

$$
E_r = A_e \exp\!\left(-\frac{E_a}{R\,T_{\max}}\right) t_{\mathrm{eff}}, \quad N_{\mathrm{life}} = \frac{w_{\mathrm{condemn}}}{E_r}
$$

- **Variables & Units:** T_max peak bore surface temp (K); t_eff exposure duration (ms); E_a activation energy (J/mol); E_r wear per round (um)
- **Code Form:** `ib_09_lawton_barrel_erosion(t_max_k=1150.0, t_eff_ms=2.5, e_act_j_mol=78000.0, a_coeff_um_ms=1450.0, condemn_wear_mm=1.25)`
- **Validity & Assumptions:** Steel bore thermo-chemical erosion controlled by Arrhenius diffusion/reaction kinetics (Lawton 2001)
- **Monte Carlo / Solver Role:** Estimates cumulative bore erosion and remaining barrel life in sustained-fire C-UAS logistics MC
- **Primary Sources:** `S127` | **Status:** `VERIFIED-SRC`

### `IB-10` — Combined convective & Stefan-Boltzmann radiative barrel cooling

$$
\frac{\mathrm{d}T}{\mathrm{d}t} = -\frac{A_s}{m\,c_p}\left[h(T - T_\infty) + \varepsilon\,\sigma_{\mathrm{SB}}(T^4 - T_\infty^4)\right]
$$

- **Variables & Units:** T barrel temp (C/K); T_inf ambient (C/K); h convective coeff (W/m^2K); eps emissivity; A_s surface area (m^2)
- **Code Form:** `ib_10_barrel_convective_radiative_cooling(temp_c=140.0, ambient_c=22.0, barrel_mass_kg=1.15, surface_area_m2=0.058, h_conv_w_m2k=24.0, emissivity=0.72, cp_j_kgk=460.0)`
- **Validity & Assumptions:** Lumped-capacitance steel tube cooling (Bi < 0.1) in quiescent or breezy air
- **Monte Carlo / Solver Role:** Drives nonlinear inter-wave thermal decay in simulate_cuas_sustained_logistics_mc
- **Primary Sources:** `S128` | **Status:** `VERIFIED-SRC`

### `IB-11` — Le Duc hyperbolic velocity-travel & peak pressure estimate

$$
v(x) = \frac{a x}{b + x}, \quad x_{P_{\max}} = \frac{b}{2}, \quad P_{\max} = \frac{4 a^2 (m_p + m_c/3)}{27 b\,A_{\mathrm{bore}}}
$$

- **Variables & Units:** a asymptotic velocity [m/s]; b travel constant [m]; L travel [m]; m_p, m_c [kg]; d calibre [m]; P_max [MPa]
- **Code Form:** `ib_11_le_duc_interior_ballistics(a_mps=1100.0, b_m=1.65, travel_m=5.0, proj_mass_kg=43.2, charge_mass_kg=10.0, calibre_m=0.155)`
- **Validity & Assumptions:** Classical single-parameter Le Duc interior ballistics sanity check for gun charge design (Carlucci & Jacobson 2018)
- **Monte Carlo / Solver Role:** Fast analytical cross-check for lumped-parameter interior ballistics ODE
- **Primary Sources:** `S26` | **Status:** `VERIFIED-SRC`

---

## Exterior ballistics

### `EB-01` — Point-mass (3-DOF) equation of motion

$$
\frac{d\mathbf{v}}{dt} = -\frac{\rho S C_d(M)}{2 m}\|\mathbf{v}-\mathbf{w}\|(\mathbf{v}-\mathbf{w}) + \mathbf{g} - 2\,\boldsymbol{\Omega}\times\mathbf{v}
$$

- **Variables & Units:** v velocity (m/s); w wind (m/s); S = pi*d^2/4 (m2); Cd drag coefficient; m mass (kg); Omega Earth rotation vector
- **Code Form:** `vr = v - w; a = -(rho*S*Cd(M)/(2*m))*norm(vr)*vr + g_vec - 2*cross(Om, v)`
- **Validity & Assumptions:** Neglects yaw-dependent forces; good for fin-stabilised & short ranges
- **Monte Carlo / Solver Role:** Core integrator; sample Cd form factor, mass, wind
- **Primary Sources:** `S27; S14` | **Status:** `STD-FORM`

### `EB-02` — Drag via standard function & ballistic coefficient

$$
C_d = i\,C_{d,\mathrm{ref}}(M), \quad \mathrm{BC} = \frac{m}{i d^2}, \quad a_{\mathrm{drag}} = \frac{\rho v^2 \pi C_{d,\mathrm{ref}}(M)}{8\,\mathrm{BC}}
$$

- **Variables & Units:** i form factor (-); Cd_ref from Drag_Tables (G1/G7); BC in kg/m2 (1 lb/in2 = 703.07 kg/m2)
- **Code Form:** `Cd = i*cd_ref(M); BC = m/(i*d**2); a_d = rho*v**2*pi*cd_ref(M)/(8*BC)`
- **Validity & Assumptions:** Form factor assumed Mach-independent (use multi-BC or custom Cd curve if not)
- **Monte Carlo / Solver Role:** Sample i (lot) ~ N(1, sigma_i)
- **Primary Sources:** `S15; S27` | **Status:** `STD-FORM`

### `EB-03` — Mach number & speed of sound

$$
M = \frac{\|\mathbf{v}-\mathbf{w}\|}{a}, \quad a = \sqrt{\gamma R T}
$$

- **Variables & Units:** T temperature (K); R = 287.05287 J/(kg K); gamma = 1.4
- **Code Form:** `a = sqrt(1.4*287.05287*T); M = norm(v - w)/a`
- **Validity & Assumptions:** Dry air
- **Monte Carlo / Solver Role:** Depends on sampled met
- **Primary Sources:** `S16` | **Status:** `VERIFIED-SRC (constants per US Std Atm 1976)`

### `EB-04` — ISA atmosphere (troposphere + lower stratosphere)

$$
T(h) = 288.15 - 0.0065\,h, \quad p(h) = 101325\left(\frac{T}{288.15}\right)^{5.25588} \; (h \le 11\,\mathrm{km}); \quad \rho = \frac{p}{R T}
$$

- **Variables & Units:** h geopotential altitude (m)
- **Code Form:** `see Atmosphere sheet formulas`
- **Validity & Assumptions:** Add met deviations (virtual temperature, pressure) for non-standard
- **Monte Carlo / Solver Role:** Sample met error per occasion
- **Primary Sources:** `S16` | **Status:** `VERIFIED-SRC (standard constants)`

### `EB-05` — Modified point mass (STANAG 4355) acceleration

$$
\frac{d\mathbf{u}}{dt} = \mathbf{DF} + \mathbf{LF} + \mathbf{MF} + \mathbf{g} - 2\,\boldsymbol{\Omega}\times\mathbf{u}
$$

- **Variables & Units:** alpha_e yaw of repose vector (rad); p axial spin (rad/s); Ix axial inertia (kg m2); C_Ma pitching-moment slope; f_L, Q_D, Q_M fitting factors from firing data
- **Code Form:** `alpha_e = -8*Ix*p*cross(v, dv_dt)/(pi*rho*d**3*C_Ma*norm(v)**4)  # yaw of repose; then DF, LF, MF as given`
- **Validity & Assumptions:** Spin-stabilised projectiles; obtain coefficient tables from aero data / firing tables
- **Monte Carlo / Solver Role:** Sample fitting factors (lot), met, MV
- **Primary Sources:** `S13; S14; S27` | **Status:** `STD-FORM - confirm exact sign conventions with AOP-4355 text`

### `EB-06` — Spin damping

$$
\frac{dp}{dt} = \frac{\pi \rho d^4 \|\mathbf{v}\| C_{\mathrm{spin}}}{8 I_x}\, p
$$

- **Variables & Units:** C_spin spin-damping coefficient (negative)
- **Code Form:** `dp_dt = (pi*rho*d**4*norm(v)*C_spin/(8*Ix))*p   # C_spin < 0`
- **Validity & Assumptions:** -
- **Monte Carlo / Solver Role:** Couples with EB-05
- **Primary Sources:** `S13; S27` | **Status:** `STD-FORM`

### `EB-07` — Gyroscopic stability factor

$$
S_g = \frac{2 I_x^2 p^2}{\pi \rho I_y d^3 v^2 C_{M\alpha}}
$$

- **Variables & Units:** Iy transverse inertia (kg m2)
- **Code Form:** `Sg = 2*Ix**2*p**2/(pi*rho*Iy*d**3*v**2*C_Ma)`
- **Validity & Assumptions:** Sg > 1 required; 1.3-1.5 typical design margin
- **Monte Carlo / Solver Role:** Flag trials with Sg<1 as unstable (large-yaw / tumble branch)
- **Primary Sources:** `S27` | **Status:** `STD-FORM`

### `EB-08` — Miller twist rule (small arms)

$$
S_g = \frac{30 m}{t^2 d^3 l (1 + l^2)} \left(\frac{v}{2800}\right)^{1/3} \exp(3.158\times 10^{-5} h_{\mathrm{ft}})
$$

- **Variables & Units:** m grains; d inches; l length in calibres; t twist in calibres/turn; v ft/s; h altitude ft
- **Code Form:** `Sg = 30*m_gr/(t**2*d_in**3*l*(1+l**2)) * (v_fps/2800)**(1/3)`
- **Validity & Assumptions:** Semi-empirical; standard met; monolithic or jacketed bullets
- **Monte Carlo / Solver Role:** Quick stability screen
- **Primary Sources:** `S17` | **Status:** `VERIFIED-SRC`

### `EB-09` — Muzzle spin rate

$$
p_0 = \frac{2\pi V_0}{n d}
$$

- **Variables & Units:** n twist (calibres/turn); d (m)
- **Code Form:** `p0 = 2*pi*V0/(n_cal*d)`
- **Validity & Assumptions:** Rigid engraving, no slip
- **Monte Carlo / Solver Role:** Initial condition for EB-05/06
- **Primary Sources:** `S27` | **Status:** `STD-FORM`

### `EB-10` — Coriolis acceleration

$$
\mathbf{a}_c = -2\,\boldsymbol{\Omega} \times \mathbf{v}, \quad \Omega = 7.292115\times 10^{-5}\,\mathrm{rad/s}
$$

- **Variables & Units:** lat latitude; frame N-U-E
- **Code Form:** `a_c = -2*cross(Om_vec(lat), v)`
- **Validity & Assumptions:** Rotating Earth frame
- **Monte Carlo / Solver Role:** Deterministic but scenario-dependent
- **Primary Sources:** `S14` | **Status:** `VERIFIED-SRC (Earth rate)`

### `EB-11` — Vacuum range bound (sanity check)

$$
R_{\mathrm{vac}} = \frac{V_0^2 \sin(2\theta)}{g}
$$

- **Variables & Units:** theta QE (rad)
- **Code Form:** `R_vac = V0**2*sin(2*th)/9.80665`
- **Validity & Assumptions:** Upper bound; real range must be lower (unless thrust)
- **Monte Carlo / Solver Role:** Unit-test assertion
- **Primary Sources:** `S27` | **Status:** `STD-FORM`

### `EB-12` — Base-bleed / tracer base-drag reduction

$$
C_d = C_{d,0} - \Delta C_{d,\mathrm{bb}}(I, M), \quad I = \frac{\dot{m}}{\rho v A_{\mathrm{base}}}
$$

- **Variables & Units:** mdot gas generator mass flow (kg/s); A_base base area (m2); I injection parameter
- **Code Form:** `cd = cd0 - dcd_bb(I, M) if burning else cd0`
- **Validity & Assumptions:** Empirical dCd_bb table required from test/aero data
- **Monte Carlo / Solver Role:** Sample ignition success & burn time
- **Primary Sources:** `S26; S27` | **Status:** `STD-FORM (table is user data)`

### `EB-13` — Rocket boost phase & thrust

$$
m(t)\frac{d\mathbf{v}}{dt} = T(t)\hat{\mathbf{u}} - \mathbf{D} - m\mathbf{g}, \quad T = \dot{m} v_e + (p_e - p_a) A_e
$$

- **Variables & Units:** v_e exhaust velocity (m/s); Isp (s); g0 = 9.80665
- **Code Form:** `T = mdot*ve + (pe - pa)*Ae; dv_dt = (T*u_hat - D)/m + g_vec; dm_dt = -mdot`
- **Validity & Assumptions:** Thrust misalignment & tip-off are main dispersion sources
- **Monte Carlo / Solver Role:** Sample total impulse, misalignment angle, tip-off rate
- **Primary Sources:** `S26` | **Status:** `STD-FORM`

### `EB-14` — Free-fall bomb trajectory

$$
\frac{d\mathbf{v}}{dt} = -\frac{\rho S C_d(M)}{2 m}\|\mathbf{v}-\mathbf{w}\|(\mathbf{v}-\mathbf{w}) + \mathbf{g}, \quad \mathbf{v}_0 = \mathbf{v}_{\mathrm{ac}} + \mathbf{v}_{\mathrm{eject}}
$$

- **Variables & Units:** Release parameters
- **Code Form:** `state0 = release_state(alt, tas, dive, eject_v); integrate EB-01`
- **Validity & Assumptions:** Separation effects ignored unless modelled
- **Monte Carlo / Solver Role:** Sample release errors (alt, speed, angle, timing)
- **Primary Sources:** `S27` | **Status:** `STD-FORM`

### `EB-15` — Stability & large-yaw failure branch

$$
S_g < 1 \implies C_d \leftarrow C_{d,\mathrm{tumble}}, \quad \sigma_{\mathrm{disp}} \leftarrow k_{\mathrm{tumble}}\,\sigma_{\mathrm{disp}}
$$

- **Variables & Units:** Cd_tumble ~ cross-flow drag (user data)
- **Code Form:** `if Sg < 1: cd = cd_tumble; mark_unstable()`
- **Validity & Assumptions:** Engineering approximation for danger-zone tails
- **Monte Carlo / Solver Role:** Captures rare long/short rounds
- **Primary Sources:** `S27` | **Status:** `STD-FORM`

### `EB-16` — Fragment trajectory (IATG)

$$
\frac{du}{dt} = -\kappa\sqrt{u^2+v^2}\,u, \quad \frac{dv}{dt} = -\kappa\sqrt{u^2+v^2}\,v - g, \quad \kappa = \frac{S_n \rho_a C_d}{2 \rho_m^{2/3} m^{1/3}}
$$

- **Variables & Units:** Sn shape number (2 for irregular fragments); rho_m fragment material density; m fragment mass; Cd per Drag_Tables (fragment table)
- **Code Form:** `kap = Sn*rho_a*Cd(M)/(2*rho_m**(2/3)*m**(1/3)); du = -kap*V*u; dv = -kap*V*v - g`
- **Validity & Assumptions:** 2-D, no lift; cuboid-like fragments
- **Monte Carlo / Solver Role:** Sample launch angle, mass (Mott), velocity (Gurney), Cd
- **Primary Sources:** `S01` | **Status:** `VERIFIED-SRC (IATG 01.80 5.5.1)`

### `EB-17` — Straight-line fragment velocity decay

$$
V(R) = V_0 \exp\!\left(-\frac{C_d \rho_a A_p R}{2 m}\right), \quad A_p = K m^{2/3}
$$

- **Variables & Units:** A_p presented area (m2); K shape factor (see TF-06, unit conversion needed)
- **Code Form:** `V = V0*exp(-Cd*rho_a*A_p*R/(2*m))`
- **Validity & Assumptions:** Short-range, flat trajectory; gravity neglected
- **Monte Carlo / Solver Role:** Fast striking-velocity estimate at target
- **Primary Sources:** `S01; S07` | **Status:** `STD-FORM`

### `EB-18` — Dynamic stability factor Sd & spin-damping boundary

$$
S_d = \frac{2\left(C_{L_\alpha} - C_{m_{p\alpha}}/k_a^2\right)}{C_{L_\alpha} - C_D - (C_{m_q}+C_{m_{\dot\alpha}})/k_t^2}, \quad S_g > \frac{1}{S_d(2 - S_d)}
$$

- **Variables & Units:** CLa, Cd, Cmpa, Cmq+Cmadot aero derivatives; ka^2, kt^2 dimensionless radii of gyration; Sg gyroscopic stability
- **Code Form:** `eb_18_dynamic_stability_factor(cl_alpha=2.2, cd=0.28, cm_p_alpha=-0.25, cm_q_plus_cm_adot=-12.0, k_a_sq=0.135, k_t_sq=1.45, sg=1.80)`
- **Validity & Assumptions:** Linearized symmetric spin-stabilized projectile epicyclic motion (McCoy 2012; STANAG 4355)
- **Monte Carlo / Solver Role:** Pairs with EB-07 gyroscopic Sg to detect dynamic yaw divergence / limit-cycle instability
- **Primary Sources:** `S27; S15` | **Status:** `VERIFIED-SRC`

---

## Fuze & reliability

### `FZ-01` — System (series) reliability

$$
R_{\mathrm{sys}} = \prod_i R_i, \quad P_{\mathrm{dud}} = 1 - R_{\mathrm{sys}}
$$

- **Variables & Units:** R_i reliability of each element (fuze, booster, filler, propellant ignition)
- **Code Form:** `R_sys = prod(R_i); p_dud = 1 - R_sys`
- **Validity & Assumptions:** Independent elements in series
- **Monte Carlo / Solver Role:** Sample R_i (epistemic) per outer loop
- **Primary Sources:** `S25` | **Status:** `STD-FORM`

### `FZ-02` — Number of duds / UXO

$$
N_{\mathrm{UXO}} \sim \mathrm{Binomial}(N, p_{\mathrm{dud}}), \quad P(\ge 1\;\mathrm{UXO}) = 1 - (1 - p_{\mathrm{dud}})^N
$$

- **Variables & Units:** N rounds fired or submunitions dispensed
- **Code Form:** `n_uxo = rng.binomial(N, p_dud); p_any = 1 - (1-p_dud)**N`
- **Validity & Assumptions:** Independent rounds
- **Monte Carlo / Solver Role:** Aleatory inner loop
- **Primary Sources:** `S24` | **Status:** `STD-FORM`

### `FZ-03` — Bayesian dud-rate from test data (two-loop MC)

$$
p \mid f, n \sim \mathrm{Beta}(\alpha_0 + f,\; \beta_0 + n - f)
$$

- **Variables & Units:** f failures in n tests; a0=b0=1 (uniform) or Jeffreys 0.5
- **Code Form:** `p = rng.beta(a0 + f, b0 + n - f)`
- **Validity & Assumptions:** Lot homogeneity
- **Monte Carlo / Solver Role:** Outer (epistemic) loop sample; inner Bernoulli
- **Primary Sources:** `S25` | **Status:** `STD-FORM`

### `FZ-04` — Upper confidence bound for zero failures

$$
p_U = 1 - \alpha^{1/n} \approx \frac{-\ln\alpha}{n}
$$

- **Variables & Units:** alpha = 1 - confidence; n tests with 0 failures
- **Code Form:** `p_U = 1 - alpha**(1/n)`
- **Validity & Assumptions:** Binomial; Clopper-Pearson special case
- **Monte Carlo / Solver Role:** Conservative dud input when no failures observed
- **Primary Sources:** `S25` | **Status:** `STD-FORM`

### `FZ-05` — Time / proximity fuze function point

$$
t_f \sim \mathcal{N}(t_{\mathrm{set}}, \sigma_t^2), \quad \mathrm{HOB} \sim \mathcal{N}(\mathrm{HOB}_{\mathrm{nom}}, \sigma_{\mathrm{HOB}}^2)
$$

- **Variables & Units:** sigma_t time-fuze error (s); HOB height of burst (m)
- **Code Form:** `t_f = rng.normal(t_set, s_t); burst = traj(t_f)`
- **Validity & Assumptions:** Proximity: HOB distribution depends on terrain/angle of fall
- **Monte Carlo / Solver Role:** Per-round sample
- **Primary Sources:** `S25` | **Status:** `STD-FORM`

### `FZ-06` — Impact fuze function at graze / obliquity

$$
P(\mathrm{function}) = f(\theta_{\mathrm{impact}}, V_{\mathrm{impact}}, \mathrm{target\;hardness})
$$

- **Variables & Units:** Table from fuze qualification data
- **Code Form:** `p_fn = interp(table_angle_vel); fn = rng.random() < p_fn`
- **Validity & Assumptions:** Soft ground / shallow angles raise dud & ricochet rates
- **Monte Carlo / Solver Role:** Per-round Bernoulli conditioned on impact state
- **Primary Sources:** `S24; S25` | **Status:** `STD-FORM (table is user data)`

### `FZ-07` — Self-destruct redundancy

$$
P(\mathrm{UXO}) = p_{\mathrm{dud,primary}} \cdot p_{\mathrm{fail,SD}}
$$

- **Variables & Units:** Assumes independence (often optimistic - common-cause failures)
- **Code Form:** `p_uxo = p_dud*p_sd_fail`
- **Validity & Assumptions:** Add common-cause beta factor if data allow
- **Monte Carlo / Solver Role:** Submunition hazard
- **Primary Sources:** `S24` | **Status:** `STD-FORM`

---

## Delivery accuracy

### `DA-01` — Impact error model (bias + random)

$$
x_i = x_{\mathrm{aim}} + b_{\mathrm{occ}} + \epsilon_i, \quad \sigma_{\mathrm{tot}}^2 = \sigma_b^2 + \sigma_{\mathrm{rr}}^2
$$

- **Variables & Units:** b MPI bias (shared); e round-to-round dispersion
- **Code Form:** `b = rng.normal(0, s_b) per occasion; e = rng.normal(0, s_rr, n)`
- **Validity & Assumptions:** Gaussian errors in range & deflection; correlated within occasion
- **Monte Carlo / Solver Role:** Core of salvo / multi-round Pk
- **Primary Sources:** `S21; S22` | **Status:** `STD-FORM`

### `DA-02` — Probable error <-> sigma

$$
\mathrm{PE} = 0.67449\,\sigma
$$

- **Variables & Units:** PE from firing tables (range PE, deflection PE, time-to-burst PE)
- **Code Form:** `sigma = PE/0.6745`
- **Validity & Assumptions:** Normal error
- **Monte Carlo / Solver Role:** Convert firing-table PEs to sampler sigmas
- **Primary Sources:** `S21` | **Status:** `STD-FORM`

### `DA-03` — CEP of circular normal

$$
\mathrm{CEP} = \sigma \sqrt{2 \ln 2} \approx 1.17741\,\sigma
$$

- **Variables & Units:** sigma per axis (equal)
- **Code Form:** `CEP = sigma*sqrt(2*log(2))`
- **Validity & Assumptions:** Circular normal, zero bias
- **Monte Carlo / Solver Role:** Summary statistic; also sampler input
- **Primary Sources:** `S21; S35` | **Status:** `VERIFIED-SRC`

### `DA-04` — CEP of elliptical normal (approximation)

$$
\mathrm{CEP}_{\mathrm{ellip}} \approx 0.5887\,(\sigma_x + \sigma_y)
$$

- **Variables & Units:** sigma_x, sigma_y
- **Code Form:** `CEP = 0.5887*(sx + sy)`
- **Validity & Assumptions:** Good when sigma_min/sigma_max not too small; else compute numerically from MC
- **Monte Carlo / Solver Role:** Summary statistic
- **Primary Sources:** `S21` | **Status:** `STD-FORM`

### `DA-05` — Radial miss CDF (Rayleigh)

$$
P(r \le R) = 1 - \exp\!\left(-\frac{R^2}{2\sigma^2}\right) = 1 - 0.5^{(R/\mathrm{CEP})^2}
$$

- **Variables & Units:** R radius (m)
- **Code Form:** `P = 1 - 0.5**((R/CEP)**2)`
- **Validity & Assumptions:** Circular normal, zero bias
- **Monte Carlo / Solver Role:** Analytic check of MC
- **Primary Sources:** `S35; S21` | **Status:** `VERIFIED-SRC`

### `DA-06` — Rectangular target single-shot hit probability

$$
P_{\mathrm{hit}} = \left[\Phi\!\left(\frac{x_2-\mu_x}{\sigma_x}\right)-\Phi\!\left(\frac{x_1-\mu_x}{\sigma_x}\right)\right]\left[\Phi\!\left(\frac{y_2-\mu_y}{\sigma_y}\right)-\Phi\!\left(\frac{y_1-\mu_y}{\sigma_y}\right)\right]
$$

- **Variables & Units:** Target half-widths, MPI offset mx,my
- **Code Form:** `P = (Phi((x2-mx)/sx)-Phi((x1-mx)/sx))*(Phi((y2-my)/sy)-Phi((y1-my)/sy))`
- **Validity & Assumptions:** Independent axes
- **Monte Carlo / Solver Role:** Analytic check / fast mode
- **Primary Sources:** `S21` | **Status:** `STD-FORM`

### `DA-07` — Angular to linear error

$$
\sigma_{\mathrm{lin}} = R\,\sigma_{\mathrm{ang}}, \quad 1\;\mathrm{NATO\;mil} = \frac{2\pi}{6400}\;\mathrm{rad}
$$

- **Variables & Units:** R range (m)
- **Code Form:** `s_lin = R*s_mil*(2*pi/6400)`
- **Validity & Assumptions:** Small-angle
- **Monte Carlo / Solver Role:** Laying / aiming / jump errors
- **Primary Sources:** `S32` | **Status:** `STD-FORM`

### `DA-08` — Error-source budget (root-sum-square)

$$
\sigma_{\mathrm{tot}} = \sqrt{\sum_j \left(\frac{\partial X}{\partial p_j}\,\sigma_{p_j}\right)^2}
$$

- **Variables & Units:** J sensitivities (unit effects from firing tables, e.g. range change per 1 m/s MV)
- **Code Form:** `s_tot = sqrt(sum((J*s_p)**2))`
- **Validity & Assumptions:** Linearised; used for cross-checking full MC
- **Monte Carlo / Solver Role:** Validation of MC dispersion
- **Primary Sources:** `S32; S36` | **Status:** `STD-FORM`

### `DA-09` — Correlated bivariate normal sampling

$$
x = \sigma_x z_1, \quad y = \sigma_y \left(\rho z_1 + \sqrt{1 - \rho^2}\,z_2\right)
$$

- **Variables & Units:** rho correlation (-)
- **Code Form:** `z1,z2 = rng.normal(size=2); x = sx*z1; y = sy*(rho*z1 + sqrt(1-rho**2)*z2)`
- **Validity & Assumptions:** Cholesky of 2x2 covariance; generalise to k-dim with numpy cholesky
- **Monte Carlo / Solver Role:** Any correlated inputs
- **Primary Sources:** `S34` | **Status:** `STD-FORM`

---

## Terminal - blast

### `TB-01` — Hopkinson-Cranz scaled distance

$$
Z = \frac{R}{W^{1/3}}
$$

- **Variables & Units:** R distance (m); W TNT-equivalent mass (kg)
- **Code Form:** `Z = R/W**(1/3)`
- **Validity & Assumptions:** Same explosive/geometry family
- **Monte Carlo / Solver Role:** Key independent variable for all blast fits
- **Primary Sources:** `S01` | **Status:** `VERIFIED-SRC`

### `TB-02` — TNT equivalence

$$
W_{\mathrm{TNT},p} = f_p W, \quad W_{\mathrm{TNT},i} = f_i W
$$

- **Variables & Units:** f_p pressure factor; f_i impulse factor (Explosives sheet)
- **Code Form:** `W_p = f_p*W; W_i = f_i*W`
- **Validity & Assumptions:** Factors are pressure-range dependent
- **Monte Carlo / Solver Role:** Sample f within uncertainty; use separate factors for pressure & impulse
- **Primary Sources:** `S01; S11` | **Status:** `VERIFIED-SRC (AASTP-1 table via IATG)`

### `TB-03` — Kingery-Bulmash polynomial (hemispherical surface burst)

$$
T = \log_{10} Z, \quad U = K_0 + K_1 T, \quad \log_{10} Y = \sum_{i} C_i U^i
$$

- **Variables & Units:** Y in kPa, kPa-ms, ms, m/s (see KB_Coefficients); valid 0.0674 <= Z <= 40
- **Code Form:** `U = K0 + K1*log10(Z); Y = 10**polyval(C[::-1], U); Y *= W**(1/3) if scaled`
- **Validity & Assumptions:** Hemispherical surface burst of TNT at sea level; for free air use W/1.8 approximation
- **Monte Carlo / Solver Role:** Vectorised evaluation for each target point
- **Primary Sources:** `S01; S02; S03` | **Status:** `VERIFIED-SRC (coefficients from S02; one sign corrected per S40, validated V-01..V-04)`

### `TB-04` — Kinney-Graham free-air overpressure

$$
\frac{P_s}{P_a} = \frac{808\,[1 + (Z/4.5)^2]}{\sqrt{[1+(Z/0.048)^2][1+(Z/0.32)^2][1+(Z/1.35)^2]}}
$$

- **Variables & Units:** Pa ambient (kPa); Z (m/kg^1/3)
- **Code Form:** `Ps = Pa*808*(1+(Z/4.5)**2)/sqrt((1+(Z/0.048)**2)*(1+(Z/0.32)**2)*(1+(Z/1.35)**2))`
- **Validity & Assumptions:** Free-air burst; validated to Z ~ 500 (far field beyond KB range)
- **Monte Carlo / Solver Role:** Far-field / noise / glass breakage
- **Primary Sources:** `S12; S01` | **Status:** `VERIFIED-SRC`

### `TB-05` — Dynamic pressure

$$
q = \frac{5 P_s^2}{2(7 P_a + P_s)}
$$

- **Variables & Units:** Ps incident overpressure; Pa ambient (same units)
- **Code Form:** `q = 2.5*Ps**2/(7*Pa + Ps)`
- **Validity & Assumptions:** Ideal gas gamma = 1.4
- **Monte Carlo / Solver Role:** Drag loading, debris throw, personnel displacement
- **Primary Sources:** `S01` | **Status:** `VERIFIED-SRC`

### `TB-06` — Sachs altitude scaling

$$
S_d = \left(\frac{P_0}{P_z}\right)^{1/3}, \quad S_p = \frac{P_z}{P_0}, \quad S_i = \left(\frac{P_z}{P_0}\right)^{2/3}\left(\frac{T_0}{T_z}\right)^{1/2}
$$

- **Variables & Units:** P0 = 101.33 kPa; T0 = 288.16 K; Pz, Tz at altitude
- **Code Form:** `Z_eff = Z/Sd; P = P_sl(Z_eff)*Sp; I = I_sl*Si; t = t_sl*St`
- **Validity & Assumptions:** Ideal scaling
- **Monte Carlo / Solver Role:** Altitude / hot-day ranges
- **Primary Sources:** `S01` | **Status:** `VERIFIED-SRC`

### `TB-07` — Normal reflected pressure (Rankine-Hugoniot)

$$
P_r = 2 P_s\,\frac{7 P_a + 4 P_s}{7 P_a + P_s}
$$

- **Variables & Units:** gamma = 1.4 ideal gas
- **Code Form:** `Pr = 2*Ps*(7*Pa + 4*Ps)/(7*Pa + Ps)`
- **Validity & Assumptions:** Under-predicts very strong shocks (real-gas effects); use KB Pr where in range
- **Monte Carlo / Solver Role:** Structure loading
- **Primary Sources:** `S11` | **Status:** `STD-FORM`

### `TB-08` — Friedlander pressure-time history

$$
p(t) = P_s \left(1 - \frac{t}{t_d}\right)\exp\!\left(-\frac{b t}{t_d}\right)
$$

- **Variables & Units:** td positive duration; b decay coefficient fitted so that integral = impulse
- **Code Form:** `p = Ps*(1 - t/td)*exp(-b*t/td)`
- **Validity & Assumptions:** Positive phase only
- **Monte Carlo / Solver Role:** Feeds SDOF structure / Axelsson chest models
- **Primary Sources:** `S11` | **Status:** `STD-FORM`

### `TB-09` — Surface vs free-air burst equivalence

$$
W_{\mathrm{free,equiv}} \approx 1.8\,W_{\mathrm{surface}}
$$

- **Variables & Units:** Rigid-ish ground; 2.0 for perfect reflector
- **Code Form:** `W_free_equiv = W_surface*1.8`
- **Validity & Assumptions:** Approximate
- **Monte Carlo / Solver Role:** Switch between KB hemispherical and free-air
- **Primary Sources:** `S11; S40` | **Status:** `STD-FORM`

### `TB-10` — Brick-house damage range (Scilly / Gilbert-Lees-Scilly)

$$
R_x = \frac{K_x M^{1/3}}{\left[1 + (3175/M)^2\right]^{1/6}}
$$

- **Variables & Units:** M explosive mass (kg); K_x per category (Effects_Criteria)
- **Code Form:** `R_x = K_x*M**(1/3)/(1 + (3175/M)**2)**(1/6)`
- **Validity & Assumptions:** UK brick-built housing
- **Monte Carlo / Solver Role:** Building damage category per trial
- **Primary Sources:** `S01` | **Status:** `VERIFIED-SRC`

### `TB-11` — Glass breakage P-I hyperbola (Swiss model)

$$
(P - A)(I - B) = C, \quad C = \exp(1.3 + 2.23 \ln A)
$$

- **Variables & Units:** P kPa; I kPa-ms; A, B from probit tables (Effects_Criteria)
- **Code Form:** `C = exp(1.3 + 2.23*log(A)); breaks = (P-A)*(I-B) >= C`
- **Validity & Assumptions:** Dual pane 4-6 mm annealed
- **Monte Carlo / Solver Role:** Secondary hazard (glass)
- **Primary Sources:** `S01` | **Status:** `VERIFIED-SRC`

### `TB-12` — Lung-injury lethality probit (TNO Green Book)

$$
\mathrm{Pr} = 5 + 5.7\,\ln\!\left(\frac{P_s}{4.17 - 0.00164\frac{\ln t}{t} + \frac{0.0161}{t}}\right)
$$

- **Variables & Units:** Ps_sc = P/p0 (scaled overpressure); t scaled duration = t0*(70/m_body)^(1/3)*(p0/pref)^(1/2) (s)
- **Code Form:** `Pr = 5 + 5.7*log(V); V = Ps_sc/(4.17 - 0.00164*log(t)/t + 0.0161/t)`
- **Validity & Assumptions:** Formula transcribed as printed in IATG 01.80 Table 50 - reviewer to confirm grouping
- **Monte Carlo / Solver Role:** Personnel blast lethality
- **Primary Sources:** `S01` | **Status:** `FLAGGED — Governance Review`

### `TB-13` — Axelsson single-point chest-wall model

$$
M\ddot{x} + J\dot{x} + K x = A\,(p(t) - p_{\mathrm{lung}}), \quad \mathrm{ASII} = (0.124 + 0.117\,V_{\max})^{2.63}
$$

- **Variables & Units:** M 2.03 kg; A 0.082 m2; V0 0.00182 m3; J 696 Ns/m; K 989 N/m; gamma 1.2; V chest wall velocity predictor (m/s)
- **Code Form:** `ODE integrate; ASII = (0.124 + 0.117*V)**2.63`
- **Validity & Assumptions:** Complex waves (reflections) supported via p(t)
- **Monte Carlo / Solver Role:** Personnel blast injury level
- **Primary Sources:** `S01` | **Status:** `VERIFIED-SRC`

### `TB-14` — Probit to probability

$$
P = \Phi(\mathrm{Pr} - 5)
$$

- **Variables & Units:** Pr probit value
- **Code Form:** `P = Phi(Pr - 5.0)`
- **Validity & Assumptions:** -
- **Monte Carlo / Solver Role:** Used by all probit models
- **Primary Sources:** `S01` | **Status:** `VERIFIED-SRC`

### `TB-15` — Simple range safety distances (open detonation)

$$
D_{\mathrm{frag}} = 634\,\mathrm{AUW}^{1/6}, \quad D_{\mathrm{bare}} = 130\,\mathrm{AUW}^{1/3}, \quad D_{140\,\mathrm{dB}} = 215\,M^{1/3}
$$

- **Variables & Units:** AUW all-up weight (kg); M explosive mass (kg); D (m)
- **Code Form:** `D = 634*AUW**(1/6) etc.`
- **Validity & Assumptions:** IATG: distance beyond which no more than 1 fragment expected; NOT absolutely safe
- **Monte Carlo / Solver Role:** Deterministic comparison line for MC fragment-range distribution
- **Primary Sources:** `S01` | **Status:** `VERIFIED-SRC`

### `TB-17` — Exact Friedlander waveform decay constant b inversion from (Ps, Is, td)

$$
\frac{I_s}{P_s\,t_d} = \frac{1}{b} - \frac{1 - e^{-b}}{b^2}, \quad p(t) = P_s\!\left(1 - \frac{t}{t_d}\right)e^{-b\,t/t_d}
$$

- **Variables & Units:** Ps peak overpressure (kPa); Is positive impulse (kPa*ms); td duration (ms); b decay coeff (-)
- **Code Form:** `tb_17_friedlander_decay_inversion(ps_kpa=35.0, is_kpa_ms=80.0, td_ms=7.5, t_eval_frac=0.25)`
- **Validity & Assumptions:** Positive-phase ideal airblast waveform with impulse ratio 0.025 <= eta <= 0.495
- **Monte Carlo / Solver Role:** Populates exact friedlander_b inside terminal_blast.evaluate_blast_field
- **Primary Sources:** `S129; S01` | **Status:** `VERIFIED-SRC`

### `TB-18` — Rose-Smith-Mays & Zhou-Hao blast-wall diffraction attenuation

$$
K_p = \mathrm{clip}\!\left[\left(\frac{R_1+R_2}{R_{\mathrm{diff}}}\right)^{1.8}\exp\!\left(-\frac{0.55\,H_w/W^{1/3}}{1 + 0.35\,R_2/H_w}\right),\;0.18,\;1\right], \quad K_i = \mathrm{clip}(0.25 + 0.75 K_p,\;0.32,\;1)
$$

- **Variables & Units:** W TNT mass [kg]; R1 charge-to-wall [m]; Hw wall height [m]; R2 wall-to-target [m]; Ht target height [m]
- **Code Form:** `tb_18_blast_wall_diffraction(charge_mass_tnt_kg=10.0, charge_to_wall_m=4.0, wall_height_m=3.5, wall_to_target_m=8.0, target_height_m=1.5)`
- **Validity & Assumptions:** Rigid vertical barrier in shadow zone (Ht < Hw*(R1+R2)/R1); empirical fit to Rose et al. (1995) & Zhou & Hao (2008)
- **Monte Carlo / Solver Role:** Evaluates T-wall/HESCO blast shielding inside terminal_blast.py & IATG safety UI
- **Primary Sources:** `S144; S145; S11` | **Status:** `VERIFIED-SRC`

### `TB-19` — Confined & partially vented quasi-static gas overpressure

$$
P_{\mathrm{qs}} = \frac{0.28\,Q_{\mathrm{det}}\,f_{\mathrm{ab}}\,W/V}{1 + 1.8\,A_v/V^{2/3}}, \quad t_b = \frac{V}{0.65\,A_v\,c_g}
$$

- **Variables & Units:** W TNT mass [kg]; V chamber volume [m^3]; A_v vent area [m^2]; f_ab afterburning multiplier; P_qs [kPa]
- **Code Form:** `tb_19_confined_quasistatic_pressure(charge_mass_tnt_kg=2.0, chamber_volume_m3=80.0, vent_area_m2=0.0, afterburn_factor=1.0)`
- **Validity & Assumptions:** Internal TNT detonation with optional partial venting; linear energy-loading regime W/V <= 1.0 kg/m^3 (Edri 2011; Feldgun 2016; UFC 3-340-02)
- **Monte Carlo / Solver Role:** Models bunker, hangar, and vehicle-bay internal gas pressure hazard in terminal_blast.py & IATG UI
- **Primary Sources:** `S146; S147; S11` | **Status:** `VERIFIED-SRC`

### `TB-20` — Ground-shock peak particle velocity (PPV) attenuation law

$$
\mathrm{PPV} = f_c\,k_{\mathrm{soil}}\,\left(2.52\,\frac{R}{W^{1/3}}\right)^{-n}
$$

- **Variables & Units:** W TNT mass [kg]; R range [m]; f_c ground coupling factor; n attenuation exponent; k_soil [m/s]; PPV [mm/s]
- **Code Form:** `tb_20_ground_shock_ppv(charge_mass_tnt_kg=25.0, range_m=15.0, coupling_factor=0.14, attenuation_n=2.5, soil_k_mps=48.77)`
- **Validity & Assumptions:** Surface/near-surface burst ground shock scaling (Wu & Hao 2005; UFC 3-340-02 / TM 5-855-1)
- **Monte Carlo / Solver Role:** Adds structural ground-vibration hazard diagnostic to evaluate_blast_field & IATG UI
- **Primary Sources:** `S148; S11` | **Status:** `VERIFIED-SRC`

---

## Terminal - thermal

### `TB-16` — Thermal dose

$$
D_{\mathrm{th}} = q^{4/3}\,t
$$

- **Variables & Units:** q heat flux (kW/m2); t exposure (s)
- **Code Form:** `dose = q**(4/3)*t`
- **Validity & Assumptions:** Fireball / propellant burn (HD 1.3)
- **Monte Carlo / Solver Role:** Thermal injury probability
- **Primary Sources:** `S01` | **Status:** `VERIFIED-SRC (criteria table)`

---

## Terminal - fragmentation

### `TF-01` — Gurney velocity - cylinder & sphere

$$
V_{\mathrm{cyl}} = \sqrt{2E}\left(\frac{M}{C}+\frac{1}{2}\right)^{-1/2}, \quad V_{\mathrm{sph}} = \sqrt{2E}\left(\frac{M}{C}+\frac{3}{5}\right)^{-1/2}
$$

- **Variables & Units:** sqrt(2E) Gurney constant G (m/s); M case mass (kg); C charge mass (kg)
- **Code Form:** `V_cyl = G*(M/C + 0.5)**-0.5; V_sph = G*(M/C + 0.6)**-0.5`
- **Validity & Assumptions:** Ideal; apply TF-03 corrections for end effects
- **Monte Carlo / Solver Role:** Sample M/C (tolerance), G (lot)
- **Primary Sources:** `S01; S05` | **Status:** `VERIFIED-SRC`

### `TF-02` — Gurney velocity - sandwiches

$$
V_{\mathrm{sym}} = G\left(\frac{2M}{C}+\frac{1}{3}\right)^{-1/2}, \quad V_{\mathrm{tamped}} = G\left(\frac{M}{C}+\frac{1}{3}\right)^{-1/2}
$$

- **Variables & Units:** N tamper mass (kg)
- **Code Form:** `see equation`
- **Validity & Assumptions:** Planar charges, EFP liners (first approx), demolition charges
- **Monte Carlo / Solver Role:** Demolition / plate charges
- **Primary Sources:** `S05` | **Status:** `VERIFIED-SRC`

### `TF-03` — Gurney constant estimate & axial velocity correction

$$
\sqrt{2E} \approx 0.338\,D, \quad V(x) = V_G\left(1 - e^{-2.3617 x/d}\right)\left(1 - 0.28806\,e^{-4.603(L-x)/d}\right)
$$

- **Variables & Units:** D detonation velocity (m/s); x axial position from initiated end; L length; d charge diameter
- **Code Form:** `G = 0.338*D_det; C_x = (1-exp(-2.3617*x/d))*(1-0.28806*exp(-4.603*(L-x)/d))`
- **Validity & Assumptions:** Cylindrical warheads; see S07 eq. 22-24 for other initiation modes
- **Monte Carlo / Solver Role:** Axial variation of fragment velocity along case
- **Primary Sources:** `S01; S07` | **Status:** `VERIFIED-SRC (S07 text partially OCR-degraded - confirm exponents)`

### `TF-04` — Mott fragment mass distribution

$$
N(>m) = \frac{M_0}{2 M_K^2}\exp\!\left(-\frac{\sqrt{m}}{M_K}\right), \quad M_K = B\,t^{5/16} d^{1/3}\left(1 + \frac{t}{d}\right)
$$

- **Variables & Units:** M0 case mass (lb); t wall thickness (in); d inside diameter (in); B Mott constant (lb^1/2 in^-7/16) (Explosives sheet); N(m) number heavier than m (m in lb)
- **Code Form:** `MK = B*t_in**(5/16)*d_in**(1/3)*(1 + t_in/d_in); Nt = M0_lb/(2*MK**2); m_avg = 2*MK**2`
- **Validity & Assumptions:** Mild steel cylinders, natural fragmentation
- **Monte Carlo / Solver Role:** Defines fragment population per detonation
- **Primary Sources:** `S01; S23` | **Status:** `VERIFIED-SRC (IATG 01.80 5.5.3)`

### `TF-05` — Mott inverse-CDF sampler

$$
m = M_K^2 (\ln U)^2, \quad U \sim \mathrm{Uniform}(0,1)
$$

- **Variables & Units:** U ~ Uniform(0,1)
- **Code Form:** `m = (MK*log(1/rng.random()))**2`
- **Validity & Assumptions:** Derived directly from TF-04
- **Monte Carlo / Solver Role:** Sample individual fragment masses
- **Primary Sources:** `S01` | **Status:** `STD-FORM (derived)`

### `TF-06` — Fragment presented area (THOR)

$$
\bar{A}_p = K\,m^{2/3}
$$

- **Variables & Units:** K = 0.3079 sphere, 0.3799 cube, 0.5199 random (cm2/g^(2/3)); m grams
- **Code Form:** `A_cm2 = K*m_g**(2/3)`
- **Validity & Assumptions:** Average over random orientation
- **Monte Carlo / Solver Role:** Drag & penetration input
- **Primary Sources:** `S07` | **Status:** `VERIFIED-SRC (S07 notes alternative K values in an example sheet)`

### `TF-07` — Fragment spray density in polar zone

$$
\rho_f = \frac{N_{\mathrm{zone}}}{\Omega R^2}, \quad \Omega = 2\pi(\cos\theta_1 - \cos\theta_2)
$$

- **Variables & Units:** N_zone fragments in polar zone; theta polar angles from warhead axis; R range (m)
- **Code Form:** `rho_f = N_zone/(2*pi*(cos(t1)-cos(t2))*R**2)`
- **Validity & Assumptions:** Point-source approximation (R >> warhead size)
- **Monte Carlo / Solver Role:** Expected density field; Poisson rate for hits
- **Primary Sources:** `S01; S09` | **Status:** `STD-FORM`

### `TF-08` — Taylor projection angle

$$
\sin\theta_T = \frac{V_0}{2 D}
$$

- **Variables & Units:** theta_T deflection of fragment from case normal toward detonation direction; D detonation velocity
- **Code Form:** `th_T = arcsin(V0/(2*D_det))`
- **Validity & Assumptions:** Cylindrical case, steady detonation
- **Monte Carlo / Solver Role:** Sets polar ejection angle of fragment belt
- **Primary Sources:** `S07; S09` | **Status:** `STD-FORM - verify against TP-16 method`

### `TF-09` — Poisson hit & kill probability

$$
P_{\mathrm{hit}} = 1 - e^{-\rho_f A_T}, \quad P_{\mathrm{kill}} = 1 - e^{-\rho_f A_T P_{k|h}}
$$

- **Variables & Units:** A_T target presented area (m2) (0.56 m2 person, IATG); P_k|h kill/injury per hit
- **Code Form:** `p_hit = 1 - exp(-rho_f*A_T)`
- **Validity & Assumptions:** Random independent fragment arrivals
- **Monte Carlo / Solver Role:** Expected-value mode; or sample hits ~ Poisson(rho_f*A_T)
- **Primary Sources:** `S01` | **Status:** `VERIFIED-SRC`

### `TF-10` — AASTP-1 critical fragment density from stacks

$$
q_f = \frac{Q_0 N_E}{R^2}\exp\!\left(-\sqrt{\frac{2 M_f}{M_0}}\right), \quad Q_0 = \frac{N_t}{4\pi}
$$

- **Variables & Units:** M_cr: low angle 2*E_cr/V_i^2; high angle (2*E_cr/(9.81*L))^(3/4); V_i = V0*exp(-R/L); E_cr = 79 J; critical density 1 per 56 m2
- **Code Form:** `qf = Q0/R**2*exp(-sqrt(2*Mf/M0))`
- **Validity & Assumptions:** AASTP-1 method as reproduced in IATG 01.80 Table 28
- **Monte Carlo / Solver Role:** Storage / stack scenarios
- **Primary Sources:** `S01` | **Status:** `VERIFIED-SRC`

### `TF-11` — Hazardous fragment kinetic-energy criterion

$$
E_k = \frac{1}{2} m V^2 \ge 79\,\mathrm{J}
$$

- **Variables & Units:** m (kg); V striking velocity (m/s)
- **Code Form:** `hazardous = 0.5*m*V**2 >= 79`
- **Validity & Assumptions:** NATO/DDESB criterion
- **Monte Carlo / Solver Role:** Count hazardous fragments per area
- **Primary Sources:** `S01; S10` | **Status:** `VERIFIED-SRC`

### `TF-12` — THOR residual velocity, residual mass, limit velocity

$$
V_r = V_s - 10^{c_1}(t A)^{a_1} m_s^{b_1}(\sec\theta)^{g_1} V_s^{\lambda_1}, \quad V_{50} = \left[10^{c_1}(t A)^{a_1} m_s^{b_1}(\sec\theta)^{g_1}\right]^{\frac{1}{1-\lambda_1}}
$$

- **Variables & Units:** Imperial THOR units: t (in), A (in2), m (grains), V (ft/s); coefficients THOR_Coefficients
- **Code Form:** `Vr = Vs - 10**c1*(t*A)**a1*ms**b1*(1/cos(th))**g1*Vs**l1`
- **Validity & Assumptions:** Steel fragments, 600-12,000 ft/s; up to ~1.9 oz
- **Monte Carlo / Solver Role:** Per-fragment perforation & residual state
- **Primary Sources:** `S07; S08` | **Status:** `FLAGGED — Governance Review`

### `TF-13` — De Marre (nickel-steel) penetration

$$
\frac{T}{D} = 5.021\times 10^{-5} D^{0.07144}\left[\frac{W}{D^3}\left(\frac{V}{C}\right)^2\cos^3\theta\right]^{0.71429}
$$

- **Variables & Units:** T, D in inches; W lb; V ft/s; C De Marre coefficient; Ob obliquity
- **Code Form:** `T = D*0.00005021*D**0.07144*((W/D**3)*(V/Cdm)**2*cos(ob)**3)**0.71429`
- **Validity & Assumptions:** Historical naval armour; use for cross-check only
- **Monte Carlo / Solver Role:** Cross-check
- **Primary Sources:** `S19` | **Status:** `VERIFIED-SRC`

### `TF-14` — Reinforced-concrete debris launch velocity & length distribution

$$
\mathrm{DLV} = C\sqrt{\frac{\mathrm{NEQ}}{V^{2/3} t \rho}}, \quad N(L) = \frac{N}{L_{\mathrm{av}}}\exp\!\left(-\frac{L}{L_{\mathrm{av}}}\right)
$$

- **Variables & Units:** NEQ (kg TNT); V room volume (m3); t wall thickness (m); rho wall density
- **Code Form:** `DLV = 525*sqrt(NEQ/(V**(2/3)*t*rho))`
- **Validity & Assumptions:** Internal explosions in RC structures; L_av values restricted (IATG)
- **Monte Carlo / Solver Role:** Debris throw
- **Primary Sources:** `S01` | **Status:** `VERIFIED-SRC`

### `TF-15` — TP-14 consequence probability by bin & union

$$
P_{\mathrm{bin}} = V_{\mathrm{bin}}\left(1 - e^{-\mathrm{CA}_{\mathrm{bin}} N_{\mathrm{bin}}}\right), \quad P_{\mathrm{tot}} = P_{\mathrm{high}} + P_{\mathrm{low}}(1 - P_{\mathrm{high}})
$$

- **Variables & Units:** CA concern area; V vulnerability; N fragments per bin
- **Code Form:** `P_bin = V*(1-exp(-CA*N)); P_tot = 1 - prod(1 - P_bin)`
- **Validity & Assumptions:** DDESB TP-14 method as summarised in IATG
- **Monte Carlo / Solver Role:** Personnel risk at exposed sites
- **Primary Sources:** `S01` | **Status:** `VERIFIED-SRC`

### `TF-16` — Velocity-coupled dynamic controlled fragmentation spray & areal density

$$
V_{\mathrm{dyn}} = \sqrt{V_0^2 + V_w^2 + 2V_0 V_w\cos\theta_s}, \quad \theta_{\mathrm{dyn}} = \operatorname{atan2}(V_0\sin\theta_s,\; V_w + V_0\cos\theta_s)
$$

- **Variables & Units:** V0 static ejection speed (m/s); Vw warhead speed (m/s); theta_s static angle (deg); areal density (frags/m^2)
- **Code Form:** `tf_16_controlled_frag_dynamic_spray(v0_frag_mps=1650.0, v_warhead_mps=820.0, static_angle_deg=90.0, half_zone_deg=12.0, n_frags=420, range_m=15.0)`
- **Validity & Assumptions:** Rigid-body vector superposition of static Gurney/Taylor ejection and terminal velocity
- **Monte Carlo / Solver Role:** Models dynamic spray forward throw & areal density in terminal_frag.evaluate_dynamic_fragment_spray
- **Primary Sources:** `S130; S05` | **Status:** `VERIFIED-SRC`

---

## Terminal - penetration

### `TP-01` — Lanz-Odermatt long-rod penetration

$$
\frac{P}{L_w} = a\,\coth\!\left(b_0 + b_1\frac{L_w}{D}\right)\cos^m\!\phi\sqrt{\frac{\rho_p}{\rho_t}}\exp\!\left(-\frac{s^2}{V^2}\right)
$$

- **Variables & Units:** b0 0.283; b1 0.0656; m -0.224; a, c0, c1 per rod material (Penetration sheet); L_w working length; BHN target Brinell
- **Code Form:** `P = Lw*a/tanh(b0 + b1*Lw/D)*cos(phi)**m*sqrt(rho_p/rho_t)*exp(-s2/V**2)`
- **Validity & Assumptions:** Semi-infinite / finite RHA; 1000-2000 m/s
- **Monte Carlo / Solver Role:** Sample V (MV & range), obliquity, BHN
- **Primary Sources:** `S18; S39` | **Status:** `FLAGGED — Governance Review`

### `TP-02` — Shaped-charge hydrodynamic penetration (Birkhoff)

$$
P = L\sqrt{\frac{\rho_j}{\rho_t}}
$$

- **Variables & Units:** L effective jet length (m); rho_j jet density; rho_t target density
- **Code Form:** `P = L_jet*sqrt(rho_j/rho_t)`
- **Validity & Assumptions:** Upper-limit, continuous jet, optimum standoff
- **Monte Carlo / Solver Role:** Sample effective jet length (standoff, breakup, fuze delay)
- **Primary Sources:** `S20` | **Status:** `VERIFIED-SRC`

### `TP-03` — Standoff / jet breakup degradation

$$
P(\mathrm{SO}) = P_{\mathrm{opt}}\,g\!\left(\frac{\mathrm{SO}}{\mathrm{CD}}\right)
$$

- **Variables & Units:** SO standoff; CD charge diameter
- **Code Form:** `P = P_opt*interp(SO_over_CD, curve)`
- **Validity & Assumptions:** Must be fitted per charge design
- **Monte Carlo / Solver Role:** Captures fuze-delay & obliquity effects
- **Primary Sources:** `S20` | **Status:** `STD-FORM (curve is user data)`

### `TP-04` — Lambert-Jonas residual velocity

$$
V_r = a\left(V_s^p - V_{\mathrm{bl}}^p\right)^{1/p} \quad (V_s > V_{\mathrm{bl}})
$$

- **Variables & Units:** V_bl ballistic limit (m/s); a, p fitted (p ~ 2 for rigid projectiles)
- **Code Form:** `Vr = a*(Vs**p - Vbl**p)**(1/p) if Vs > Vbl else 0`
- **Validity & Assumptions:** Fitted to test data per projectile/target pair
- **Monte Carlo / Solver Role:** Residual velocity after barrier
- **Primary Sources:** `S38` | **Status:** `STD-FORM`

### `TP-05` — Line-of-sight thickness

$$
t_{\mathrm{LOS}} = \frac{t}{\cos\theta}
$$

- **Variables & Units:** theta obliquity from plate normal
- **Code Form:** `t_los = t/cos(th)`
- **Validity & Assumptions:** Ignores ricochet & normalisation
- **Monte Carlo / Solver Role:** Pre-processor for all penetration models
- **Primary Sources:** `S26` | **Status:** `STD-FORM`

### `TP-06` — Probability of perforation vs striking velocity

$$
P(\mathrm{perf} \mid V) = \Phi\!\left(\frac{V - V_{50}}{\sigma_{V_{50}}}\right)
$$

- **Variables & Units:** V50 ballistic limit; sigma from test series
- **Code Form:** `p_perf = Phi((V - V50)/s50)`
- **Validity & Assumptions:** Probit (normal) dose-response; logistic alternative
- **Monte Carlo / Solver Role:** Converts deterministic V50 to probability
- **Primary Sources:** `S26` | **Status:** `STD-FORM`

### `TP-07` — Rosenberg-Dekel rigid-penetrator cavity-expansion ballistic limit

$$
V_{bl} = \sqrt{\frac{2\,R_t\,H_{\mathrm{los}}}{\rho_p\,L_{\mathrm{eff}}}\,f\!\left(\frac{H}{D}\right)}
$$

- **Variables & Units:** H plate thickness (mm); D, L penetrator dims (mm); Rt cavity-expansion resistance (GPa); V_bl ballistic limit (m/s)
- **Code Form:** `tp_07_rosenberg_dekel_perforation(plate_thickness_mm=20.0, penetrator_diam_mm=7.62, penetrator_len_mm=28.0, rho_p_kg_m3=7850.0, target_strength_gpa=4.8, obliquity_deg=0.0)`
- **Validity & Assumptions:** Non-deforming rigid penetrator defeating metallic armor plate via cylindrical cavity expansion
- **Monte Carlo / Solver Role:** Provides metallic backing plate perforation limit in advanced_armor.evaluate_ceramic_composite_armor_v50
- **Primary Sources:** `S131; S133` | **Status:** `VERIFIED-SRC`

### `TP-08` — Florence / Zaera-Sanchez-Galvez ceramic-composite armor V50 limit

$$
V_{50} = \sqrt{\frac{\varepsilon_b\,\sigma_b\,h_b}{0.91\,m_p\,f(a)}}, \quad f(a) = \frac{m_p}{\left[m_p + (M_c + M_b)\pi a^2\right]\pi a^2}, \quad a = r_p + 2 h_c
$$

- **Variables & Units:** a ceramic conoid radius (mm); M_c, M_b areal densities (kg/m^2); sigma_b backing UTS (MPa); eps_b failure strain
- **Code Form:** `tp_08_zaera_florence_ceramic_armor(proj_mass_g=9.5, proj_diam_mm=7.62, ceramic_thk_mm=8.0, ceramic_rho_kg_m3=3200.0, backing_thk_mm=6.0, backing_rho_kg_m3=2700.0, backing_sigma_mpa=450.0, backing_strain_fail=0.10)`
- **Validity & Assumptions:** 63-deg ceramic fracture conoid distributing load onto ductile metallic/FRP backing plate
- **Monte Carlo / Solver Role:** Adds ceramic tile V50 check to tandem/composite armor analysis in advanced_armor.py
- **Primary Sources:** `S132; S133` | **Status:** `VERIFIED-SRC`

---

## Target vulnerability

### `TV-01` — Carleton damage function

$$
P_k(x,y) = \exp\!\left[-\left(\frac{x^2}{R_x^2} + \frac{y^2}{R_y^2}\right)\right], \quad A_L = \pi R_x R_y
$$

- **Variables & Units:** R_x, R_y range/deflection damage parameters (m); A_L lethal area (m2)
- **Code Form:** `pk = exp(-(x**2/Rx**2 + y**2/Ry**2))`
- **Validity & Assumptions:** Gaussian fall-off; replaces explicit fragment model in fast mode
- **Monte Carlo / Solver Role:** Per-impact Pk
- **Primary Sources:** `S22` | **Status:** `VERIFIED-SRC (form)`

### `TV-02` — Cookie-cutter damage function

$$
P_k(r) = \mathbf{1}_{r \le R_L}
$$

- **Variables & Units:** LR lethal radius (m)
- **Code Form:** `pk = (r <= LR)*1.0`
- **Validity & Assumptions:** Crude; useful as bound
- **Monte Carlo / Solver Role:** Fast mode / bounds
- **Primary Sources:** `S22` | **Status:** `STD-FORM`

### `TV-03` — SSPK - cookie-cutter vs circular normal

$$
\mathrm{SSPK} = 1 - \exp\!\left(-\frac{R_L^2}{2\sigma^2}\right) = 1 - 0.5^{(R_L/\mathrm{CEP})^2}
$$

- **Variables & Units:** sigma circular error per axis (m)
- **Code Form:** `sspk = 1 - 0.5**((LR/CEP)**2)`
- **Validity & Assumptions:** Zero bias, point target
- **Monte Carlo / Solver Role:** Analytic check
- **Primary Sources:** `S21; S22` | **Status:** `STD-FORM (derived)`

### `TV-04` — SSPK - Carleton vs circular normal

$$
\mathrm{SSPK} = \frac{R^2}{R^2 + 2\sigma^2} = \frac{A_L}{A_L + 2\pi\sigma^2}
$$

- **Variables & Units:** R = R_x = R_y (m)
- **Code Form:** `sspk = R**2/(R**2 + 2*sigma**2)`
- **Validity & Assumptions:** Zero bias, point target; with bias multiply by exp(-b^2/(R^2+2 sigma^2))
- **Monte Carlo / Solver Role:** Analytic check for MC_Demo
- **Primary Sources:** `S22` | **Status:** `STD-FORM (derived)`

### `TV-05` — Multiple independent rounds

$$
P_{K,n} = 1 - \prod_{i=1}^n (1 - \mathrm{SSPK}_i)
$$

- **Variables & Units:** -
- **Code Form:** `pk_n = 1 - prod(1 - sspk)`
- **Validity & Assumptions:** Only valid if errors independent; correlated bias -> use full MC
- **Monte Carlo / Solver Role:** Shows why MC is needed with shared bias
- **Primary Sources:** `S22` | **Status:** `STD-FORM`

### `TV-06` — Expected fractional damage of area target

$$
\mathrm{FD} = \frac{1}{A_{\mathrm{tgt}}}\iint_{A_{\mathrm{tgt}}} \left[1 - \prod_i \left(1 - P_k(x-x_i, y-y_i)\right)\right] dA
$$

- **Variables & Units:** Grid resolution << R_x
- **Code Form:** `fd = mean over grid cells of 1 - prod(1 - pk(cell - impacts))`
- **Validity & Assumptions:** Numerical integration over grid
- **Monte Carlo / Solver Role:** Main MC output for area targets
- **Primary Sources:** `S22` | **Status:** `STD-FORM`

### `TV-07` — Lethal area from fragment field

$$
A_L = \iint_{\mathbb{R}^2} P_k(x, y)\,dx\,dy
$$

- **Variables & Units:** P_k from TF-07/TF-09 with target posture
- **Code Form:** `AL = sum(pk_grid)*dA`
- **Validity & Assumptions:** Defines Carleton parameters from detailed fragment model
- **Monte Carlo / Solver Role:** Calibrate fast mode
- **Primary Sources:** `S22` | **Status:** `STD-FORM`

### `TV-08` — Mechanism union (blast, fragment, thermal)

$$
P_{\mathrm{total}} = 1 - (1 - P_{\mathrm{blast}})(1 - P_{\mathrm{frag}})(1 - P_{\mathrm{thermal}})
$$

- **Variables & Units:** -
- **Code Form:** `p = 1 - (1-pb)*(1-pf)*(1-pt)`
- **Validity & Assumptions:** Independence assumption
- **Monte Carlo / Solver Role:** Combine mechanisms per target element
- **Primary Sources:** `S01` | **Status:** `STD-FORM`

---

## MC statistics

### `MC-01` — Estimator mean & standard error

$$
\bar{x} = \frac{1}{N}\sum_{i=1}^N x_i, \quad \mathrm{SE} = \frac{s}{\sqrt{N}}, \quad N_{\mathrm{req}} = \left(\frac{z s}{E}\right)^2
$$

- **Variables & Units:** E target half-width; z = 1.96 (95%)
- **Code Form:** `se = x.std(ddof=1)/sqrt(N); N_req = (z*s/E)**2`
- **Validity & Assumptions:** CLT
- **Monte Carlo / Solver Role:** Convergence / stopping rule
- **Primary Sources:** `S33` | **Status:** `STD-FORM`

### `MC-02` — Proportion estimate & Wilson interval

$$
\mathrm{CI}_{\mathrm{Wilson}} = \frac{\hat{p} + \frac{z^2}{2N} \pm z\sqrt{\frac{\hat{p}(1-\hat{p})}{N} + \frac{z^2}{4N^2}}}{1 + \frac{z^2}{N}}
$$

- **Variables & Units:** k successes in N
- **Code Form:** `see equation`
- **Validity & Assumptions:** Better than Wald for small p (UXO, Pk tails)
- **Monte Carlo / Solver Role:** Pk, P(UXO), P(hit) reporting
- **Primary Sources:** `S33` | **Status:** `STD-FORM`

### `MC-03` — Inverse-transform sampling

$$
X = F^{-1}(U), \quad U \sim \mathrm{Uniform}(0,1)
$$

- **Variables & Units:** F CDF of target distribution
- **Code Form:** `x = dist.ppf(rng.random())`
- **Validity & Assumptions:** Any continuous distribution with invertible CDF
- **Monte Carlo / Solver Role:** Base sampler (also used with LHS)
- **Primary Sources:** `S33` | **Status:** `STD-FORM`

### `MC-04` — Box-Muller normal generator

$$
Z_1 = \sqrt{-2\ln U_1}\cos(2\pi U_2), \quad Z_2 = \sqrt{-2\ln U_1}\sin(2\pi U_2)
$$

- **Variables & Units:** U1, U2 ~ U(0,1)
- **Code Form:** `z1 = sqrt(-2*log(u1))*cos(2*pi*u2)`
- **Validity & Assumptions:** Use library normal in production
- **Monte Carlo / Solver Role:** Normal deviates
- **Primary Sources:** `S34` | **Status:** `VERIFIED-SRC`

### `MC-05` — Latin hypercube sampling

$$
U_{i,j} = \frac{\pi_j(i) - 1 + V_{i,j}}{N}, \quad V_{i,j} \sim \mathrm{Uniform}(0,1)
$$

- **Variables & Units:** N strata; perm independent per input
- **Code Form:** `u = (rng.permutation(N) + rng.random(N))/N per dimension`
- **Validity & Assumptions:** Variance reduction for smooth responses
- **Monte Carlo / Solver Role:** Recommended default sampler
- **Primary Sources:** `S33` | **Status:** `VERIFIED-SRC (method)`

### `MC-06` — Two-loop (nested) MC

$$
\theta_k \sim p_{\mathrm{epistemic}}(\theta), \quad X_{k,j} \sim p_{\mathrm{aleatory}}(x \mid \theta_k)
$$

- **Variables & Units:** K outer, N inner
- **Code Form:** `for k in range(K): th = sample_epistemic(); stats[k] = inner_mc(th, N)`
- **Validity & Assumptions:** Separates lack-of-knowledge from randomness
- **Monte Carlo / Solver Role:** Dud-rate, TNT eq., coefficient uncertainty
- **Primary Sources:** `S33` | **Status:** `STD-FORM`

### `MC-09` — Quantiles & hazard distance

$$
D_q = Q_q(D_{\max}), \quad q \in \{0.90, 0.99, 0.999\}
$$

- **Variables & Units:** q quantile
- **Code Form:** `Dq = np.quantile(dmax, q)`
- **Validity & Assumptions:** Tail estimates need large N or importance sampling
- **Monte Carlo / Solver Role:** Hazard-distance outputs vs TB-15 lines
- **Primary Sources:** `S33` | **Status:** `STD-FORM`

### `MC-10` — Sensitivity (rank correlation / Sobol)

$$
\rho_s = \mathrm{Spearman}(X_j, Y), \quad S_j = \frac{\mathrm{Var}(\mathbb{E}[Y \mid X_j])}{\mathrm{Var}(Y)}
$$

- **Variables & Units:** X inputs, Y output
- **Code Form:** `rho = spearmanr(X[:,j], Y); Sobol via Saltelli scheme`
- **Validity & Assumptions:** Global sensitivity
- **Monte Carlo / Solver Role:** Identify dominant error sources
- **Primary Sources:** `S33` | **Status:** `STD-FORM`

---

## MC numerics

### `MC-07` — Runge-Kutta 4 integrator & event location

$$
\mathbf{y}_{n+1} = \mathbf{y}_n + \frac{\Delta t}{6}(\mathbf{k}_1 + 2\mathbf{k}_2 + 2\mathbf{k}_3 + \mathbf{k}_4)
$$

- **Variables & Units:** dt time step
- **Code Form:** `k1=f(t,y); k2=f(t+dt/2, y+dt*k1/2); k3=f(t+dt/2, y+dt*k2/2); k4=f(t+dt, y+dt*k3); y+=dt*(k1+2*k2+2*k3+k4)/6`
- **Validity & Assumptions:** Use adaptive RK45 (Dormand-Prince) for long flights
- **Monte Carlo / Solver Role:** Trajectory core
- **Primary Sources:** `S27` | **Status:** `STD-FORM`

### `MC-08` — Reproducible RNG streams

$$
\mathrm{SeedSequence}(s) \xrightarrow{\mathrm{spawn}(k)} \{\mathrm{rng}_1, \dots, \mathrm{rng}_k\}
$$

- **Variables & Units:** seed (int)
- **Code Form:** `ss = np.random.SeedSequence(seed); rngs = [np.random.default_rng(s) for s in ss.spawn(k)]`
- **Validity & Assumptions:** Parallel-safe
- **Monte Carlo / Solver Role:** Reproducibility & common random numbers for A/B comparisons
- **Primary Sources:** `S33` | **Status:** `STD-FORM`

---

## Compressible aero & shock physics

### `EA-01` — Sutherland dynamic air viscosity law

$$
\mu(T) = 1.458\times 10^{-6}\,\frac{T^{3/2}}{T + 110.4}\;[\mathrm{Pa\cdot s}]
$$

- **Variables & Units:** T temperature (K); mu dynamic viscosity (Pa*s)
- **Code Form:** `ea_01_sutherland_viscosity(temp_k)`
- **Validity & Assumptions:** Dry continuum ideal gas, 100 K <= T <= 1900 K
- **Monte Carlo / Solver Role:** Reynolds number evaluation for sphere/pellet drag
- **Primary Sources:** `S116; S16` | **Status:** `VERIFIED-SRC`

### `EA-02` — CIPM-2007 moist air density equation

$$
\rho = \frac{p M_a}{Z R T}\left[1 - x_v\left(1 - \frac{M_v}{M_a}\right)\right]
$$

- **Variables & Units:** p pressure (Pa); T temp (C); RH relative humidity (0..1); rho air density (kg/m3)
- **Code Form:** `ea_02_cipm2007_air_density(temp_c, pressure_pa, rh_frac)`
- **Validity & Assumptions:** Picard et al. (2008) CIPM-2007 metrological humid air density
- **Monte Carlo / Solver Role:** Couples met humidity into drag & acoustic speed
- **Primary Sources:** `S90` | **Status:** `VERIFIED-SRC`

### `EA-03` — Morrison (2013) incompressible smooth-sphere drag

$$
C_d(\mathrm{Re}) = \frac{24}{\mathrm{Re}} + \frac{2.6(\mathrm{Re}/5)}{1+(\mathrm{Re}/5)^{1.52}} + \frac{0.411(\mathrm{Re}/2.63\times 10^5)^{-7.94}}{1+(\mathrm{Re}/2.63\times 10^5)^{-8}} + \frac{0.25(\mathrm{Re}/10^6)}{1+\mathrm{Re}/10^6}
$$

- **Variables & Units:** Re Reynolds number (-); Cd drag coefficient (-)
- **Code Form:** `ea_03_morrison_sphere_drag(re)`
- **Validity & Assumptions:** Smooth rigid sphere, M < 0.35, 1e-3 <= Re <= 2e6
- **Monte Carlo / Solver Role:** Baseline C1-smooth drag across Stokes, Allen, Newton, drag crisis
- **Primary Sources:** `S72` | **Status:** `VERIFIED-SRC`

### `EA-04` — Singh et al. (2022) universal compressible-rarefied sphere drag

$$
C_d(\mathrm{Re}, M) = \left[C_{d,c}(\mathrm{Re}_s, M) - C_{d,\mathrm{fm}}(s)\right]\phi(\mathrm{Kn}_s) + C_{d,\mathrm{fm}}(s)
$$

- **Variables & Units:** Re Reynolds number; M Mach number; Cd drag coefficient (-)
- **Code Form:** `ea_04_singh_universal_sphere_drag(re, mach)`
- **Validity & Assumptions:** All-Mach, all-Re, continuum to free-molecular single closed-form fit
- **Monte Carlo / Solver Role:** High-Mach transonic shock drag comparison & V&V benchmark
- **Primary Sources:** `S105; S69; S71` | **Status:** `VERIFIED-SRC`

### `EA-05` — Prandtl-von Karman logarithmic boundary-layer wind shear

$$
u(z) = u_{\mathrm{ref}}\,\frac{\ln(z / z_0)}{\ln(z_{\mathrm{ref}} / z_0)}
$$

- **Variables & Units:** z height AGL (m); z0 aerodynamic roughness length (m); u_ref reference wind (m/s)
- **Code Form:** `ea_05_log_law_wind_profile(altitude_m, wind_ref_mps, z_ref_m, z0_m)`
- **Validity & Assumptions:** Neutral atmospheric surface layer, z > z0
- **Monte Carlo / Solver Role:** True 3-DoF height-varying wind profile for shotgun pellets & mortars
- **Primary Sources:** `S113` | **Status:** `STD-FORM`

### `EA-06` — Didion flat-fire crosswind lag drift

$$
y_{\mathrm{drift}} = w_{\mathrm{cross}}\left(t_{\mathrm{flight}} - \frac{R}{v_0}\right)
$$

- **Variables & Units:** w_cross crosswind (m/s); t_flight actual TOF (s); R range (m); v0 muzzle velocity (m/s)
- **Code Form:** `ea_06_didion_crosswind_drift(crosswind_mps, tof_s, range_m, v0_mps)`
- **Validity & Assumptions:** Flat-fire small-angle approximation with quadratic drag slowdown
- **Monte Carlo / Solver Role:** Fast analytical wind-drift oracle against 3-DoF RK4
- **Primary Sources:** `S27; S43` | **Status:** `STD-FORM`

### `EA-07` — Supersonic Mach cone half-angle

$$
\mu_{\mathrm{Mach}} = \arcsin\!\left(\frac{1}{M}\right) \quad (M \ge 1)
$$

- **Variables & Units:** M Mach number (-); mu Mach cone half-angle (deg / rad)
- **Code Form:** `ea_07_mach_cone_angle(mach)`
- **Validity & Assumptions:** Steady supersonic inviscid disturbance wave propagation
- **Monte Carlo / Solver Role:** Transonic/supersonic wave-drag cone & ballistic crack timing
- **Primary Sources:** `S27; S105` | **Status:** `STD-FORM`

### `EA-08` — Rankine-Hugoniot normal shock jump relations

$$
\frac{p_2}{p_1} = 1 + \frac{2\gamma}{\gamma+1}(M^2 - 1), \quad \frac{\rho_2}{\rho_1} = \frac{(\gamma+1)M^2}{2 + (\gamma-1)M^2}, \quad M_2^2 = \frac{1 + \frac{\gamma-1}{2}M^2}{\gamma M^2 - \frac{\gamma-1}{2}}
$$

- **Variables & Units:** M >= 1 upstream Mach number; gamma specific heat ratio (1.4); p2/p1, rho2/rho1, T2/T1 ratios
- **Code Form:** `ea_08_normal_shock_jump(mach, gamma=1.4)`
- **Validity & Assumptions:** 1D steady adiabatic normal shock in calorically perfect gas
- **Monte Carlo / Solver Role:** Bow-shock stagnation jump & airburst shock-front state explainer
- **Primary Sources:** `S11; S27` | **Status:** `STD-FORM`

### `EA-09` — Airburst Mach-stem triple-point trajectory (UFC 3-340-02)

$$
\lambda_m = \frac{R_{\mathrm{ground}}}{H_{\mathrm{HOB}}}, \quad h_{\mathrm{TP}}(R) = c_m\,\left(R - R_{\mathrm{trans}}\right)_{+} \quad \left(R_{\mathrm{trans}} \approx H_{\mathrm{HOB}}\tan\alpha_m\right)
$$

- **Variables & Units:** H_HOB height of burst (m); W_TNT TNT equivalent (kg); R_ground range (m); h_TP triple-point height (m)
- **Code Form:** `ea_09_mach_stem_triple_point(hob_m, ground_range_m, w_tnt_kg)`
- **Validity & Assumptions:** Rigid ground regular-to-Mach reflection above critical incidence angle
- **Monte Carlo / Solver Role:** Explains airburst triple-point coalescence vs ground burst in UFC 3-340-02
- **Primary Sources:** `S11; S01` | **Status:** `VERIFIED-SRC`

### `EA-10` — Oblique shock theta-beta-M relation

$$
\tan\theta = 2\cot\beta\,\frac{M_1^2\sin^2\beta - 1}{M_1^2(\gamma + \cos 2\beta) + 2}, \quad M_{n1} = M_1\sin\beta
$$

- **Variables & Units:** M1 upstream Mach; theta wedge deflection (deg); beta shock angle (deg); gamma specific heat ratio
- **Code Form:** `ea_10_oblique_shock_theta_beta_m(mach, wedge_deg, gamma=1.4)`
- **Validity & Assumptions:** 2D steady inviscid attached weak oblique shock (falls back to detached normal shock when theta > theta_max)
- **Monte Carlo / Solver Role:** Supersonic ogive nose shock angle, wave drag, and stagnation pressure loss
- **Primary Sources:** `S27; S105` | **Status:** `STD-FORM`

### `EA-11` — Prandtl-Meyer supersonic expansion fan

$$
\nu(M) = \sqrt{\frac{\gamma+1}{\gamma-1}}\arctan\!\sqrt{\frac{\gamma-1}{\gamma+1}(M^2-1)} - \arctan\!\sqrt{M^2-1}, \quad \nu(M_2) = \nu(M_1) + \theta
$$

- **Variables & Units:** M1/M2 Mach numbers >= 1; theta expansion turn angle (deg); nu Prandtl-Meyer angle (deg)
- **Code Form:** `ea_11_prandtl_meyer_expansion(mach, turn_deg, gamma=1.4)`
- **Validity & Assumptions:** Steady 2D isentropic supersonic expansion around convex boattail/shoulder corner
- **Monte Carlo / Solver Role:** Boattail shoulder expansion pressure drop & base-pressure estimation
- **Primary Sources:** `S15; S27` | **Status:** `STD-FORM`

### `EA-12` — Fay-Riddell / Sutton-Graves hypersonic stagnation heat flux & Lees Cp,max

$$
\dot{q}_s = k_{\mathrm{SG}}\,\sqrt{\frac{\rho_\infty}{R_n}}\,V_\infty^3, \quad C_{p,\max} = \frac{2}{\gamma M^2}\!\left[\frac{p_{02}}{p_\infty} - 1\right]
$$

- **Variables & Units:** V velocity [m/s]; rho [kg/m^3]; R_n nose radius [m]; k_SG = 1.7415e-4 SI air constant; q_dot_s [MW/m^2]
- **Code Form:** `ea_12_fay_riddell_stagnation_heating(velocity_mps=2100.0, rho_kg_m3=1.225, nose_radius_m=0.012, temp_k=288.15)`
- **Validity & Assumptions:** Cold-wall laminar stagnation heating for blunt bodies in equilibrium air (Fay & Riddell 1958; Lees 1956)
- **Monte Carlo / Solver Role:** Evaluates thermal nose-tip loading on high-Mach kinetic penetrators & interceptors
- **Primary Sources:** `S149; S150` | **Status:** `VERIFIED-SRC`

---

## C-UAS ballistics & armor terminal effects

### `CU-01` — Optimal circular-normal shotgun pattern radius

$$
R_{\mathrm{opt}} = \sqrt{2\,\sigma_{\mathrm{aim}}^2\,\ln\!\left(1 + \frac{N\,A_{\mathrm{tgt}}}{2\pi\,\sigma_{\mathrm{aim}}^2}\right)}
$$

- **Variables & Units:** N pellet count; A_tgt vulnerable area (m2); sigma_aim 1D aiming jitter (m)
- **Code Form:** `cu_01_optimal_pattern_radius(n_pellets, a_target_m2, sigma_aim_m)`
- **Validity & Assumptions:** Exact first-order maximization of disk-pattern SSPK under 2D Gaussian aim error
- **Monte Carlo / Solver Role:** Choke / barrel spread optimization in C-UAS Stage 1
- **Primary Sources:** `S43; S94; S107` | **Status:** `VERIFIED-SRC`

### `CU-02` — Negative-binomial overdispersed shot-cloud hit probability

$$
\mathrm{Var}(K) = \mu + \frac{\mu^2}{\kappa}, \quad P(K \ge 1) = 1 - \left(\frac{\kappa}{\kappa + \mu}\right)^\kappa
$$

- **Variables & Units:** mu expected pellet hits on target; kappa > 0 clumping shape parameter
- **Code Form:** `cu_02_negative_binomial_hit_prob(mu_hits, kappa_clump)`
- **Validity & Assumptions:** Gamma-Poisson compound pellet arrival accounting for barrel flyer/wad clumping
- **Monte Carlo / Solver Role:** Propagates shot-string / flyer overdispersion into Pk uncertainty
- **Primary Sources:** `S43; S81` | **Status:** `VERIFIED-SRC`

### `CU-03` — Recht-Ipson (1963) ballistic perforation & oblique ricochet residual velocity

$$
V_r = a\,\sqrt{\max\!\left(0,\; V_s^2 - V_{\mathrm{bl}}(\theta)^2\right)}, \quad a = \frac{m_p}{m_p + m_{\mathrm{plug}}}
$$

- **Variables & Units:** V_s striking velocity (m/s); V50_0 normal limit (m/s); theta obliquity (deg); a plug mass ratio
- **Code Form:** `cu_03_recht_ipson_residual_velocity(v_strike_mps, v50_normal_mps, obliquity_deg, a_plug=1.0)`
- **Validity & Assumptions:** Rigid/blunt fragment perforation conservation of momentum & shear energy
- **Monte Carlo / Solver Role:** Oblique CFRP drone shell ricochet cutoff & residual fragment energy
- **Primary Sources:** `S75; S83` | **Status:** `VERIFIED-SRC`

### `CU-04` — Wen (2000) FRP / CFRP composite laminate ballistic limit

$$
V_{50} = \frac{\pi \Gamma \sqrt{\rho_t \sigma_e}\,D^2 T}{4 m_p} + \sqrt{\left(\frac{\pi \Gamma \sqrt{\rho_t \sigma_e}\,D^2 T}{4 m_p}\right)^2 + \frac{\pi \Gamma \sigma_e D^2 T}{2 m_p}}
$$

- **Variables & Units:** m_p projectile mass (kg); D diameter (m); T laminate thickness (m); sigma_e quasistatic linear elastic limit (Pa)
- **Code Form:** `cu_04_wen_frp_ballistic_limit(projectile_mass_kg, diameter_m, thickness_m, rho_t_kg_m3, sigma_e_pa)`
- **Validity & Assumptions:** Carbon/glass FRP laminates struck by blunt/hemispherical/conical projectiles
- **Monte Carlo / Solver Role:** CFRP drone frame perforation & V50 priors (EP-18..EP-21)
- **Primary Sources:** `S92; S106` | **Status:** `VERIFIED-SRC`

### `CU-05` — FAA shear-plugging metallic airframe ballistic limit

$$
V_{50} = \sqrt{\frac{2\pi\,d\,t^2\,\tau_y\,C_s}{m_p}}
$$

- **Variables & Units:** d projectile diameter (m); t skin thickness (m); tau_y shear yield (Pa); Cs empirical shear factor
- **Code Form:** `cu_05_faa_shear_plugging_v50(mass_kg, diameter_m, thickness_m, tau_y_pa, cs_coeff)`
- **Validity & Assumptions:** DOT/FAA/AR-04/8 aluminum/titanium thin airframe shear plugging
- **Monte Carlo / Solver Role:** Aluminum UAV fuselage & motor bell skin penetration checks
- **Primary Sources:** `S93` | **Status:** `VERIFIED-SRC`

### `CU-06` — SAAMI / momentum-balance shotgun recoil impulse

$$
I_{\mathrm{rec}} = (m_{\mathrm{shot}} + m_{\mathrm{wad}} + k_{\mathrm{gas}} m_{\mathrm{pwdr}})\,V_0, \quad E_{\mathrm{free}} = \frac{I_{\mathrm{rec}}^2}{2 M_{\mathrm{gun}}}
$$

- **Variables & Units:** m_shot/m_wad/m_pwdr masses (kg); V0 muzzle velocity (m/s); k_gas gas factor (~1.75)
- **Code Form:** `cu_06_saami_recoil_impulse(shot_mass_kg, powder_mass_kg, v0_mps, gun_mass_kg)`
- **Validity & Assumptions:** SAAMI shotshell impulse momentum balance for UGV/gimbal structural loads
- **Monte Carlo / Solver Role:** Turret gimbal peak torque & bolt-shear sizing
- **Primary Sources:** `S91; S26` | **Status:** `VERIFIED-SRC`

### `CU-07` — Swept rotor-disk solidity & blade-strike probability

$$
\sigma_{\mathrm{sol}} = \frac{B_{\mathrm{blades}}\,\bar{c}}{\pi R_{\mathrm{rotor}}}, \quad P_{\mathrm{strike}} = 1 - \left(1 - \sigma_{\mathrm{sol}}\min\!\left(1, \frac{\omega_{\mathrm{rot}} L_{\mathrm{pass}}}{v_p}\right)\right)_{\mathrm{clipped}}
$$

- **Variables & Units:** B_blades blade count; c_bar mean chord (m); R_rotor radius (m); rpm rotor speed; v_p pellet speed (m/s)
- **Code Form:** `cu_07_rotor_blade_strike_prob(n_blades, chord_m, rotor_radius_m, rpm, pellet_speed_mps, pellet_dia_m)`
- **Validity & Assumptions:** Kinematic disk dwell vs finite blade thickness & pellet diameter
- **Monte Carlo / Solver Role:** Distinguishes rotor swept disk area from physical blade strike probability
- **Primary Sources:** `S49; S107` | **Status:** `VERIFIED-SRC`

### `CU-08` — Forrestal-Frew ogive-nose concrete cavity-expansion penetration

$$
P = 4a + \frac{M}{2\pi a^2 N^*\rho}\ln\!\left(1 + \frac{N^*\rho V_1^2}{S f_c^\prime}\right), \quad S = 82.6\,(f_{c,\mathrm{MPa}}^\prime)^{-0.544}
$$

- **Variables & Units:** a radius (m); M mass (kg); N* ogive nose factor; fc_prime concrete compressive strength (MPa); rho concrete density
- **Code Form:** `cu_08_forrestal_concrete_penetration(mass_kg, diameter_m, velocity_mps, crh_psi, fc_mpa)`
- **Validity & Assumptions:** Rigid non-deforming ogive projectile normal impact into unreinforced/lightly reinforced concrete
- **Monte Carlo / Solver Role:** Bunker/slab penetration depth solver in terminal_concrete.py
- **Primary Sources:** `S73; S111; S118` | **Status:** `VERIFIED-SRC`

### `CU-09` — Modified NDRC concrete depth, perforation & scabbing limits

$$
G_{\mathrm{NDRC}} = \frac{180 N M}{d^{2.8}\sqrt{f_c^\prime}}\left(\frac{V}{1000}\right)^{1.8}, \quad \frac{h_p}{d} = 1.32 + 1.24\frac{x}{d}, \quad \frac{h_s}{d} = 2.12 + 1.36\frac{x}{d}
$$

- **Variables & Units:** G dimensionless NDRC factor; x penetration depth; hp perforation limit; hs back-face scabbing limit
- **Code Form:** `cu_09_ndrc_concrete_limits(mass_kg, diameter_m, velocity_mps, fc_mpa)`
- **Validity & Assumptions:** Kennedy (1976) / Li et al. (2005) hard-missile concrete wall failure limits
- **Monte Carlo / Solver Role:** Evaluates wall perforation and back-face spall hazards
- **Primary Sources:** `S11; S111; S119` | **Status:** `VERIFIED-SRC`

### `CU-10` — Tate-Alekseevskii eroding long-rod interface velocity

$$
\frac{1}{2}\rho_p (v - u)^2 + Y_p = \frac{1}{2}\rho_t u^2 + R_t
$$

- **Variables & Units:** v rod tail speed (m/s); u penetration interface speed (m/s); Y_p rod strength (Pa); R_t target resistance (Pa)
- **Code Form:** `cu_10_tate_alekseevskii_interface(v_mps, rho_p, rho_t, y_p_pa, r_t_pa)`
- **Validity & Assumptions:** 1D modified Bernoulli hydrodynamic rod erosion for v > sqrt(2(R_t - Y_p)/rho_p)
- **Monte Carlo / Solver Role:** APFSDS eroding-rod penetration & ceramic dwell onset benchmark
- **Primary Sources:** `S74; S120; S57` | **Status:** `VERIFIED-SRC`

### `CU-11` — Explosive Reactive Armor (ERA) Gurney flyer-plate velocity

$$
V_{\mathrm{flyer,tamped}} = \sqrt{2E}\left(\frac{M_{\mathrm{plate}}}{C_{\mathrm{exp}}} + \frac{1}{3}\right)^{-1/2}, \quad V_{\mathrm{flyer,sym}} = \sqrt{2E}\left(\frac{2 M_{\mathrm{plate}}}{C_{\mathrm{exp}}} + \frac{1}{3}\right)^{-1/2}
$$

- **Variables & Units:** C_exp explosive areal mass (kg/m2); M_plate flyer plate areal mass (kg/m2); sqrt(2E) Gurney velocity (m/s)
- **Code Form:** `cu_11_era_flyer_velocity(c_exp_kg_m2, m_plate_kg_m2, gurney_vel_mps, configuration)`
- **Validity & Assumptions:** Uniform rigid flyer sandwich acceleration post-detonation
- **Monte Carlo / Solver Role:** ERA plate shear velocity vs tandem shaped-charge jet
- **Primary Sources:** `S05; S58` | **Status:** `VERIFIED-SRC`

### `CU-15` — Multirotor momentum-theory hover power & acoustic SPL scaling

$$
v_i = \sqrt{\frac{T}{2\rho\,N_r\pi R_r^2}}, \quad P_h = \frac{T\,v_i}{\eta_{\mathrm{FM}}}, \quad L_p(R) = L_{p,1} - 20\log_{10}R - \alpha R
$$

- **Variables & Units:** T thrust (N); v_i induced velocity (m/s); P_h hover power (W); Lp(R) SPL (dB); detection range (m)
- **Code Form:** `cu_15_multirotor_power_and_acoustic_spl(mass_kg=2.1, n_rotors=4, rotor_radius_m=0.089, figure_of_merit=0.62, range_m=150.0, alpha_db_m=0.005, ambient_floor_db=45.0)`
- **Validity & Assumptions:** Actuator-disc momentum hover with empirical quadcopter SPL scaling anchored to Intaratep (2016)
- **Monte Carlo / Solver Role:** Computes live drone acoustic signature & passive detect range in build_drone_defense_mission_card
- **Primary Sources:** `S134; S112` | **Status:** `VERIFIED-SRC`

### `CU-16` — Hughes-Armstrong stochastic salvo-attrition & saturation model

$$
N_{\mathrm{sat}} = \lfloor S_d\,P_k \rfloor, \quad P(L=0) = P\!\left(\mathrm{Bin}(S_d, P_k) \ge N_a\right), \quad \mathrm{CER} = \frac{S_d\,C_{\mathrm{shot}}}{N_a\,C_{\mathrm{drone}}}
$$

- **Variables & Units:** N_a attackers; S_d defender shots; P_k single-shot kill prob; CER cost-exchange ratio
- **Code Form:** `cu_16_salvo_swarm_attrition(n_attackers=12, defender_shots=18, pk_per_shot=0.72, drone_cost_usd=650.0, shot_cost_usd=4.0)`
- **Validity & Assumptions:** Independent binomial intercept engagements against homogeneous swarm raid (Hughes 1995; Armstrong 2005)
- **Monte Carlo / Solver Role:** Quantifies swarm leakers, saturation point, and cost-exchange ratio in systems_engineering.py
- **Primary Sources:** `S135; S136` | **Status:** `VERIFIED-SRC`

---

## Sensors, radar, optics & EW

### `SE-01` — Monostatic radar range equation

$$
R_{\max} = \left[\frac{P_t G^2 \lambda^2 \sigma_{\mathrm{RCS}}}{(4\pi)^3 k_B T_0 B_n F_n \,\mathrm{SNR}_{\min} L_s}\right]^{1/4}
$$

- **Variables & Units:** Pt peak power (W); G antenna gain; lambda wavelength (m); sigma_RCS (m2); R_max detection range (m)
- **Code Form:** `se_01_radar_range_equation(pt_w, gain_dbi, freq_ghz, rcs_m2, snr_min_db=13.0)`
- **Validity & Assumptions:** Free-space monostatic matched-filter single-pulse SNR scaling
- **Monte Carlo / Solver Role:** C-UAS Ku-band radar & AN/TPQ counter-battery radar detection volume
- **Primary Sources:** `S51; S104` | **Status:** `STD-FORM`

### `SE-02` — Physical optics ogive-cylinder & UAV aspect RCS

$$
\sigma(\theta) = \sigma_{\mathrm{nose}}\cos_+^4\!\theta + k a L^2 \sin^8\!\theta + \frac{1}{4}\pi a^2 \cos_-^2\!\theta
$$

- **Variables & Units:** k = 2*pi/lambda wavenumber (1/m); a radius (m); L length (m); theta aspect angle (deg)
- **Code Form:** `se_02_projectile_rcs_po(calibre_m, length_m, aspect_angle_deg, frequency_ghz)`
- **Validity & Assumptions:** High-frequency physical optics scattering in optical/Mie transition
- **Monte Carlo / Solver Role:** Aspect-dependent shell and drone RCS lookup
- **Primary Sources:** `S51; S102` | **Status:** `VERIFIED-SRC`

### `SE-03` — Rotor blade-pass micro-Doppler bandwidth & coherent range gain

$$
v_{\mathrm{tip}} = \frac{2\pi R_{\mathrm{rot}}\,\mathrm{RPM}}{60}, \quad \Delta f_{\mathrm{mD}} = \frac{4 v_{\mathrm{tip}}}{\lambda}, \quad g_R = 10^{\Delta\mathrm{SNR}_{\mathrm{dB}}/40}
$$

- **Variables & Units:** v_tip blade tip speed (m/s); lambda radar wavelength (m); g_R R^1/4 detection range multiplier
- **Code Form:** `se_03_rotor_micro_doppler(n_rotors, n_blades_per_rotor, rotor_radius_m, rpm, radar_freq_ghz)`
- **Validity & Assumptions:** Coherent dwell time resolving blade-tip flash HERM lines above clutter
- **Monte Carlo / Solver Role:** Dynamic rotor micro-Doppler gain in C-UAS radar kill chain
- **Primary Sources:** `S46; S47; S108` | **Status:** `VERIFIED-SRC`

### `SE-04` — Friis free-space RF transmission & path loss

$$
P_r = P_t G_t G_r \left(\frac{\lambda}{4\pi R}\right)^2, \quad \mathrm{FSPL}_{\mathrm{dB}} = 20\log_{10}\!\left(\frac{4\pi R}{\lambda}\right)
$$

- **Variables & Units:** R range (m); f frequency (GHz); lambda = c/f wavelength (m); FSPL free-space path loss (dB)
- **Code Form:** `se_04_friis_path_loss_db(range_m, freq_ghz)`
- **Validity & Assumptions:** Far-field line-of-sight isotropic/directional link without multipath
- **Monte Carlo / Solver Role:** ESM RF link detection and EW propagation budget
- **Primary Sources:** `S56; S117` | **Status:** `STD-FORM`

### `SE-05` — Electronic warfare jamming-to-signal (J/S) burn-through ratio

$$
\frac{J}{S} = \frac{P_j G_j G_{\mathrm{rx}}(\theta_j)}{P_t G_t G_{\mathrm{rx}}(\theta_t)} \left(\frac{R_t}{R_j}\right)^2 \frac{B_s}{B_j}
$$

- **Variables & Units:** Pj/Ps powers (W); Gj/Gs gains (dBi); Rj/Rs ranges (m); J/S ratio (dB)
- **Code Form:** `se_05_ew_jamming_to_signal_db(pj_w, gj_dbi, r_jam_m, ps_w, gs_dbi, r_sig_m)`
- **Validity & Assumptions:** Standoff barrage/spot noise jamming under inverse-square Friis propagation
- **Monte Carlo / Solver Role:** GPS/C2 jamming denial & burn-through thresholds
- **Primary Sources:** `S56; S117` | **Status:** `STD-FORM`

### `SE-06` — Beer-Lambert atmospheric & smoke optical transmission

$$
\tau(R) = \exp(-\gamma_{\mathrm{ext}}\,R), \quad \tau_{\mathrm{2way}} = \exp\!\left[-\gamma_{\mathrm{ext}}(R_{\mathrm{des}} + R_{\mathrm{seeker}})\right]
$$

- **Variables & Units:** gamma_ext extinction coefficient (1/km); R path length (km); tau transmittance (0..1)
- **Code Form:** `se_06_beer_lambert_transmission(gamma_per_km, range_km)`
- **Validity & Assumptions:** Homogeneous aerosol / smoke extinction without multiple forward-scatter saturation
- **Monte Carlo / Solver Role:** SAL laser seeker & EO/IR weather degradation
- **Primary Sources:** `S56; S103` | **Status:** `STD-FORM`

### `SE-07` — Acoustic spherical spreading & ISO 9613 atmospheric absorption

$$
L_p(R) = L_W - 20\log_{10} R - 10\log_{10}(4\pi) - \alpha_{\mathrm{atm}}(f,T,\mathrm{RH})\,R
$$

- **Variables & Units:** Lw sound power level (dB re 1 pW); R distance (m); alpha_atm absorption (dB/m); Lp SPL (dB)
- **Code Form:** `se_07_acoustic_spl_db(lw_db, range_m, alpha_db_per_m=0.005)`
- **Validity & Assumptions:** Free-field point source with linear O2/N2 relaxation atmospheric absorption
- **Monte Carlo / Solver Role:** C-UAS acoustic array detection & turret muzzle-blast 140/165/175 dB safety contours
- **Primary Sources:** `S112; S01` | **Status:** `VERIFIED-SRC`

### `SE-08` — Urban canyon reverberant facade reflection SPL gain

$$
\Delta L_{\mathrm{canyon}} = 10\log_{10}\!\left(1 + \sum_{k=1}^{2} R_k\,\left(\frac{r}{r_k}\right)^2\right) \in [0, 6]\;\mathrm{dB}
$$

- **Variables & Units:** w street corridor width (m); R_k facade reflection coefficient; dL_canyon SPL gain (dB)
- **Code Form:** `se_08_urban_canyon_reflection(corridor_width_m, facade_reflectivity)`
- **Validity & Assumptions:** Image-source incoherent energy summation for parallel urban street facades
- **Monte Carlo / Solver Role:** Inflates acoustic 140/165 dB contours & accounts for pellet facade arrest
- **Primary Sources:** `S112; S99` | **Status:** `VERIFIED-SRC`

### `SE-09` — Atmospheric thermal & wind-gradient acoustic ray refraction

$$
c_{\mathrm{eff}}(z) = \sqrt{\gamma R T(z)} + u_{\parallel}(z), \quad R_{\mathrm{curv}} = \frac{c_0}{|dc_{\mathrm{eff}}/dz|}, \quad r_{\mathrm{shadow}} = \sqrt{2 h_s R_{\mathrm{curv}}}
$$

- **Variables & Units:** h_s source height (m); dT/dz lapse (C/100m); du/dz wind shear (m/s per 100m); dL_refr delta SPL (dB)
- **Code Form:** `se_09_acoustic_ray_refraction(range_m, source_height_m, temp_grad_c_per_100m, wind_grad_mps_per_100m, temp_c=15.0)`
- **Validity & Assumptions:** Linear effective sound-speed profile in lower atmospheric surface layer
- **Monte Carlo / Solver Role:** Models nocturnal downward ducting (+dB) vs daytime upward shadow zones (-dB)
- **Primary Sources:** `S112; S113` | **Status:** `VERIFIED-SRC`

### `SE-10` — High-energy laser (HEL) irradiance & melt-through dwell time

$$
I(R) = \frac{\eta P \, e^{-\alpha R}}{\pi w(R)^2}, \quad w(R) = \sqrt{w_{\mathrm{diff}}^2 + w_{\mathrm{jit}}^2 + w_{\mathrm{bloom}}^2}, \quad t_{\mathrm{dwell}} = \frac{F_{\mathrm{req}}}{I(R)}
$$

- **Variables & Units:** R range (m); P laser power (kW); alpha extinction (1/km); F_req burn-through fluence (J/cm^2); t_dwell dwell time (s)
- **Code Form:** `se_10_hel_dwell_time(slant_range_m, laser_power_kw, extinction_per_km, fluence_j_cm2, drone_speed_mps)`
- **Validity & Assumptions:** Steady Beer-Lambert extinction with diffraction-limited Gaussian beam, jitter, and first-order thermal blooming
- **Monte Carlo / Solver Role:** Physics-backed HEL outer-layer effector with realistic fog/rain degradation
- **Primary Sources:** `S112; S113` | **Status:** `VERIFIED-SRC`

### `SE-11` — RF / EW jammer-to-signal (J/S) Friis link budget

$$
\left(\frac{J}{S}\right)_{\mathrm{dB}} = 10\log_{10}\!\left(\frac{P_J}{P_C}\right) + 20\log_{10}\!\left(\frac{R_C}{R_J}\right) - G_p, \quad P_k = \begin{cases} 0 & \text{fiber-optic / AI} \\ \sigma\!\left(0.55\,(J/S - J/S_{\mathrm{req}})\right) & \text{RF} \end{cases}
$$

- **Variables & Units:** R_J jammer range (m); R_C controller range (m); P_J/P_C ERP (W); G_p FHSS processing gain (dB)
- **Code Form:** `se_11_ew_jammer_js_ratio(jammer_range_m, jammer_erp_w, controller_erp_w, controller_range_m, fhss_gain_db)`
- **Validity & Assumptions:** Free-space isotropic Friis ratio at equal carrier frequency; zero effect on non-RF guidance
- **Monte Carlo / Solver Role:** Physics-backed EW soft-kill effector distinguishing RF-piloted from fiber-optic/AI-optical UAS
- **Primary Sources:** `S113; S115` | **Status:** `VERIFIED-SRC`

### `SE-12` — Fried coherence diameter r0 & turbulent laser beam spread

$$
r_0 = \left(0.423\,k^2\,C_n^2\,R\right)^{-3/5}, \quad w_{\mathrm{eff}} = R\sqrt{\left(\frac{1.22\,M^2\lambda}{D}\right)^2 + \left(\frac{1.22\,\lambda}{r_0}\right)^2}
$$

- **Variables & Units:** r0 Fried parameter (m/cm); Cn2 refractive-index structure constant (m^-2/3); k=2*pi/lam; R slant range (m)
- **Code Form:** `se_12_fried_coherence_turbulent_spread(range_m=800.0, cn2_m23=5e-14, wavelength_um=1.064, aperture_m=0.15, beam_quality_m2=1.8)`
- **Validity & Assumptions:** Kolmogorov turbulence, uniform horizontal path Cn2, long-exposure beam envelope (Fried 1966)
- **Monte Carlo / Solver Role:** Replaces idealized spot radius in evaluate_hel_dwell_engagement
- **Primary Sources:** `S121; S122` | **Status:** `VERIFIED-SRC`

### `SE-13` — Rytov variance & Andrews-Phillips saturated scintillation index

$$
\sigma_R^2 = 1.23\,C_n^2\,k^{7/6}\,R^{11/6}, \quad \sigma_I^2 = \exp\!\left[\frac{0.49\,\sigma_R^2}{(1+1.11\,\sigma_R^{12/5})^{7/6}} + \frac{0.51\,\sigma_R^2}{(1+0.69\,\sigma_R^{12/5})^{5/6}}\right] - 1
$$

- **Variables & Units:** sigR2 Rytov variance (-); sigI2 saturated intensity scintillation index (-); fade_factor irradiance margin (-)
- **Code Form:** `se_13_rytov_scintillation_variance(range_m=800.0, cn2_m23=5e-14, wavelength_um=1.064)`
- **Validity & Assumptions:** Spherical/plane wave Kolmogorov turbulence spanning weak-to-strong fluctuation regimes
- **Monte Carlo / Solver Role:** Applies atmospheric irradiance fade penalty in evaluate_hel_dwell_engagement
- **Primary Sources:** `S122` | **Status:** `VERIFIED-SRC`

### `SE-14` — Smith (1977) HEL thermal blooming distortion number & Strehl ratio

$$
N_D = \frac{4\sqrt{2}\,k\,|\mathrm{d}n/\mathrm{d}T|\,\alpha_a\,P\,R}{\rho\,c_p\,v_w\,D^3}, \quad S_{\mathrm{bloom}} = \frac{1}{1 + 0.0625\,N_D^2}
$$

- **Variables & Units:** P laser power (kW); alpha_a absorption (km^-1); v_w crosswind (m/s); D aperture (m); S_bloom Strehl ratio
- **Code Form:** `se_14_thermal_blooming_strehl(power_kw=15.0, range_m=800.0, alpha_abs_per_km=0.04, crosswind_mps=3.0, aperture_m=0.15, wavelength_um=1.064)`
- **Validity & Assumptions:** Steady-state collimated CW beam with uniform transverse wind clearing (Smith 1977)
- **Monte Carlo / Solver Role:** Computes physical thermal-blooming Strehl loss in evaluate_hel_dwell_engagement
- **Primary Sources:** `S123` | **Status:** `VERIFIED-SRC`

### `SE-15` — High-Power Microwave (HPM) far-field power density & RMS E-field

$$
S(R) = \frac{P_{\mathrm{ERP}}\,L_{\mathrm{atm}}}{4\pi R^2}, \quad E_{\mathrm{rms}}(R) = \sqrt{Z_0\,S(R)}
$$

- **Variables & Units:** ERP effective radiated power (GW); R range (m); Z0=376.7303 Ohm; E_rms field strength (V/m, kV/m)
- **Code Form:** `se_15_hpm_far_field_strength(erp_gw=2.0, range_m=250.0, atm_loss_db_km=0.05)`
- **Validity & Assumptions:** Fraunhofer far-field radiation (R >= 2D^2/lambda) over clear or fog/rain path
- **Monte Carlo / Solver Role:** Drives 7th physics-backed effector (HPM) in compare_cuas_effector_suite and TOPSIS
- **Primary Sources:** `S124; S125` | **Status:** `VERIFIED-SRC`

### `SE-16` — HPM multi-pulse Weibull avionics upset probability

$$
P_{\mathrm{upset}} = 1 - \exp\!\left[-N_p^\gamma \left(\frac{E}{E_{50}}\right)^\beta \ln 2\right]
$$

- **Variables & Units:** E incident RMS E-field (kV/m); E50 median upset threshold (kV/m); N_p pulses; beta Weibull slope; gamma accumulation exponent
- **Code Form:** `se_16_hpm_multipulse_upset_pk(e_field_kv_m=4.0, e50_kv_m=3.5, n_pulses=20, weibull_beta=2.6, pulse_accum_gamma=0.35)`
- **Validity & Assumptions:** Non-hardened or hardened flight-controller susceptibility under repetitive pulsed HPM
- **Monte Carlo / Solver Role:** Computes HPM Pk against RF-silent fiber-optic & autonomous AI drones
- **Primary Sources:** `S125; S126` | **Status:** `VERIFIED-SRC`

### `SE-17` — Johnson / NVTherm TTP EO-IR target acquisition probability

$$
P_{\mathrm{task}}(R) = \frac{(V / V_{50})^E}{1 + (V / V_{50})^E}, \quad E = 2.7 + 0.7\,\frac{V}{V_{50}}, \quad V = \frac{\sqrt{A_t}}{R\,\mathrm{IFOV}}\,\sqrt{\frac{\Delta T_{\mathrm{eff}}}{\mathrm{NETD}}}\,e^{-\beta R}
$$

- **Variables & Units:** A_t target area [m^2]; R range [m]; IFOV [mrad]; delta_T [K]; NETD [mK]; beta [km^-1]; V50 task criterion [cycles]
- **Code Form:** `se_17_johnson_ttp_acquisition(target_area_m2=0.16, range_m=280.0, ifov_mrad=0.28, delta_t_k=6.0, netd_mk=50.0, extinction_km_inv=0.25)`
- **Validity & Assumptions:** Targeting Task Performance (TTP) logistic acquisition curve (Vollmerhausen, Jacobs & Driggers 2004; Holst 2017)
- **Monte Carlo / Solver Role:** Physics-backed EO/IR P_det, P_rec, P_id and R_50 range in cuas_mission.py & mission_card.py
- **Primary Sources:** `S139; S140` | **Status:** `VERIFIED-SRC`

### `SE-18` — EO/IR apparent thermal contrast, fill factor & NETD SNR

$$
\Delta T_{\mathrm{app}} = \Delta T_0 e^{-\beta R}, \quad f_{\mathrm{fill}} = \min\!\left(1, \frac{A_t}{(R\,\mathrm{IFOV})^2}\right), \quad \mathrm{SNR} = \frac{\Delta T_{\mathrm{app}}\,f_{\mathrm{fill}}}{\mathrm{NETD}}\,\sqrt{N_{\mathrm{int}}}
$$

- **Variables & Units:** dT_0 target-background contrast [K]; beta extinction [km^-1]; IFOV [mrad]; NETD [mK]; N_int integrated frames
- **Code Form:** `se_18_eoir_thermal_snr_range(delta_t_k=6.0, target_area_m2=0.16, range_m=280.0, ifov_mrad=0.28, netd_mk=50.0, extinction_km_inv=0.25, n_frames_integrated=4)`
- **Validity & Assumptions:** Beer-Lambert atmospheric transmission with sub-pixel area dilution and stationary white sensor noise (Holst 2017)
- **Monte Carlo / Solver Role:** Thermal contrast & point-target SNR check for micro-drone detection ranges
- **Primary Sources:** `S140; S139` | **Status:** `VERIFIED-SRC`

### `SE-19` — Marcum (1960) non-fluctuating (Swerling 0) pulsed radar Pd

$$
P_d = Q_{N_p}\!\left(\sqrt{2 N_p\,\mathrm{SNR}},\; \sqrt{2\gamma_{\mathrm{th}}}\right), \quad P_{fa} = 1 - \frac{\gamma(N_p, \gamma_{\mathrm{th}})}{\Gamma(N_p)}
$$

- **Variables & Units:** SNR [dB]; P_fa false-alarm probability; N_p non-coherently integrated pulses; gamma_th detection threshold
- **Code Form:** `se_19_marcum_nonfluctuating_pd(snr_db=15.0, p_fa=1e-6, n_pulses=1)`
- **Validity & Assumptions:** Constant-amplitude target in zero-mean complex Gaussian thermal noise with square-law detector (Marcum 1960)
- **Monte Carlo / Solver Role:** Exact non-fluctuating radar detection baseline & Swerling fluctuation-loss reference
- **Primary Sources:** `S141` | **Status:** `VERIFIED-SRC`

### `SE-20` — Swerling (1960) Case 1 & Case 3 fluctuating-RCS radar Pd

$$
P_{d,\mathrm{Sw1}}(N_p=1) = P_{fa}^{\frac{1}{1+\mathrm{SNR}}}, \quad P_{d,\mathrm{Sw3}}(N_p=1) = \left(1 + \frac{2\gamma\,\mathrm{SNR}}{(2+\mathrm{SNR})^2}\right)e^{-\frac{2\gamma}{2+\mathrm{SNR}}}
$$

- **Variables & Units:** SNR [dB]; P_fa false-alarm probability; swerling_case in {1, 3}; N_p pulses; gamma = -ln(P_fa)
- **Code Form:** `se_20_swerling_fluctuating_pd(snr_db=15.0, p_fa=1e-6, swerling_case=1, n_pulses=1)`
- **Validity & Assumptions:** Scan-to-scan correlated Rayleigh (Case 1) or chi-squared 4-DoF (Case 3) RCS fluctuation (Swerling 1960)
- **Monte Carlo / Solver Role:** Upgrades micro-Doppler radar detection probability in cuas_mission.py & mission_card.py
- **Primary Sources:** `S142; S141` | **Status:** `VERIFIED-SRC`

### `SE-21` — Two-ray ground/sea multipath propagation factor F^4

$$
F^4 = \left|1 + \Gamma e^{-j\,\frac{4\pi h_r h_t}{\lambda R}}\right|^4, \quad \mathrm{Gain}_{2\text{-way}} = 40\log_{10}(F)
$$

- **Variables & Units:** h_r radar height [m]; h_t target height [m]; R range [m]; freq [GHz]; Gamma surface reflection coeff
- **Code Form:** `se_21_two_ray_multipath_factor(radar_height_m=4.0, target_height_m=8.0, range_m=250.0, freq_ghz=15.0, reflection_coeff=-0.92)`
- **Validity & Assumptions:** Flat-earth specular reflection geometry with R >> h_r, h_t (Kerr 1951/1987)
- **Monte Carlo / Solver Role:** Models NOE low-pop and maritime sea-skimming radar multipath lobing & nulls
- **Primary Sources:** `S143` | **Status:** `VERIFIED-SRC`

---

## Fire control, doctrine & surveillance

### `FC-01` — True & augmented proportional navigation (TPN / APN)

$$
\mathbf{a}_{\mathrm{cmd}} = N^\prime V_c (\boldsymbol{\Omega}_{\mathrm{LOS}} \times \hat{\mathbf{u}}) + \frac{1}{2} N^\prime \mathbf{a}_{t,\perp}
$$

- **Variables & Units:** N_prime navigation ratio (3..5); V_c closing speed (m/s); Omega_LOS line-of-sight rate (rad/s)
- **Code Form:** `fc_01_proportional_navigation(r_target, v_target, r_missile, v_missile, N_prime)`
- **Validity & Assumptions:** Point-mass interceptor steering orthogonal to LOS or velocity vector
- **Monte Carlo / Solver Role:** Guided outer-layer C-UAS interceptor & PGM terminal homing
- **Primary Sources:** `S54` | **Status:** `STD-FORM`

### `FC-02` — Singer (1970) correlated target maneuver Markov model

$$
R_a(\tau) = \sigma_m^2 e^{-|\tau|/\tau_m}, \quad \phi_k = e^{-\Delta t/\tau_m}, \quad Q_{\mathrm{disc}} = \sigma_m^2(1 - \phi_k^2)
$$

- **Variables & Units:** tau_m maneuver correlation time (s); sigma_m RMS accel (m/s2); phi_k discrete transition factor
- **Code Form:** `fc_02_singer_maneuver_correlation(dt_s, tau_maneuver_s, sigma_accel_mps2)`
- **Validity & Assumptions:** Stationary exponentially correlated zero-mean target acceleration
- **Monte Carlo / Solver Role:** Drives 3-state Kalman tracker process noise & evasive drone trajectory generation
- **Primary Sources:** `S44; S45` | **Status:** `VERIFIED-SRC`

### `FC-03` — Wilkening (2000) shoot-look-shoot (SLS) salvo model

$$
N_s = \left\lfloor \frac{T_{\mathrm{window}}}{t_{\mathrm{cycle}}} \right\rfloor, \quad P_{\mathrm{SLS}} = 1 - (1 - p_1)^{n_1}(1 - p_2)^{n_2}
$$

- **Variables & Units:** n_1, n_2 shoot-look-shoot wave shots; p_1, p_2 per-shot kill probabilities
- **Code Form:** `fc_03_wilkening_sls_salvo(p1, n1_shots, p2=None, n2_shots=0)`
- **Validity & Assumptions:** Discrete shoot-assess-shoot timeline with non-zero battle damage assessment latency
- **Monte Carlo / Solver Role:** Interactive Engagement Doctrine Lab (Track 3)
- **Primary Sources:** `S96; S94` | **Status:** `VERIFIED-SRC`

### `FC-04` — Washburn (2002) upper & lower salvo kill bounds

$$
1 - (1 - p_1)^n \quad (\text{upper indep.}), \quad P_{\mathrm{corr,lower}} \le P_{\mathrm{actual}} \le P_{\mathrm{indep,upper}}
$$

- **Variables & Units:** p_single single-shot Pk; n_shots salvo size; SULR/SOLR stochastic dependence bounds
- **Code Form:** `fc_04_washburn_salvo_bounds(p_single, n_shots)`
- **Validity & Assumptions:** Bounds positively correlated occasion errors vs independent round dispersion
- **Monte Carlo / Solver Role:** Guarantees conservative vs optimistic salvo sizing brackets
- **Primary Sources:** `S94; S95` | **Status:** `VERIFIED-SRC`

### `FC-05` — Glazebrook-Washburn Gittins SLS priority index

$$
\nu_i = \frac{V_i\,p_i}{1 - \beta_i\,(1 - p_i)}
$$

- **Variables & Units:** V_i threat value; p_i shot kill probability; beta_i time/survivability discount; nu_i index
- **Code Form:** `fc_05_gittins_priority_index(target_value, p_kill_shot, discount_factor=0.95)`
- **Validity & Assumptions:** Dynamic Bayesian/Markov multi-armed bandit shoot-look-shoot allocation
- **Monte Carlo / Solver Role:** Optimal target scheduling across heterogeneous drone waves
- **Primary Sources:** `S94; S110` | **Status:** `VERIFIED-SRC`

### `FC-06` — Closing-target usable engagement window & wreck carry-on

$$
R_{\min,\mathrm{safe}} = v_{\mathrm{uas}}\sqrt{\frac{2 h_{\mathrm{intercept}}}{g}}\,\eta_{\mathrm{drag}} + R_{\mathrm{blast/frag}}, \quad \Delta R_{\mathrm{usable}} = \max(0,\; R_{\max} - R_{\min,\mathrm{safe}})
$$

- **Variables & Units:** v_uas closing speed (m/s); h_intercept burst height (m); R_max P80/P50 limit (m)
- **Code Form:** `fc_06_usable_engagement_window(v_uas_mps, h_intercept_m, r_max_m)`
- **Validity & Assumptions:** Ballistic debris carry-on of neutralized drone mass toward defended asset
- **Monte Carlo / Solver Role:** Computes hard usable window [R_min_safe, R_max] before leaker breach
- **Primary Sources:** `S99; S101` | **Status:** `VERIFIED-SRC`

### `FC-07` — Arrhenius propellant stabilizer consumption rate

$$
k(T) = A \exp\!\left(-\frac{E_a}{R T}\right) f_{\mathrm{RH}}, \quad C_{\mathrm{stab}}(t) = \max\!\left(0,\; C_0 - k(T_{\mathrm{eq}})\,t\right)
$$

- **Variables & Units:** Ea activation energy (J/mol); A pre-exponential (1/yr); R = 8.31446 J/(mol K); T (C)
- **Code Form:** `fc_07_arrhenius_stabilizer_rate(temp_c, ea_j_mol=95000.0, a_per_year=1.8e15, humidity_factor=1.0)`
- **Validity & Assumptions:** NATO AOP-48 / STANAG 4527 pseudo-zero-order stabilizer depletion in NC propellants
- **Monte Carlo / Solver Role:** Long-term depot surveillance & auto-ignition shelf-life warnings
- **Primary Sources:** `S61` | **Status:** `STD-FORM`

### `FC-08` — Frank-Kamenetskii thermal runaway criticality parameter

$$
\delta = \frac{Q\,\rho\,A\,r_0^2\,E_a}{\lambda_{\mathrm{th}} R T_{\mathrm{amb}}^2}\,\exp\!\left(-\frac{E_a}{R T_{\mathrm{amb}}}\right) > \delta_{\mathrm{crit}}
$$

- **Variables & Units:** Q heat of reaction (J/kg); r_0 characteristic half-thickness (m); lambda_th conductivity (W/m K); delta_crit ~ 2.0..3.32
- **Code Form:** `fc_08_frank_kamenetskii_delta(q_j_kg, rho_kg_m3, a_pre_s, radius_m, ea_j_mol, lambda_w_mk, t_amb_k)`
- **Validity & Assumptions:** Conduction-controlled self-heating geometry criterion (delta_crit = 0.88 slab, 2.00 cyl, 3.32 sphere)
- **Monte Carlo / Solver Role:** Cook-off and bulk propellant self-heating criticality margin
- **Primary Sources:** `S61; S79` | **Status:** `STD-FORM`

---

## Statistical V&V, sensitivity & surrogates

### `VV-01` — ASME V&V 20 comparison error & validation uncertainty

$$
E = S - D, \quad u_{\mathrm{val}} = \sqrt{u_{\mathrm{num}}^2 + u_{\mathrm{input}}^2 + u_D^2}, \quad \mathrm{ratio} = \frac{|E|}{u_{\mathrm{val}}}
$$

- **Variables & Units:** S simulation prediction; D experimental mean; u_num/u_input/u_D quadrature uncertainties
- **Code Form:** `vv_01_asme_vv20_validation(sim_val, exp_val, u_num, u_input, u_data)`
- **Validity & Assumptions:** ASME V&V 20-2009 independent numerical, input, and experimental uncertainties
- **Monte Carlo / Solver Role:** Blind holdout model validation gate in cuas_scientific_vv.py
- **Primary Sources:** `S84; S85` | **Status:** `VERIFIED-SRC`

### `VV-02` — Ferson-Oberkampf area validation metric (AVM)

$$
d(F_{\mathrm{sim}}, S_{\mathrm{exp}}) = \int_{-\infty}^{+\infty} \left|F_{\mathrm{sim}}(x) - S_{\mathrm{exp}}(x)\right| dx
$$

- **Variables & Units:** F_sim simulated CDF; S_exp empirical EDF; d integral area discrepancy in units of X
- **Code Form:** `vv_02_ferson_oberkampf_avm(sim_samples, exp_samples)`
- **Validity & Assumptions:** Captures both mean bias and dispersion/shape mismatch in stochastic outputs
- **Monte Carlo / Solver Role:** Distributional validation score & epistemic interval width
- **Primary Sources:** `S85; S114` | **Status:** `VERIFIED-SRC`

### `VV-03` — Wald (1945) sequential probability ratio test (SPRT)

$$
\Lambda_n = d \ln\!\frac{p_1}{p_0} + (n-d)\ln\!\frac{1-p_1}{1-p_0}, \quad \ln\!\left(\frac{\beta}{1-\alpha}\right) < \Lambda_n < \ln\!\left(\frac{1-\beta}{\alpha}\right)
$$

- **Variables & Units:** p0 null hypothesis rate; p1 alternative rate; alpha Type-I, beta Type-II error
- **Code Form:** `vv_03_wald_sprt(passes, total, p0, p1, alpha=0.05, beta=0.10)`
- **Validity & Assumptions:** Bernoulli trial sequence with stationary trial outcome probability
- **Monte Carlo / Solver Role:** Live range-day accept/reject tap tracker cutting required test rounds
- **Primary Sources:** `S86` | **Status:** `VERIFIED-SRC`

### `VV-04` — Clopper-Pearson exact binomial confidence interval

$$
p_L = B^{-1}\!\left(\frac{\alpha}{2};\, k,\, n - k + 1\right), \quad p_U = B^{-1}\!\left(1 - \frac{\alpha}{2};\, k + 1,\, n - k\right)
$$

- **Variables & Units:** k successes; n Bernoulli trials; B^-1 inverse incomplete beta quantile
- **Code Form:** `vv_04_clopper_pearson_ci(successes, trials, confidence=0.95)`
- **Validity & Assumptions:** Exact conservative coverage >= 1 - alpha even at k=0 or k=n
- **Monte Carlo / Solver Role:** Small-N live-fire kill-probability confidence bounds
- **Primary Sources:** `S87; S100` | **Status:** `VERIFIED-SRC`

### `VV-05` — Agresti-Coull adjusted binomial confidence interval

$$
\tilde{n} = n + z^2, \quad \tilde{p} = \frac{k + \frac{1}{2}z^2}{\tilde{n}}, \quad \mathrm{CI} = \tilde{p} \pm z\sqrt{\frac{\tilde{p}(1-\tilde{p})}{\tilde{n}}}
$$

- **Variables & Units:** k successes; n trials; z standard normal quantile
- **Code Form:** `vv_05_agresti_coull_ci(successes, trials, confidence=0.95)`
- **Validity & Assumptions:** Add-two-successes/two-failures interval at 95% avoiding Clopper-Pearson over-conservatism
- **Monte Carlo / Solver Role:** Salvo/doctrine CI comparison
- **Primary Sources:** `S100` | **Status:** `VERIFIED-SRC`

### `VV-06` — Morris (1991) elementary effects global screening

$$
\mathrm{EE}_i^{(r)} = \frac{Y(\mathbf{x}^{(r)} + \Delta \mathbf{e}_i) - Y(\mathbf{x}^{(r)})}{\Delta}, \quad \mu_i^* = \frac{1}{R}\sum_{r=1}^R |\mathrm{EE}_i^{(r)}|
$$

- **Variables & Units:** Delta OAT grid step; R trajectories; mu* overall influence; sigma non-linearity/interaction
- **Code Form:** `vv_06_morris_elementary_effects(ee_values)`
- **Validity & Assumptions:** Normalized parameter hypercube trajectories over p levels
- **Monte Carlo / Solver Role:** Fast parameter screening in cuas_v21_science.py
- **Primary Sources:** `S109; S64` | **Status:** `VERIFIED-SRC`

### `VV-07` — Saltelli / Jansen (2010) Sobol total-effect estimator

$$
S_{T,i} = \frac{\frac{1}{2N}\sum_{k=1}^N \left[f(\mathbf{A}_k) - f(\mathbf{A}_{\mathbf{B},k}^{(i)})\right]^2}{\mathrm{Var}(Y)}
$$

- **Variables & Units:** A, B independent QMC matrices; A_B^(i) column-swapped sample; S_Ti total variance share
- **Code Form:** `vv_07_jansen_sobol_total_index(y_a, y_ab_i)`
- **Validity & Assumptions:** Jansen non-negative estimator for nonlinear / high-interaction models
- **Monte Carlo / Solver Role:** Exact variance-based sensitivity attribution
- **Primary Sources:** `S77; S64` | **Status:** `VERIFIED-SRC`

### `VV-08` — Matern-5/2 Gaussian Process covariance kernel

$$
k_{5/2}(r) = \sigma_f^2 \left(1 + \frac{\sqrt{5}\,r}{\ell} + \frac{5\,r^2}{3\,\ell^2}\right)\exp\!\left(-\frac{\sqrt{5}\,r}{\ell}\right)
$$

- **Variables & Units:** r Euclidean/ARD scaled distance; ell correlation length scale; sigma_f signal std
- **Code Form:** `vv_08_matern52_kernel(r_dist, length_scale=1.0, sigma_f=1.0)`
- **Validity & Assumptions:** Twice mean-square differentiable stationary Gaussian random field
- **Monte Carlo / Solver Role:** GP surrogate emulator & multi-objective Pareto optimizer in cuas_v21_science.py
- **Primary Sources:** `S115` | **Status:** `VERIFIED-SRC`

### `VV-09` — JCGM 100 (GUM) combined & expanded uncertainty with Welch-Satterthwaite DoF

$$
u_c = \sqrt{\sum_i (c_i u_i)^2}, \quad U_{95} = k\,u_c, \quad \nu_{\mathrm{eff}} = \frac{u_c^4}{\sum_i \frac{(c_i u_i)^4}{\nu_i}}
$$

- **Variables & Units:** u_A Type A aleatory std uncertainty; u_B Type B epistemic std uncertainty; k coverage factor; nu_eff effective degrees of freedom
- **Code Form:** `vv_09_gum_expanded_uncertainty(u_type_a, u_type_b, coverage_k=1.96, dof_a=30, dof_b=20)`
- **Validity & Assumptions:** Uncorrelated Type A/B input components; linearized first-order sensitivity propagation (JCGM 100)
- **Monte Carlo / Solver Role:** Governs GUM error-budget roll-up in scientific PDF, Excel, and LaTeX engineering dossiers
- **Primary Sources:** `S138; S85; S114` | **Status:** `VERIFIED-SRC`

### `VV-10` — Monte Carlo required sample size & relative CI half-width

$$
h_{\mathrm{rel}} = 100\,\frac{z_{\alpha/2}\,s}{\sqrt{N}\,|\mu|}, \quad N_{\mathrm{req}} = \left\lceil \left(\frac{z_{\alpha/2}\,s}{\varepsilon_{\mathrm{rel}}\,|\mu|}\right)^2 \right\rceil
$$

- **Variables & Units:** mu sample mean; s sample std dev; N sample count; z_crit normal quantile; N_req required trials
- **Code Form:** `vv_10_mc_sample_size_convergence(mean, std, n_samples, target_rel_ci_pct=5.0, z_crit=1.96)`
- **Validity & Assumptions:** Asymptotic CLT confidence interval for independent identically distributed MC trials
- **Monte Carlo / Solver Role:** Certifies MC sampling convergence & under-sampling alerts in scientific reporting dossiers
- **Primary Sources:** `S64; S85` | **Status:** `VERIFIED-SRC`

### `VV-11` — TOPSIS multi-criteria relative closeness coefficient

$$
C_i^* = \frac{D_i^-}{D_i^+ + D_i^-}, \quad D_i^{\pm} = \sqrt{\sum_j (v_{ij} - A_j^{\pm})^2}
$$

- **Variables & Units:** D^+ Euclidean distance to positive ideal; D^- Euclidean distance to negative ideal; C* relative closeness in [0,1]
- **Code Form:** `vv_11_topsis_closeness(d_pos, d_neg)`
- **Validity & Assumptions:** Vector-normalized weighted criteria with monotonic benefit/cost preferences (Hwang & Yoon)
- **Monte Carlo / Solver Role:** Ranks candidate C-UAS and ballistics system architectures in multi-criteria trade-off dossiers
- **Primary Sources:** `S137; S64; S85` | **Status:** `VERIFIED-SRC`

### `VV-12` — Central finite-difference JCGM 100 (GUM) sensitivity coefficient

$$
c_i = \frac{Y(x_i + \Delta x_i) - Y(x_i - \Delta x_i)}{2\,\Delta x_i}, \quad u_i(Y) = |c_i\,u(x_i)|
$$

- **Variables & Units:** Y(x+-dx) perturbed solver outputs; dx finite step; u(x_i) input std uncertainty; c_i partial derivative
- **Code Form:** `vv_12_gum_finite_diff_sensitivity(y_plus, y_minus, delta_x, u_input)`
- **Validity & Assumptions:** Locally smooth solver response around nominal operating point; symmetric central difference O(dx^2)
- **Monte Carlo / Solver Role:** Drives live solver-backed GUM error budgets across C-UAS ODEs and vectorized RK4 ballistics
- **Primary Sources:** `S138; S84; S85` | **Status:** `VERIFIED-SRC`

### `VV-13` — JCGM 100 Annex G Welch-Satterthwaite Student-t coverage factor

$$
k_p(\nu_{\mathrm{eff}}) = t_{(1+p)/2,\;\nu_{\mathrm{eff}}}, \quad U_p = k_p(\nu_{\mathrm{eff}})\,u_c
$$

- **Variables & Units:** u_c combined std uncertainty; nu_eff Welch-Satterthwaite effective DoF; k_p Student-t factor; U_p expanded uncertainty
- **Code Form:** `vv_13_gum_student_t_coverage(u_combined=2.5, nu_eff=14.0, confidence=0.95)`
- **Validity & Assumptions:** Effective degrees of freedom nu_eff >= 1 from Welch-Satterthwaite formula (JCGM 100:2008 Annex G)
- **Monte Carlo / Solver Role:** Reports exact Student-t U_95,t alongside normal-approx U_95 in GUM error budgets & dossiers
- **Primary Sources:** `S138; S85` | **Status:** `VERIFIED-SRC`

---

## C-UAS & advanced terminal mechanics

### `CU-12` — Dead-drone ballistic carry & minimum safe intercept range

$$
m\frac{d\mathbf{v}}{dt} = -\frac{1}{2}\rho (1.35 C_D A)|\mathbf{v}|\mathbf{v} - m g \hat{\mathbf{k}}, \quad R_{\min,\mathrm{safe}} = d_{\mathrm{carry}} + R_{\mathrm{asset}} + R_{\mathrm{blast}}(W_{\mathrm{TNT}})
$$

- **Variables & Units:** h_int intercept altitude (m); v0 closing speed (m/s); theta dive angle (deg); m mass (kg); CdA drag area (m^2); W_TNT warhead mass (kg)
- **Code Form:** `cu_12_dead_drone_carry_range(intercept_alt_m, approach_speed_mps, dive_angle_deg, mass_kg, drag_area_m2, warhead_tnt_kg)`
- **Validity & Assumptions:** 2D tumbling post-kill ballistic coasting with 1.35x nominal CdA and Kingery-Bulmash 14 kPa blast/frag stand-off
- **Monte Carlo / Solver Role:** Establishes dead-drone cutoff R_min,safe inside Mission Card, track replay, and 6-effector corridor comparisons
- **Primary Sources:** `S10; S15` | **Status:** `STD-FORM`

### `CU-13` — Multirotor thrust-coupled attitude tilt

$$
\mathbf{t} = \mathbf{a} + g\hat{\mathbf{k}} + \frac{\rho C_D A}{2m}|\mathbf{v}|\mathbf{v}, \quad \theta = -\arctan\!\left(\frac{t_{\mathrm{fwd}}}{t_z}\right), \quad \phi = \arctan\!\left(\frac{t_{\mathrm{lat}}}{t_z}\right)
$$

- **Variables & Units:** v airspeed (m/s); a_fwd, a_lat accelerations (m/s^2); m mass (kg); CdA drag area (m^2); pitch/roll (deg)
- **Code Form:** `cu_13_multirotor_attitude_tilt(speed_mps, accel_fwd_mps2, accel_lat_mps2, mass_kg, drag_area_m2)`
- **Validity & Assumptions:** Quasi-steady rigid multirotor thrust vectoring aligned with body -z rotor axis
- **Monte Carlo / Solver Role:** Couples drone silhouette aspect dynamically to flight speed and evasive G-load
- **Primary Sources:** `S66` | **Status:** `STD-FORM`

### `CU-14` — Programmable airburst sub-projectile cone & fuze-jitter Pk

$$
r_{\mathrm{cone}}(s) = s \tan\theta_{1/2}, \quad \sigma_x = v_b \sigma_t, \quad P_{k,1} = \mathbb{E}_{\delta s}\!\left[1 - \exp\!\left(-\frac{N_{\mathrm{sub}} A_{\mathrm{tgt}}}{\pi (s+\delta s)^2 \tan^2\theta_{1/2}} P_{\mathrm{leth}}\right)\right]
$$

- **Variables & Units:** R slant range (m); s standoff (m); sigma_t fuze jitter (ms); N_sub subprojectiles; theta_half cone half-angle (deg); A_tgt area (m^2)
- **Code Form:** `cu_14_airburst_cone_pk(slant_range_m, standoff_m, fuze_jitter_ms, n_sub, cone_half_deg, target_area_m2)`
- **Validity & Assumptions:** Uniform circular tungsten sub-projectile cone with Gaussian axial detonation-time jitter
- **Monte Carlo / Solver Role:** Physics-backed 30 mm AHEAD / 40 mm ABM outer-layer C-UAS effector model
- **Primary Sources:** `S102; S119` | **Status:** `VERIFIED-SRC`

---

## Bibliography & Primary Sources Appendix (`S01`–`S150`)

| ID | Year | Authors / Authority | Title | DOI / Reference |
| :--- | :---: | :--- | :--- | :--- |
| **S01** | 2021 | United Nations Office for Disarmament Affairs (UNODA) | IATG 01.80:2021 Formulae for ammunition management (3rd ed., UNODA) | [Link](https://data.unsaferguard.org/iatg/en/V3_IATG-01.80_en.pdf) |
| **S02** | 2021 | UNODA / NATO AASTP-1 Working Group | UN SaferGuard Kingery-Bulmash Blast Parameter Calculator (page source, NATO AASTP coefficients) | [Link](https://unsaferguard.org/un-saferguard/kingery-bulmash) |
| **S03** | 1984 | Charles N. Kingery, Gerald Bulmash | Kingery & Bulmash, ARBRL-TR-02555 (1984) as implemented in CONWEP (ARL report) | [Link](https://apps.dtic.mil/sti/pdfs/ADA322344.pdf) |
| **S04** | 1994 | Michael M. Swisdak Jr. | Swisdak, Simplified Kingery Airblast Calculations (NSWC IHD, 1994, ADA526744) | [Link](https://ntrl.ntis.gov/NTRL/dashboard/searchResults/titleDetail/ADA526744.xhtml) |
| **S05** | 1943 | Ronald W. Gurney (1943 BRL-405 compendium) | Gurney equations (geometry set and Gurney constant table) | [Link](https://en.wikipedia.org/wiki/Gurney_equations) |
| **S06** | 2021 | UNODA SaferGuard | UN SaferGuard Gurney Equations calculator | [Link](https://unsaferguard.org/un-saferguard/gurney) |
| **S07** | 1996 | Andrew C. Victor | Warhead Performance Calculations for Threat Hazard Assessment (DDESB / DTIC ADA509688) | [Link](https://archive.org/stream/DTIC_ADA509688/DTIC_ADA509688_djvu.txt) |
| **S08** | 2014 | Jie Wang, Y. Wang, Sheng Qing Zhu, Wei-Hua Ren, Tian-Lin Niu | Improvement and Simulation of THOR Formula with Yaw Angle (JESTR 7(2)) - THOR coefficient table | [`10.25103/jestr.072.16`](https://doi.org/10.25103/jestr.072.16) |
| **S09** | 2018 | Susan M. Hamilton (U.S. Department of Defense Explosives Safety Board) | DDESB Technical Paper 16 - Primary Fragment Characterization Tools (NDIA) | [Link](https://ndia.dtic.mil/wp-content/uploads/2018/intexpsafety/HamiltonSPaper.pdf) |
| **S10** | 2019 | U.S. Department of Defense | DoD DESR 6055.09 Defense Explosives Safety Regulation | [Link](https://www.wbdg.org/api/documents/media/499f8767-20ed-43e0-a075-21d939365987/file) |
| **S11** | 2008 | U.S. Department of Defense (Unified Facilities Criteria) | UFC 3-340-02 Structures to Resist the Effects of Accidental Explosions | [Link](https://www.wbdg.org/ffc/dod/unified-facilities-criteria-ufc/ufc-3-340-02) |
| **S12** | 1985 | Gilbert F. Kinney, Kenneth J. Graham | Kinney & Graham overpressure formula (Dlubal technical formula page) | [Link](https://www.dlubal.com/en/support-and-learning/support/formulas/000875) |
| **S13** | 2009 | NATO Standardization Office | STANAG 4355 / AOP-4355 Modified Point Mass and 5-DOF Trajectory Models | [Link](https://quicksearch.dla.mil/qsDocDetails.aspx?ident_number=107513) |
| **S14** | 2009 | U.S. Army Research Laboratory (Exterior Ballistics MPM Report) | DTIC ADA499519 - Modified point-mass state model (drag, lift, Coriolis, NUE frame) | [Link](https://apps.dtic.mil/sti/tr/pdf/ADA499519.pdf) |
| **S15** | 1981 | Robert L. McCoy (1981 ARBRL-TR-02293 / ADA098110); JBM Ballistics | McDrag - A Computer Program for Estimating the Zero-Yaw Drag of Projectiles (ARBRL-TR-02293 / ADA098110) & JBM Drag Tables | [Link](https://apps.dtic.mil/sti/citations/ADA098110) |
| **S16** | 1976 | NOAA, NASA, U.S. Air Force | U.S. Standard Atmosphere, 1976 (NASA NTRS) | [Link](https://ntrs.nasa.gov/citations/19770009539) |
| **S17** | 2005 | Don Miller | Miller twist rule | [Link](https://en.wikipedia.org/wiki/Miller_twist_rule) |
| **S18** | 1992 | W. Lanz, W. Odermatt | Lanz-Odermatt Long-Rod Penetration Formulae & Perforation Equations (1992) | [Link](https://xplicitmaterials.com/simulation-tools/lanz-odermatt/) |
| **S19** | 1886 | Jacob de Marre (1886); Nathan Okun / NavWeaps compendium | Jacob de Marre Armor Penetration Formula (1886) - NavWeaps Compendium | [Link](https://www.navweaps.com/index_nathan/Hstfrmla.php) |
| **S20** | 1948 | Garrett Birkhoff, Duncan P. MacDougall, Emerson M. Pugh, Sir Geoffrey Taylor | Shaped charge hydrodynamic limit penetration formula | [Link](https://www.generalstaff.org/BBOW/BalTerm/Pen_SC_HydroLimit.htm) |
| **S21** | 2020 | U.S. Ballistics & Statistical Quality Control literature | Circular error probable | [Link](https://en.wikipedia.org/wiki/Circular_error_probable) |
| **S22** | 2004 | Colin Michael Anderson (Naval Postgraduate School, DTIC ADA424672) | Generalized Weapon Effectiveness Modeling (DTIC ADA424672 - Carleton Damage Function) | [Link](https://apps.dtic.mil/sti/tr/pdf/ADA424672.pdf) |
| **S23** | 2023 | Octavian-Gabriel Chiriac, Florina Bucur, Adrian-Nicolae Rotariu, Eugen Trana | The Application of Mott's Distribution in the Fragmentation of Steel Coaxial Cylinders (Materials, 2023) | [`10.3390/ma16175783`](https://doi.org/10.3390/ma16175783) |
| **S24** | 2003 | U.S. Department of Defense (DENIX UXO Report) | DoD Report on Unexploded Ordnance (DENIX) - fuze dud rates | [Link](https://www.denix.osd.mil/mmrp/denix-files/sites/46/2016/03/03_UXO_REPORT.pdf) |
| **S25** | 1999 | Naval Air Warfare Center Weapons Division | NAWCWD TP 8431 Fuze and S&A design / reliability | [Link](https://apps.dtic.mil/sti/pdfs/ADA363924.pdf) |
| **S26** | 2018 | Donald E. Carlucci, Sidney S. Jacobson | Carlucci & Jacobson, Ballistics: Theory and Design of Guns and Ammunition | [Link](https://www.routledge.com/Ballistics-Theory-and-Design-of-Guns-and-Ammunition-Third-Edition/Carlucci-Jacobson/p/book/9781138055315) |
| **S27** | 2012 | Robert L. McCoy | McCoy, Modern Exterior Ballistics | [Link](https://books.google.com/books/about/Modern_Exterior_Ballistics.html?id=sUUxuQAACAAJ) |
| **S28** | 2000 | NATO Standardization Office | STANAG 4367 Thermodynamic Interior Ballistic Model with Global Parameters | [Link](https://quicksearch.dla.mil/qsDocDetails.aspx?ident_number=107514) |
| **S29** | 1987 | R. D. Anderson, K. D. Fickie (U.S. Army BRL) | IBHVG2 Interior Ballistics of High Velocity Guns v2 - User's Guide (DTIC ADB117104) | [Link](https://archive.org/stream/DTIC_ADB117104/DTIC_ADB117104_djvu.txt) |
| **S30** | 2022 | Radoslaw Trebinski, Zbigniew Leciejewski, Zbigniew Surma | Determining the Burning Rate of Fine-Grained Propellants in Closed Vessel Tests (Energies 2022) | [`10.3390/en15072680`](https://doi.org/10.3390/en15072680) |
| **S31** | 1996 | U.S. Army Field Artillery School | FM 6-40 Chapter 3 Ballistics (FAS mirror) | [Link](https://man.fas.org/dod-101/sys/land/docs/fm6-40-ch3.htm) |
| **S32** | 2016 | U.S. Department of the Army | TC 3-09.81 Field Artillery Manual Cannon Gunnery | [Link](https://armypubs.army.mil/epubs/DR_pubs/DR_a/pdf/web/tc3_09x81.pdf) |
| **S33** | 1979 | M. D. McKay, R. J. Beckman, W. J. Conover | McKay, Beckman & Conover (1979) Latin Hypercube Sampling, Technometrics 21(2) | [`10.1080/00401706.1979.10489755`](https://doi.org/10.1080/00401706.1979.10489755) |
| **S34** | 1958 | G. E. P. Box, Mervin E. Muller (1958) | Box-Muller transform | [Link](https://en.wikipedia.org/wiki/Box%E2%80%93Muller_transform) |
| **S35** | 1880 | Lord Rayleigh (1880) | Rayleigh distribution | [Link](https://en.wikipedia.org/wiki/Rayleigh_distribution) |
| **S36** | 2024 | NATO NAAG SG/2 | NATO SG/2 Shareable Software Suite (S4) overview | [Link](https://www.aop-37.org/img/S4-Overview-25Sep2024.pdf) |
| **S37** | 2016 | Hornady Ballistic Development Group (Jayden Quinlan et al.) | Hornady 4DOF technical paper | [Link](https://static.hornady.media/site/hornady/files/ballistic/hornady-4dof-technical-paper-v2.pdf) |
| **S38** | 1978 | Marvin E. Backman, Werner Goldsmith | The mechanics of penetration of projectiles into targets (Backman & Goldsmith, IJES 1978) | [`10.1016/0020-7225(78)90002-2`](https://doi.org/10.1016/0020-7225(78)90002-2) |
| **S39** | 2001 | W. Lanz, W. Odermatt, G. Weihrauch | Kinetic Energy Projectiles: Development History, State of the Art, Trends (19th Int. Symp. Ballistics, 2001) | [Link](https://pdfs.semanticscholar.org/c1d1/eaa46f123b748d411a7f99b54e7cacc7ba97.pdf) |
| **S40** | 2023 | Emmett Lalish (bombcad open-source verification) | bombcad reference-calculations (independent check of KB coefficients incl. duration-sign correction) | [Link](https://github.com/emmettl/bombcad/blob/main/docs/reference-calculations.md) |
| **S41** | 1972 | Allan B. Bailey, J. P. Hiatt | Sphere Drag Coefficients for a Broad Range of Mach and Reynolds Numbers (AIAA Journal) | [`10.2514/3.50387`](https://doi.org/10.2514/3.50387) |
| **S42** | 1978 | Roland Clift, John R. Grace, Martin E. Weber | Bubbles, Drops, and Particles (Sphere & Particle Drag Correlations) | [Link](https://books.google.com/books?id=U_6iPwAACAAJ) |
| **S43** | 1976 | Felix Albert Journee; E. D. Lowry; Bob Brister | Tir des fusils de chasse (1920) & Shotshell Ballistics / Shotgunning Pattern Theory | [Link](https://en.wikipedia.org/wiki/Shotgun_ballistics) |
| **S44** | 1970 | Robert A. Singer | Estimating Optimal Tracking Filter Performance for Manned Maneuvering Targets | [`10.1109/TAES.1970.310128`](https://doi.org/10.1109/TAES.1970.310128) |
| **S45** | 2001 | Yaakov Bar-Shalom, X. Rong Li, Thiagalingam Kirubarajan | Estimation with Applications to Tracking and Navigation | [`10.1002/0471221279`](https://doi.org/10.1002/0471221279) |
| **S46** | 2006 | Victor C. Chen, Fayin Li, Shen-Shyang Ho, Harry Wechsler | Micro-Doppler effect in radar: Phenomenon, model, and simulation study | [`10.1109/TAES.2006.1603402`](https://doi.org/10.1109/TAES.2006.1603402) |
| **S47** | 2017 | Matthew Ritchie, Francesco Fioranelli, Herve Borrion, Hugh Griffiths | Multistatic micro-Doppler radar feature extraction for classification of unloaded/loaded micro-drones | [`10.1049/iet-rsn.2016.0063`](https://doi.org/10.1049/iet-rsn.2016.0063) |
| **S48** | 2015 | Matthew Ritchie, Francesco Fioranelli, Hugh D. Griffiths, Borge Torvik | Micro-drone RCS analysis (IEEE Radar Conference 2015) | [`10.1109/RADARCONF.2015.7411926`](https://doi.org/10.1109/RADARCONF.2015.7411926) |
| **S49** | 2020 | Hong-Gu Kang, Jingon Joung, Jinyoung Kim, Joonhyuk Kang, Yong Soo Cho | Protect Your Sky: A Survey of Counter Unmanned Aerial Vehicle Systems | [`10.1109/ACCESS.2020.3023473`](https://doi.org/10.1109/ACCESS.2020.3023473) |
| **S50** | 2021 | Seongjoon Park, Hyeong Tae Kim, Sang-Min Lee, Hyeontae Joo, Hwang-nam Kim | Survey on Anti-Drone Systems: Components, Designs, and Challenges | [`10.1109/ACCESS.2021.3065926`](https://doi.org/10.1109/ACCESS.2021.3065926) |
| **S51** | 2008 | Merrill I. Skolnik | Radar Handbook (3rd ed.) | [Link](https://www.accessengineeringlibrary.com/) |
| **S52** | 2009 | Alan Washburn, Moshe Kress | Combat Modeling (Weapon-Target Assignment & Layered Defense Analytics) | [`10.1007/978-1-4419-0790-5`](https://doi.org/10.1007/978-1-4419-0790-5) |
| **S53** | 2014 | U.S. Department of the Army | DA PAM 385-63 Range Safety (Surface Danger Zones & Ricochet Hazard Areas) | [Link](https://armypubs.army.mil/ProductMaps/PubForm/Details.aspx?PUB_ID=104338) |
| **S54** | 2019 | Paul Zarchan | Tactical and Strategic Missile Guidance (7th ed.) | [`10.2514/4.105845`](https://doi.org/10.2514/4.105845) |
| **S55** | 1963 | Charles H. Murphy | Free Flight Motion of Symmetric Missiles (US Army BRL Report No. 1216) | [Link](https://apps.dtic.mil/) |
| **S56** | 2001 | David L. Adamy | EW 101: A First Course in Electronic Warfare | [Link](https://us.artechhouse.com/) |
| **S57** | 2012 | Zvi Rosenberg, Erez Dekel | Terminal Ballistics (Armor Defeat, Ceramics & Long-Rod Mechanics) | [`10.1007/978-3-642-25305-8`](https://doi.org/10.1007/978-3-642-25305-8) |
| **S58** | 1993 | Manfred Held (1970); Meir Mayseless et al. (Proc. 14th Int. Symp. Ballistics, 1993) | Explosive Reactive Armor (ERA) Flyer-Plate Acceleration & Jet Disruption Mechanics (Proc. 14th Int. Symp. Ballistics) | [Link](https://www.sciencedirect.com/) |
| **S59** | 1996 | Hakan Axelsson, John T. Yelverton | Chest wall velocity as a predictor of nonauditory blast injury in a complex wave environment | [`10.1097/00005373-199603001-00006`](https://doi.org/10.1097/00005373-199603001-00006) |
| **S60** | 1968 | D. E. Jarrett | Derivation of the British explosives safety distances | [`10.1111/j.1749-6632.1968.tb11963.x`](https://doi.org/10.1111/j.1749-6632.1968.tb11963.x) |
| **S61** | 2021 | NATO Standardization Office; UNODA | NATO AOP-48 Ed. 2 / STANAG 4527 & UNODA IATG 07.10 Propellant Surveillance and Stability | [Link](https://www.un.org/disarmament/convarms/ammunition/iatg/) |
| **S62** | 1969 | NATO Standardization Office | NATO STANAG 4082 Adoption of a Standard Artillery Computer Meteorological Message (METCM; superseded 2019 by STANAG 6022 METGM) | [Link](https://quicksearch.dla.mil/) |
| **S63** | 1967 | Ilya M. Sobol | On the distribution of points in a cube and the approximate evaluation of integrals (Sobol sequences) | [`10.1016/0041-5553(67)90144-9`](https://doi.org/10.1016/0041-5553(67)90144-9) |
| **S64** | 2008 | Andrea Saltelli, Marco Ratto, Terry Andres, Francesca Campolongo, Jessica Cariboni, Debora Gatelli, Michaela Saisana, Stefano Tarantola | Global Sensitivity Analysis: The Primer | [`10.1002/9780470725184`](https://doi.org/10.1002/9780470725184) |
| **S65** | 1978 | Jorge J. More | The Levenberg-Marquardt Algorithm: Implementation and Theory | [`10.1007/BFb0067700`](https://doi.org/10.1007/BFb0067700) |
| **S66** | 2007 | Tom G. Farr et al. | The Shuttle Radar Topography Mission (SRTM Digital Elevation Models) | [`10.1029/2005RG000183`](https://doi.org/10.1029/2005RG000183) |
| **S67** | 2016 | Open Geospatial Consortium; H. Butler, M. Daly, A. Doyle, S. Gillies, S. Hagen, T. Schaub | OGC KML 2.2 Standard (07-147r2) & IETF RFC 7946 (The GeoJSON Format) | [`10.17487/RFC7946`](https://doi.org/10.17487/RFC7946) |
| **S68** | 2015 | United Nations; UNODA | Convention on Cluster Munitions (2008) & UNODA IATG 02.20 / 10.10 Quantity-Distance Safety | [Link](https://www.un.org/disarmament/convarms/ammunition/iatg/) |
| **S69** | 1979 | David G. Miller, Allan B. Bailey | Sphere Drag at Sub-Critical Reynolds Numbers and Compressible Mach Numbers (J. Fluid Mech. / AEDC-TR-70-291) | [`10.1017/S0022112079000185`](https://doi.org/10.1017/S0022112079000185) |
| **S70** | 1976 | Charles B. Henderson | Drag Coefficients of Spheres in Continuum and Rarefied Flows | [`10.2514/3.61409`](https://doi.org/10.2514/3.61409) |
| **S71** | 2008 | Eric Loth | Compressibility and Rarefaction Effects on Drag of a Spherical Particle | [`10.2514/1.28943`](https://doi.org/10.2514/1.28943) |
| **S72** | 2013 | Faith A. Morrison | An Introduction to Fluid Mechanics (All-Reynolds-Number Smooth Sphere Drag Correlation) | [`10.1017/CBO9781139047463`](https://doi.org/10.1017/CBO9781139047463) |
| **S73** | 1994 | Michael J. Forrestal, B. S. Altman, J. D. Cargile, S. J. Hanchak (1994); D. J. Frew et al. (1998) | An Empirical Equation for Penetration Depth of Ogive-Nose Projectiles into Concrete Targets & Modified NDRC Spall/Perforation | [`10.1016/0734-743X(94)80024-4`](https://doi.org/10.1016/0734-743X(94)80024-4) |
| **S74** | 1967 | A. Tate | A Theory for the Deceleration of Long Rods After Impact (Tate-Alekseevskii Hydrodynamic-Strength Model) | [`10.1016/0022-5096(67)90010-5`](https://doi.org/10.1016/0022-5096(67)90010-5) |
| **S75** | 1963 | R. F. Recht, T. W. Ipson (1963); J. P. Lambert, G. H. Jonas (1976, BRL-1852) | Ballistic Perforation Dynamics (Recht-Ipson 1963) & Semi-Empirical Ballistic Limit Residual Velocity (Lambert-Jonas 1976) | [`10.1115/1.3636566`](https://doi.org/10.1115/1.3636566) |
| **S76** | 1964 | Frank E. Grubbs | Approximate Circular and Noncircular Offset Probabilities of Hitting (Elliptical CEP Theory) | [`10.1287/opre.12.1.51`](https://doi.org/10.1287/opre.12.1.51) |
| **S77** | 2010 | Andrea Saltelli, Paola Annoni, Ivano Azzini, Francesca Campolongo, Marco Ratto, Stefano Tarantola | Variance Based Sensitivity Analysis of Model Output: Design and Estimator for the Total Sensitivity Index | [`10.1016/j.cpc.2009.09.018`](https://doi.org/10.1016/j.cpc.2009.09.018) |
| **S78** | 1992 | TNO (Netherlands Organisation for Applied Scientific Research) | Methods for the Determination of Possible Damage to People and Objects Resulting from Releases of Hazardous Materials (CPR 16E Green Book) | [Link](https://content.publicatiereeksgevaarlijkestoffen.nl/documents/PGS1/PGS1_1992_v1.pdf) |
| **S79** | 1985 | Brigitta M. Dobratz, Patricia C. Crawford (1985); Paul W. Cooper (1996) | LLNL Explosives Handbook: Properties of Chemical Explosives and Explosive Simulants (UCRL-52997) & Explosives Engineering | [Link](https://www.osti.gov/biblio/6530310) |
| **S80** | 1961 | Johns Hopkins Univ. Ballistic Analysis Lab (1961/1963); NATO Standardization Office; ISO | Project THOR Technical Reports 47 & 51; NATO STANAG 4119 / 4170 / 4537 / 6022; & ISO 2859-1 Acceptance Sampling | [Link](https://www.iso.org/standard/1141.html) |
| **S81** | 1996 | D. J. Compton | An Experimental and Theoretical Investigation of Shot Cloud Ballistics | [Link](https://discovery.ucl.ac.uk/id/eprint/1382490/1/396689.pdf) |
| **S82** | 1972 | A. B. Bailey & J. Hiatt | Sphere Drag Coefficients for a Broad Range of Mach and Reynolds Numbers (and AEDC-TR-70-291 Free-Flight Measurements) | [`10.2514/3.50387`](https://doi.org/10.2514/3.50387) |
| **S83** | 1963 | R. F. Recht & T. W. Ipson | Ballistic Perforation Dynamics | [`10.1115/1.3636566`](https://doi.org/10.1115/1.3636566) |
| **S84** | 2009 | American Society of Mechanical Engineers | ASME V&V 20-2009: Standard for Verification and Validation in Computational Fluid Dynamics and Heat Transfer | [`10.1115/1.802960`](https://doi.org/10.1115/1.802960) |
| **S85** | 2010 | W. L. Oberkampf & C. J. Roy | Verification and Validation in Scientific Computing | [`10.1017/CBO9780511760396`](https://doi.org/10.1017/CBO9780511760396) |
| **S86** | 1945 | A. Wald | Sequential Tests of Statistical Hypotheses | [`10.1214/aoms/1177731118`](https://doi.org/10.1214/aoms/1177731118) |
| **S87** | 1934 | C. J. Clopper & E. S. Pearson | The Use of Confidence or Fiducial Limits Illustrated in the Case of the Binomial | [`10.1093/biomet/26.4.404`](https://doi.org/10.1093/biomet/26.4.404) |
| **S88** | 1976 | M. J. Walsh | Influence of particle drag coefficient on particle motion in high-speed flow with typical laser velocimeter applications (NASA TN D-8120) | [Link](https://ntrs.nasa.gov/citations/19760010241) |
| **S89** | 1972 | M. V. Krumins | A review of sphere drag coefficients applicable to atmospheric density sensing (NOLTR 72-34) | [Link](https://ntrs.nasa.gov/citations/19720017345) |
| **S90** | 2008 | A. Picard, R. S. Davis, M. Gläser, K. Fujii | Revised formula for the density of moist air (CIPM-2007) | [`10.1088/0026-1394/45/2/004`](https://doi.org/10.1088/0026-1394/45/2/004) |
| **S91** | 2019 | Sporting Arms and Ammunition Manufacturers' Institute (SAAMI) | Voluntary Industry Performance Standards for Pressure and Velocity of Shotshell Ammunition (SAAMI Z299.2) & Gun Recoil Formulae | [Link](https://saami.org/) |
| **S92** | 2000 | H. M. Wen | Predicting the penetration and perforation of FRP laminates struck normally by projectiles with different nose shapes | [`10.1016/S0263-8223(00)00064-7`](https://doi.org/10.1016/S0263-8223(00)00064-7) |
| **S93** | 2005 | Steven J. Lundin, Richard B. Mueller | Advanced Aircraft Materials, Engine Debris Penetration Testing (DOT/FAA/AR-03/37) | [Link](https://rosap.ntl.bts.gov/view/dot/94439) |
| **S94** | 2002 | Alan R. Washburn | Notes on Firing Theory (Naval Postgraduate School / DTIC ADA383038) | [Link](https://calhoun.nps.edu/server/api/core/bitstreams/cd8074f7-6c94-4afa-96e7-f23a057befe5/content) |
| **S95** | 1972 | M. C. Thomas, W. E. Gemmill | Increasing Salvo Kill Probability through Aim Point Patterning (NWL TR-2756 / DTIC AD0901556) | [Link](https://archive.org/stream/DTIC_AD0901556/DTIC_AD0901556_djvu.txt) |
| **S96** | 2000 | Dean A. Wilkening | A Simple Model for Calculating Ballistic Missile Defense Effectiveness (Shoot-Look-Shoot Transition Thresholds) | [`10.1080/08929880008426475`](https://doi.org/10.1080/08929880008426475) |
| **S97** | 2023 | Range Commanders Council, Range Safety Group Risk Committee | Common Risk Criteria Standards for National Test Ranges (RCC 321-23 & Supplement) | [Link](https://www.trmc.osd.mil/) |
| **S98** | 2022 | Anja Weber, Claudia Woss, Beat P. Kneubuehl, Walter Rabl | Skin laceration caused by a short distance shot from a pepper spray launcher: a case report (citing Kneubuehl 2022 Wound Ballistics, 2nd ed.) | [`10.1007/s00414-022-02936-5`](https://doi.org/10.1007/s00414-022-02936-5) |
| **S99** | 2025 | US Department of the Army / UK Ministry of Defence | Range Safety (AR 385-63 / MCO 3570.1D) & Handbook of Defence Land Ranges Safety (UK MOD JSP 403 Vol. 2 Ch. 2) | [Link](https://home.army.mil/knox/1817/4863/2551/AR_385-63_Range_Safety.pdf) |
| **S100** | 1998 | Alan Agresti, Brent A. Coull | Approximate Is Better than 'Exact' for Interval Estimation of Binomial Proportions | [`10.1080/00031305.1998.10480550`](https://doi.org/10.1080/00031305.1998.10480550) |
| **S101** | 2016 | A. V. Shelley | A Model of Human Harm from a Falling Unmanned Aircraft: Implications for UAS Regulation | [`10.15394/ijaaa.2016.1120`](https://doi.org/10.15394/ijaaa.2016.1120) |
| **S102** | 2020 | Vasilii Semkin, Jaakko Haarla, Thomas Pairon, Christopher Slezak, Sundeep Rangan, Ville Viikari, Claude Oestges | Analyzing Radar Cross Section Signatures of Diverse Drone Models at mmWave Frequencies | [`10.1109/ACCESS.2020.2979339`](https://doi.org/10.1109/ACCESS.2020.2979339) |
| **S103** | 2021 | Fredrik Svanstrom, Cristofer Englund, Fernando Alonso-Fernandez | Real-Time Drone Detection and Tracking With Visible, Thermal and Acoustic Sensors | [`10.1109/ICPR48806.2021.9413241`](https://doi.org/10.1109/ICPR48806.2021.9413241) |
| **S104** | 2019 | Jan Farlik, Miroslav Kratky, Josef Casar, Vadim Stary | Multispectral Detection of Commercial Unmanned Aerial Vehicles | [`10.3390/s19071517`](https://doi.org/10.3390/s19071517) |
| **S105** | 2022 | Narendra Singh, Michael Kroells, Chenxi Li, Eric Ching, Matthias Ihme, Christopher J. Hogan, Thomas E. Schwartzentruber | General Drag Coefficient for Flow over Spherical Particles | [`10.2514/1.J060648`](https://doi.org/10.2514/1.J060648) |
| **S106** | 2025 | Bui Thanh Phan, Roman Vitek, Jindrich Vilis, Vladimir Horak | An Analytical Model for Ballistic Performance of Fiber-Reinforced Plastic Composites | [`10.1007/s10443-025-10344-2`](https://doi.org/10.1007/s10443-025-10344-2) |
| **S107** | 2026 | Ivan Pemcak, Martin Blaha, Katerina Novackova, Teodor Balaz | Analysis of the Influence of Selected Parameters on the Success Rate of Shotgun Counter-UAS Engagements | [`10.2478/msr-2026-0012`](https://doi.org/10.2478/msr-2026-0012) |
| **S108** | 2015 | Dave Tahmoush | Review of micro-Doppler signatures | [`10.1049/iet-rsn.2015.0118`](https://doi.org/10.1049/iet-rsn.2015.0118) |
| **S109** | 1991 | Max D. Morris | Factorial Sampling Plans for Preliminary Computational Experiments | [`10.1080/00401706.1991.10484804`](https://doi.org/10.1080/00401706.1991.10484804) |
| **S110** | 2004 | Kevin Glazebrook, Alan Washburn | Shoot-Look-Shoot: A Review and Extension | [`10.1287/opre.1030.0086`](https://doi.org/10.1287/opre.1030.0086) |
| **S111** | 2005 | Q. M. Li, S. R. Reid, H. M. Wen, A. R. Telford | Local impact effects of hard missiles on concrete targets | [`10.1016/j.ijimpeng.2005.04.005`](https://doi.org/10.1016/j.ijimpeng.2005.04.005) |
| **S112** | 1995 | H. E. Bass, L. C. Sutherland, A. J. Zuckerwar, D. T. Blackstock, D. M. Hester | Atmospheric absorption of sound: Further developments | [`10.1121/1.412989`](https://doi.org/10.1121/1.412989) |
| **S113** | 1988 | Roland B. Stull | An Introduction to Boundary Layer Meteorology | [`10.1007/978-94-009-3027-8`](https://doi.org/10.1007/978-94-009-3027-8) |
| **S114** | 2008 | Scott Ferson, William L. Oberkampf, Lev Ginzburg | Model validation and predictive capability for the thermal challenge problem | [`10.1016/j.cma.2007.07.030`](https://doi.org/10.1016/j.cma.2007.07.030) |
| **S115** | 2006 | Carl Edward Rasmussen, Christopher K. I. Williams | Gaussian Processes for Machine Learning | [`10.7551/mitpress/3206.001.0001`](https://doi.org/10.7551/mitpress/3206.001.0001) |
| **S116** | 1893 | William Sutherland | The viscosity of gases and molecular force | [`10.1080/14786449308620508`](https://doi.org/10.1080/14786449308620508) |
| **S117** | 1946 | Harald T. Friis | A Note on a Simple Transmission Formula | [`10.1109/JRPROC.1946.234568`](https://doi.org/10.1109/JRPROC.1946.234568) |
| **S118** | 1998 | D. J. Frew, S. J. Hanchak, M. L. Green, M. J. Forrestal | Penetration of concrete targets with ogive-nose steel rods | [`10.1016/S0734-743X(98)00008-6`](https://doi.org/10.1016/S0734-743X(98)00008-6) |
| **S119** | 1976 | R. P. Kennedy | A review of procedures for the analysis and design of concrete structures to resist missile impact effects | [`10.1016/0029-5493(76)90015-7`](https://doi.org/10.1016/0029-5493(76)90015-7) |
| **S120** | 1966 | V. P. Alekseevskii | Penetration of a rod into a target at high velocity | [`10.1007/BF00749237`](https://doi.org/10.1007/BF00749237) |
| **S121** | 1966 | David L. Fried | Optical Resolution Through a Randomly Inhomogeneous Medium for Very Long and Very Short Exposures | [`10.1364/josa.56.001372`](https://doi.org/10.1364/josa.56.001372) |
| **S122** | 2005 | Larry C. Andrews, Ronald L. Phillips | Laser Beam Propagation through Random Media (2nd ed.) | [`10.1117/3.626196`](https://doi.org/10.1117/3.626196) |
| **S123** | 1977 | David C. Smith | High-power laser propagation: Thermal blooming | [`10.1109/proc.1977.10809`](https://doi.org/10.1109/proc.1977.10809) |
| **S124** | 2007 | James N. Benford, John A. Swegle, Edl Schamiloglu | High Power Microwaves | [`10.1201/9781003287704`](https://doi.org/10.1201/9781003287704) |
| **S125** | 2004 | Mats G. Backstrom, Karl-Gunnar Lovstrand | Susceptibility of Electronic Systems to High-Power Microwaves: Summary of Test Experience | [`10.1109/temc.2004.831814`](https://doi.org/10.1109/temc.2004.831814) |
| **S126** | 2004 | D. Nitsch, M. Camp, Frank Sabath, J. L. ter Haseborg, H. Garbe | Susceptibility of Some Electronic Equipment to HPEM Threats | [`10.1109/temc.2004.831842`](https://doi.org/10.1109/temc.2004.831842) |
| **S127** | 2001 | Bryan Lawton | Thermo-chemical erosion in gun barrels | [`10.1016/s0043-1648(01)00738-4`](https://doi.org/10.1016/s0043-1648(01)00738-4) |
| **S128** | 2022 | Jon J. Yagla, George A. Anderson | Barrel Heating in Hypervelocity Powder Guns | [`10.12783/ballistics22/36093`](https://doi.org/10.12783/ballistics22/36093) |
| **S129** | 1946 | Frederick Gerard Friedlander | The diffraction of sound pulses I. Diffraction by a semi-infinite plane | [`10.1098/rspa.1946.0046`](https://doi.org/10.1098/rspa.1946.0046) |
| **S130** | 2013 | Domenico Villano, Francesco Galliccia | Innovative Technologies for Controlled Fragmentation Warheads | [`10.1115/1.4023341`](https://doi.org/10.1115/1.4023341) |
| **S131** | 2012 | Zvi Rosenberg, Erez Dekel | Terminal Ballistics | [`10.1007/978-3-642-25305-8`](https://doi.org/10.1007/978-3-642-25305-8) |
| **S132** | 1998 | Ramon Zaera, Vicente Sanchez-Galvez | Analytical modelling of normal and oblique ballistic impact on ceramic/metal lightweight armours | [`10.1016/s0734-743x(97)00035-3`](https://doi.org/10.1016/s0734-743x(97)00035-3) |
| **S133** | 2018 | Gabi Ben-Dor, Anatoly Dubinsky, Tov Elperin | Engineering Models in High-Speed Penetration Mechanics and Their Applications | [`10.1142/11077`](https://doi.org/10.1142/11077) |
| **S134** | 2016 | Nanyaporn Intaratep, William N. Alexander, William J. Devenport, Seth M. Grace, Amanda Dropkin | Experimental Study of Quadcopter Acoustics and Performance at Static Thrust Conditions | [`10.2514/6.2016-2873`](https://doi.org/10.2514/6.2016-2873) |
| **S135** | 1995 | Wayne P. Hughes Jr. | A salvo model of warships in missile combat used to evaluate their staying power | [`10.1002/1520-6750(199503)42:2<267::aid-nav3220420209>3.0.co;2-y`](https://doi.org/10.1002/1520-6750(199503)42:2<267::aid-nav3220420209>3.0.co;2-y) |
| **S136** | 2005 | Michael J. Armstrong | A Stochastic Salvo Model for Naval Surface Combat | [`10.1287/opre.1040.0195`](https://doi.org/10.1287/opre.1040.0195) |
| **S137** | 1981 | Ching-Lai Hwang, Kwangsun Yoon | Multiple Attribute Decision Making: Methods and Applications | [`10.1007/978-3-642-48318-9`](https://doi.org/10.1007/978-3-642-48318-9) |
| **S138** | 2008 | BIPM / JCGM Working Group 1 | Evaluation of measurement data - Guide to the expression of uncertainty in measurement (JCGM 100:2008 GUM) | [`10.59161/jcgm100-2008e`](https://doi.org/10.59161/jcgm100-2008e) |
| **S139** | 2004 | Richard H. Vollmerhausen, Eddie L. Jacobs, Ronald G. Driggers | New metric for predicting target acquisition performance | [`10.1117/1.1799111`](https://doi.org/10.1117/1.1799111) |
| **S140** | 2017 | Gerald C. Holst | Electro-Optical Imaging System Performance, Sixth Edition | [`10.1117/3.2588947`](https://doi.org/10.1117/3.2588947) |
| **S141** | 1960 | J. I. Marcum | A statistical theory of target detection by pulsed radar | [`10.1109/tit.1960.1057560`](https://doi.org/10.1109/tit.1960.1057560) |
| **S142** | 1960 | Peter Swerling | Probability of detection for fluctuating targets | [`10.1109/tit.1960.1057561`](https://doi.org/10.1109/tit.1960.1057561) |
| **S143** | 1987 | Donald E. Kerr, S. A. Goudsmit, L. B. Linford, A. M. Stone | Propagation of Short Radio Waves | [`10.1049/pbew024e`](https://doi.org/10.1049/pbew024e) |
| **S144** | 1995 | Timothy A. Rose, P. D. Smith, G. C. Mays | The effectiveness of walls designed for the protection of structures against airblast from high explosives | [`10.1680/istbu.1995.27306`](https://doi.org/10.1680/istbu.1995.27306) |
| **S145** | 2008 | Xiaoqing Zhou, Hong Hao | Prediction of airblast loads on structures behind a protective barrier | [`10.1016/j.ijimpeng.2007.03.003`](https://doi.org/10.1016/j.ijimpeng.2007.03.003) |
| **S146** | 2011 | Idan E. Edri, Z. Savir, Vladimir R. Feldgun, Yuri S. Karinski, David Z. Yankelevsky | On Blast Pressure Analysis Due to a Partially Confined Explosion: I. Experimental Studies | [`10.1260/2041-4196.2.1.1`](https://doi.org/10.1260/2041-4196.2.1.1) |
| **S147** | 2016 | Vladimir R. Feldgun, Yuri S. Karinski, Idan E. Edri, David Z. Yankelevsky | Prediction of the quasi-static pressure in confined and partially confined explosions and its application to blast response simulation of flexible structures | [`10.1016/j.ijimpeng.2015.12.001`](https://doi.org/10.1016/j.ijimpeng.2015.12.001) |
| **S148** | 2005 | Chengqing Wu, Hong Hao | Modeling of simultaneous ground shock and airblast pressure on nearby structures from surface explosions | [`10.1016/j.ijimpeng.2004.03.002`](https://doi.org/10.1016/j.ijimpeng.2004.03.002) |
| **S149** | 1958 | James A. Fay, Frederick R. Riddell | Theory of Stagnation Point Heat Transfer in Dissociated Air | [`10.2514/8.7517`](https://doi.org/10.2514/8.7517) |
| **S150** | 1956 | Lester Lees | Laminar Heat Transfer Over Blunt-Nosed Bodies at Hypersonic Flight Speeds | [`10.2514/8.6977`](https://doi.org/10.2514/8.6977) |
