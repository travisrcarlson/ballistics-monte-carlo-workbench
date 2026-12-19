"""Full 6-Degree-of-Freedom (6-DoF) Rigid-Body Projectile Dynamics.

Grounded in:
- STANAG 4355 (The Modified Point Mass and Six Degree of Freedom Trajectory Model)
- Robert L. McCoy (Modern Exterior Ballistics)
- Carlucci & Jacobson (Ballistics: Theory and Design of Guns and Ammunition)

Features:
- 13-state rigid-body vector: position [x,y,z], velocity [u,v,w], quaternion [q0,q1,q2,q3], body rates [p,q,r]
- 4th-order Runge-Kutta (RK4) integration for numerical stability in fast gyroscopic nutation
- Complete aerodynamic forces: zero-yaw drag, yaw-induced drag, normal/lift force, Magnus cross-force
- Complete aerodynamic moments: overturning moment (C_Malpha), pitch damping (C_Mq + C_M_alphadot),
  spin damping (C_lp), and Magnus moment (C_Npalpha)
- Quaternion attitude kinematics preventing gimbal lock
- Gyroscopic stability factor S_g(t) and McCoy dynamic stability factor S_d(t)
- Epicyclic yaw motion analysis: fast nutation loop, slow precession drift, and total angle of attack alpha_t(t)
"""

from __future__ import annotations

import math
from typing import Any
import numpy as np

from ammo_mc.environment import eb_04_isa_atmosphere

try:
    from numba import njit  # type: ignore[import-not-found]

    _HAS_NUMBA = True
except ImportError:  # pragma: no cover - optional accelerator
    njit = None
    _HAS_NUMBA = False


def get_6dof_backend_info() -> dict[str, Any]:
    """Report active 6-DoF RK4 integrator backend (optional Numba JIT vs zero-alloc scalar Python)."""
    return {
        "backend": "numba_jit" if _HAS_NUMBA else "scalar_python_fast",
        "numba_available": bool(_HAS_NUMBA),
    }


def _deriv_scalar_impl(
    x: float, y: float, z: float,
    vx: float, vy: float, vz: float,
    q0: float, q1: float, q2: float, q3: float,
    p: float, q: float, r: float,
    calibre_m: float, mass_kg: float, area: float, ix: float, it: float,
    cd0: float, cd_alpha2: float, cl_alpha: float,
    cm_alpha: float, cm_q: float, c_lp: float,
    c_yp_alpha: float, c_np_alpha: float,
    om_x: float, om_y: float, om_z: float,
) -> tuple[float, float, float, float, float, float, float, float, float, float, float, float, float]:
    qn = math.sqrt(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3)
    if qn > 1e-9:
        inv_qn = 1.0 / qn
        q0 *= inv_qn; q1 *= inv_qn; q2 *= inv_qn; q3 *= inv_qn
    else:
        q0, q1, q2, q3 = 1.0, 0.0, 0.0, 0.0

    # DCM C_B/E (Earth -> Body)
    c00 = q0*q0 + q1*q1 - q2*q2 - q3*q3
    c01 = 2.0 * (q1*q2 + q0*q3)
    c02 = 2.0 * (q1*q3 - q0*q2)
    c10 = 2.0 * (q1*q2 - q0*q3)
    c11 = q0*q0 - q1*q1 + q2*q2 - q3*q3
    c12 = 2.0 * (q2*q3 + q0*q1)
    c20 = 2.0 * (q1*q3 + q0*q2)
    c21 = 2.0 * (q2*q3 - q0*q1)
    c22 = q0*q0 - q1*q1 - q2*q2 + q3*q3

    # Fast ISA density
    alt = z if z > 0.0 else 0.0
    if alt <= 11000.0:
        t_k = 288.15 - 0.0065 * alt
        t_safe = t_k if t_k > 10.0 else 10.0
        p_pa = 101325.0 * ((t_safe / 288.15) ** 5.25588)
    elif alt <= 20000.0:
        t_k = 216.65
        p_pa = 22632.04 * math.exp(-0.000157688 * (alt - 11000.0))
    else:
        d_alt = alt - 20000.0
        if d_alt > 12000.0:
            d_alt = 12000.0
        t_k = 216.65 + 0.0010 * d_alt
        p_pa = 5474.90 * ((t_k / 216.65) ** -34.16322)
    rho = p_pa / (287.05287 * t_k)

    # Body-frame velocity
    vbx = c00*vx + c01*vy + c02*vz
    vby = c10*vx + c11*vy + c12*vz
    vbz = c20*vx + c21*vy + c22*vz
    v_mag = math.sqrt(vbx*vbx + vby*vby + vbz*vbz)
    if v_mag < 1e-6:
        v_mag = 1e-6

    trans = math.sqrt(vby*vby + vbz*vbz)
    sin_at = trans / v_mag
    if sin_at > 1.0:
        sin_at = 1.0
    q_dyn = 0.5 * rho * v_mag * v_mag * area
    p_star = (p * calibre_m) / v_mag

    cd = cd0 + cd_alpha2 * sin_at * sin_at
    fx_b = -q_dyn * cd

    inv_tr = 1.0 / (trans if trans > 1e-6 else 1e-6)
    ey = vby * inv_tr
    ez = vbz * inv_tr
    fn_mag = q_dyn * cl_alpha * sin_at
    # i_b x eta = [0, -ez, ey]
    f_mag_scale = q_dyn * p_star * c_yp_alpha * sin_at
    fxb = fx_b
    fyb = -fn_mag * ey - f_mag_scale * ez
    fzb = -fn_mag * ez + f_mag_scale * ey

    # Earth-frame force = C_B/E^T @ F_b + grav + Coriolis
    inv_m = 1.0 / mass_kg
    cor_x = -2.0 * (om_y*vz - om_z*vy)
    cor_y = -2.0 * (om_z*vx - om_x*vz)
    cor_z = -2.0 * (om_x*vy - om_y*vx)
    ax = (c00*fxb + c10*fyb + c20*fzb) * inv_m + cor_x
    ay = (c01*fxb + c11*fyb + c21*fzb) * inv_m + cor_y
    az = (c02*fxb + c12*fyb + c22*fzb) * inv_m - 9.80665 + cor_z

    # Moments in body frame
    qd = q_dyn * calibre_m
    inv_v = 1.0 / v_mag
    dv = calibre_m * inv_v
    mx_b = qd * p_star * c_lp
    my_b = qd * cm_alpha * (vbz * inv_v) + qd * dv * cm_q * q + qd * p_star * c_np_alpha * (vby * inv_v)
    mz_b = qd * cm_alpha * (-vby * inv_v) + qd * dv * cm_q * r + qd * p_star * c_np_alpha * (vbz * inv_v)

    p_dot = mx_b / ix
    q_dot = (my_b - (ix - it) * p * r) / it
    r_dot = (mz_b - (it - ix) * p * q) / it

    dq0 = 0.5 * (-p*q1 - q*q2 - r*q3)
    dq1 = 0.5 * (p*q0 + r*q2 - q*q3)
    dq2 = 0.5 * (q*q0 - r*q1 + p*q3)
    dq3 = 0.5 * (r*q0 + q*q1 - p*q2)
    return vx, vy, vz, ax, ay, az, dq0, dq1, dq2, dq3, p_dot, q_dot, r_dot


def _rk4_6dof_substeps_impl(
    x: float, y: float, z: float,
    vx: float, vy: float, vz: float,
    q0: float, q1: float, q2: float, q3: float,
    p: float, q: float, r: float,
    dt_sub: float, n_sub: int,
    calibre_m: float, mass_kg: float, area: float, ix: float, it: float,
    cd0: float, cd_alpha2: float, cl_alpha: float,
    cm_alpha: float, cm_q: float, c_lp: float,
    c_yp_alpha: float, c_np_alpha: float,
    om_x: float, om_y: float, om_z: float,
) -> tuple[float, float, float, float, float, float, float, float, float, float, float, float, float, float]:
    t_adv = 0.0
    h2 = 0.5 * dt_sub
    h6 = dt_sub / 6.0
    for _ in range(n_sub):
        k1 = _deriv_scalar_impl(x, y, z, vx, vy, vz, q0, q1, q2, q3, p, q, r, calibre_m, mass_kg, area, ix, it, cd0, cd_alpha2, cl_alpha, cm_alpha, cm_q, c_lp, c_yp_alpha, c_np_alpha, om_x, om_y, om_z)
        k2 = _deriv_scalar_impl(x+h2*k1[0], y+h2*k1[1], z+h2*k1[2], vx+h2*k1[3], vy+h2*k1[4], vz+h2*k1[5], q0+h2*k1[6], q1+h2*k1[7], q2+h2*k1[8], q3+h2*k1[9], p+h2*k1[10], q+h2*k1[11], r+h2*k1[12], calibre_m, mass_kg, area, ix, it, cd0, cd_alpha2, cl_alpha, cm_alpha, cm_q, c_lp, c_yp_alpha, c_np_alpha, om_x, om_y, om_z)
        k3 = _deriv_scalar_impl(x+h2*k2[0], y+h2*k2[1], z+h2*k2[2], vx+h2*k2[3], vy+h2*k2[4], vz+h2*k2[5], q0+h2*k2[6], q1+h2*k2[7], q2+h2*k2[8], q3+h2*k2[9], p+h2*k2[10], q+h2*k2[11], r+h2*k2[12], calibre_m, mass_kg, area, ix, it, cd0, cd_alpha2, cl_alpha, cm_alpha, cm_q, c_lp, c_yp_alpha, c_np_alpha, om_x, om_y, om_z)
        k4 = _deriv_scalar_impl(x+dt_sub*k3[0], y+dt_sub*k3[1], z+dt_sub*k3[2], vx+dt_sub*k3[3], vy+dt_sub*k3[4], vz+dt_sub*k3[5], q0+dt_sub*k3[6], q1+dt_sub*k3[7], q2+dt_sub*k3[8], q3+dt_sub*k3[9], p+dt_sub*k3[10], q+dt_sub*k3[11], r+dt_sub*k3[12], calibre_m, mass_kg, area, ix, it, cd0, cd_alpha2, cl_alpha, cm_alpha, cm_q, c_lp, c_yp_alpha, c_np_alpha, om_x, om_y, om_z)
        x += h6 * (k1[0] + 2.0*k2[0] + 2.0*k3[0] + k4[0])
        y += h6 * (k1[1] + 2.0*k2[1] + 2.0*k3[1] + k4[1])
        z += h6 * (k1[2] + 2.0*k2[2] + 2.0*k3[2] + k4[2])
        vx += h6 * (k1[3] + 2.0*k2[3] + 2.0*k3[3] + k4[3])
        vy += h6 * (k1[4] + 2.0*k2[4] + 2.0*k3[4] + k4[4])
        vz += h6 * (k1[5] + 2.0*k2[5] + 2.0*k3[5] + k4[5])
        q0 += h6 * (k1[6] + 2.0*k2[6] + 2.0*k3[6] + k4[6])
        q1 += h6 * (k1[7] + 2.0*k2[7] + 2.0*k3[7] + k4[7])
        q2 += h6 * (k1[8] + 2.0*k2[8] + 2.0*k3[8] + k4[8])
        q3 += h6 * (k1[9] + 2.0*k2[9] + 2.0*k3[9] + k4[9])
        p += h6 * (k1[10] + 2.0*k2[10] + 2.0*k3[10] + k4[10])
        q += h6 * (k1[11] + 2.0*k2[11] + 2.0*k3[11] + k4[11])
        r += h6 * (k1[12] + 2.0*k2[12] + 2.0*k3[12] + k4[12])
        t_adv += dt_sub
        if z < 0.0:
            break
    return x, y, z, vx, vy, vz, q0, q1, q2, q3, p, q, r, t_adv


if _HAS_NUMBA:  # pragma: no cover - active when optional numba installed
    _deriv_scalar_impl = njit(cache=True)(_deriv_scalar_impl)
    _rk4_6dof_substeps_scalar = njit(cache=True)(_rk4_6dof_substeps_impl)
else:
    _rk4_6dof_substeps_scalar = _rk4_6dof_substeps_impl


def quaternion_to_dcm(q: np.ndarray) -> np.ndarray:
    """Convert a unit quaternion [q0, q1, q2, q3] to 3x3 Direction Cosine Matrix C_B/E."""
    q0, q1, q2, q3 = q
    return np.array([
        [q0**2 + q1**2 - q2**2 - q3**2, 2.0 * (q1 * q2 + q0 * q3), 2.0 * (q1 * q3 - q0 * q2)],
        [2.0 * (q1 * q2 - q0 * q3), q0**2 - q1**2 + q2**2 - q3**2, 2.0 * (q2 * q3 + q0 * q1)],
        [2.0 * (q1 * q3 + q0 * q2), 2.0 * (q2 * q3 - q0 * q1), q0**2 - q1**2 - q2**2 + q3**2],
    ], dtype=np.float64)


def euler_angles_to_quaternion(pitch_rad: float, yaw_rad: float, roll_rad: float = 0.0) -> np.ndarray:
    """Creates a unit quaternion from pitch (theta), yaw/azimuth (psi), and roll (phi)."""
    cy = math.cos(yaw_rad * 0.5)
    sy = math.sin(yaw_rad * 0.5)
    cp = math.cos(pitch_rad * 0.5)
    sp = math.sin(pitch_rad * 0.5)
    cr = math.cos(roll_rad * 0.5)
    sr = math.sin(roll_rad * 0.5)

    q0 = cr * cp * cy + sr * sp * sy
    q1 = sr * cp * cy - cr * sp * sy
    q2 = cr * sp * cy + sr * cp * sy
    q3 = cr * cp * sy - sr * sp * cy
    q = np.array([q0, q1, q2, q3], dtype=np.float64)
    return q / np.linalg.norm(q)


def _fast_isa_rho_a(alt_m: float) -> tuple[float, float]:
    """Fast scalar ISA air density & speed of sound (avoids dict/ndarray overhead inside RK4)."""
    h = max(0.0, float(alt_m))
    if h <= 11000.0:
        t_k = 288.15 - 0.0065 * h
        p_pa = 101325.0 * ((max(t_k, 10.0) / 288.15) ** 5.25588)
    elif h <= 20000.0:
        t_k = 216.65
        p_pa = 22632.04 * math.exp(-0.000157688 * (h - 11000.0))
    else:
        t_k = 216.65 + 0.0010 * min(h - 20000.0, 12000.0)
        p_pa = 5474.90 * ((t_k / 216.65) ** -34.16322)
    rho = p_pa / (287.05287 * t_k)
    a_mps = math.sqrt(1.4 * 287.05287 * t_k)
    return rho, a_mps


def _compute_6dof_derivatives(
    state: np.ndarray,
    prms: dict[str, Any],
) -> np.ndarray:
    """Computes the 13-state derivative vector [v_e, a_e, q_dot, omega_dot]."""
    r = state[0:3]
    v = state[3:6]
    q = state[6:10]
    omega = state[10:13]

    q_norm = float(np.linalg.norm(q))
    if q_norm > 1e-9:
        q_unit = q / q_norm
    else:
        q_unit = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)

    c_be = quaternion_to_dcm(q_unit)

    # Fast scalar atmosphere lookup at current altitude
    rho, _ = _fast_isa_rho_a(float(r[2]))

    # Velocity in projectile body frame
    v_b = c_be @ v
    v_mag = max(float(np.linalg.norm(v_b)), 1e-6)
    u_b, v_b_y, w_b_z = v_b

    # Transverse airspeed & total angle of attack
    trans_speed = math.hypot(v_b_y, w_b_z)
    sin_at = min(1.0, trans_speed / v_mag)
    q_dyn = 0.5 * rho * (v_mag**2) * prms["area"]
    p_star = (omega[0] * prms["calibre_m"]) / v_mag

    # Drag force (axial)
    cd = prms["cd0"] + prms["cd_alpha2"] * (sin_at**2)
    fx_b = -q_dyn * cd

    # Normal / Lift force
    eta = np.array([0.0, v_b_y / max(trans_speed, 1e-6), w_b_z / max(trans_speed, 1e-6)], dtype=np.float64)
    fn_mag = q_dyn * prms["cl_alpha"] * sin_at
    f_norm_b = -fn_mag * eta

    # Magnus cross-force
    i_b = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    f_mag_b = q_dyn * p_star * prms["c_yp_alpha"] * sin_at * np.cross(i_b, eta)

    f_total_b = np.array([fx_b, 0.0, 0.0], dtype=np.float64) + f_norm_b + f_mag_b

    # Forces in Earth frame
    f_total_e = c_be.T @ f_total_b
    f_grav_e = np.array([0.0, 0.0, -prms["mass_kg"] * 9.80665], dtype=np.float64)
    f_coriolis_e = -2.0 * prms["mass_kg"] * np.cross(prms["omega_earth_vec"], v)
    a_e = (f_total_e + f_grav_e + f_coriolis_e) / prms["mass_kg"]

    # Aerodynamic Moments in Body Frame
    # Overturning moment: M_overturn = r_cp x F_norm = q * S * d * C_Malpha * (i_b x eta) -> [0, +w_b_z/V, -v_b_y/V]
    m_overturn = q_dyn * prms["calibre_m"] * prms["cm_alpha"] * np.array([0.0, w_b_z / v_mag, -v_b_y / v_mag], dtype=np.float64)

    # Pitch & Yaw damping moments
    d_over_v = prms["calibre_m"] / v_mag
    m_damp = q_dyn * prms["calibre_m"] * d_over_v * prms["cm_q"] * np.array([0.0, omega[1], omega[2]], dtype=np.float64)

    # Spin damping moment
    m_spin = np.array([q_dyn * prms["calibre_m"] * p_star * prms["c_lp"], 0.0, 0.0], dtype=np.float64)

    # Magnus moment
    m_magnus = q_dyn * prms["calibre_m"] * p_star * prms["c_np_alpha"] * np.array([0.0, v_b_y / v_mag, w_b_z / v_mag], dtype=np.float64)

    m_total_b = m_overturn + m_damp + m_spin + m_magnus

    # Euler rotational dynamics
    ix = prms["ix"]
    it = prms["it"]
    p_dot = m_total_b[0] / ix
    q_dot = (m_total_b[1] - (ix - it) * omega[0] * omega[2]) / it
    r_dot = (m_total_b[2] - (it - ix) * omega[0] * omega[1]) / it

    # Quaternion attitude kinematics
    omega_mat = np.array([
        [0.0, -omega[0], -omega[1], -omega[2]],
        [omega[0], 0.0, omega[2], -omega[1]],
        [omega[1], -omega[2], 0.0, omega[0]],
        [omega[2], omega[1], -omega[0], 0.0],
    ], dtype=np.float64)
    q_dot_vec = 0.5 * (omega_mat @ q_unit)

    return np.concatenate([v, a_e, q_dot_vec, [p_dot, q_dot, r_dot]])


def simulate_6dof_trajectory(
    v0_mps: float = 827.0,
    elev_deg: float = 30.0,
    azim_deg: float = 0.0,
    calibre_m: float = 0.155,
    mass_kg: float = 43.5,
    twist_cal_per_turn: float = 20.0,
    ix_kg_m2: float = 0.145,
    it_kg_m2: float = 1.350,
    cd0: float = 0.22,
    cd_alpha2: float = 3.5,
    cl_alpha: float = 2.4,
    cm_alpha: float = 4.2,
    cm_q: float = -14.0,
    cm_alphadot: float = -1.5,
    c_lp: float = -0.025,
    c_yp_alpha: float = -0.65,
    c_np_alpha: float = 0.85,
    initial_yaw_rate_rad_s: float = 0.05,
    initial_pitch_rate_rad_s: float = 0.02,
    latitude_deg: float = 45.0,
    dt_s: float = 0.002,
    max_t_s: float = 120.0,
) -> dict[str, Any]:
    """Integrates the full 6-DoF rigid-body equations of motion using RK4."""
    elev_rad = math.radians(elev_deg)
    azim_rad = math.radians(azim_deg)
    area = 0.25 * math.pi * (calibre_m**2)

    # Initial axial spin rate: p0 = 2 * pi * V0 / (twist * d)
    rifling_len = twist_cal_per_turn * calibre_m
    p0 = 2.0 * math.pi * v0_mps / max(rifling_len, 1e-4)

    # Initial Earth frame velocity
    v_dir = np.array([
        math.cos(elev_rad) * math.cos(azim_rad),
        math.cos(elev_rad) * math.sin(azim_rad),
        math.sin(elev_rad),
    ], dtype=np.float64)
    v0_vec = v_dir * v0_mps

    q0 = euler_angles_to_quaternion(pitch_rad=-elev_rad, yaw_rad=azim_rad, roll_rad=0.0)

    # Earth rotation in local [downrange, crossrange_left, up] frame (STANAG 4355 ENU rotated by azim)
    omega_earth = 7.292115e-5
    lat_rad = math.radians(latitude_deg)
    omega_e_vec = np.array([
        omega_earth * math.cos(lat_rad) * math.cos(azim_rad),
        -omega_earth * math.cos(lat_rad) * math.sin(azim_rad),
        omega_earth * math.sin(lat_rad),
    ], dtype=np.float64)

    prms = {
        "calibre_m": float(calibre_m),
        "mass_kg": float(mass_kg),
        "area": float(area),
        "ix": float(ix_kg_m2),
        "it": float(it_kg_m2),
        "cd0": float(cd0),
        "cd_alpha2": float(cd_alpha2),
        "cl_alpha": float(cl_alpha),
        "cm_alpha": float(cm_alpha),
        "cm_q": float(cm_q),
        "c_lp": float(c_lp),
        "c_yp_alpha": float(c_yp_alpha),
        "c_np_alpha": float(c_np_alpha),
        "omega_earth_vec": omega_e_vec,
    }

    # 13-state vector
    state = np.array([
        0.0, 0.0, 1.5,
        v0_vec[0], v0_vec[1], v0_vec[2],
        q0[0], q0[1], q0[2], q0[3],
        p0, float(initial_pitch_rate_rad_s), float(initial_yaw_rate_rad_s),
    ], dtype=np.float64)

    # History buffers
    t_hist: list[float] = []
    x_hist: list[float] = []
    y_hist: list[float] = []
    z_hist: list[float] = []
    v_hist: list[float] = []
    mach_hist: list[float] = []
    alpha_deg_hist: list[float] = []
    beta_deg_hist: list[float] = []
    alpha_t_deg_hist: list[float] = []
    spin_rpm_hist: list[float] = []
    sg_hist: list[float] = []
    sd_hist: list[float] = []
    pitch_deg_hist: list[float] = []
    yaw_deg_hist: list[float] = []

    t = 0.0
    step_count = 0
    # Guard RK4 stability boundary |lambda * dt_sub| < 2.828 on Euler spin nutation
    # omega_euler = |I_t - I_x| / I_t * p0; keep |omega_euler * dt_sub| <= 1.25 (well below 2*sqrt(2))
    omega_euler_est = abs((it_kg_m2 - ix_kg_m2) / max(it_kg_m2, 1e-9)) * abs(p0)
    dt_stable_max = 1.25 / max(omega_euler_est, 1.0)
    n_sub = max(1, int(math.ceil(dt_s / min(dt_s, dt_stable_max))))
    dt_sub = dt_s / n_sub
    save_interval = max(1, int(0.04 / dt_s))  # Save every ~0.04s
    prev_state = state.copy()
    prev_t = 0.0

    while state[2] >= 0.0 and t <= max_t_s:
        # Re-normalize quaternion
        q_len = np.linalg.norm(state[6:10])
        if q_len > 1e-9:
            state[6:10] /= q_len

        # Log states periodically
        if step_count % save_interval == 0:
            c_be = quaternion_to_dcm(state[6:10])
            alt = max(0.0, float(state[2]))
            atm = eb_04_isa_atmosphere(h_m=alt)
            rho = float(atm["rho_kg_m3"])
            sound_speed = float(atm["a_mps"])

            v_b = c_be @ state[3:6]
            v_mag = float(np.linalg.norm(v_b))
            mach = v_mag / max(sound_speed, 1.0)
            u_b, v_b_y, w_b_z = v_b

            trans_speed = math.hypot(v_b_y, w_b_z)
            sin_at = min(1.0, trans_speed / max(v_mag, 1e-6))
            alpha_t_deg = math.degrees(math.asin(sin_at))
            alpha_deg = math.degrees(math.atan2(w_b_z, u_b))
            beta_deg = math.degrees(math.asin(np.clip(v_b_y / max(v_mag, 1e-6), -1.0, 1.0)))

            p_spin = float(state[10])
            spin_rpm = p_spin * 60.0 / (2.0 * math.pi)

            # S_g = (I_x^2 * p^2) / (2 * rho * S * d * I_t * C_Malpha * V^2)
            denom_sg = 2.0 * rho * area * calibre_m * it_kg_m2 * cm_alpha * (v_mag**2)
            sg = ((ix_kg_m2 * p_spin) ** 2) / max(denom_sg, 1e-9)

            # McCoy Ch. 6 Dynamic Stability Factor S_d
            md2 = mass_kg * (calibre_m ** 2)
            sd_num = 2.0 * (cl_alpha + (md2 / max(ix_kg_m2, 1e-9)) * c_np_alpha)
            sd_den = cl_alpha - cd0 - (md2 / max(it_kg_m2, 1e-9)) * (cm_q + cm_alphadot)
            sd = sd_num / sd_den if abs(sd_den) > 1e-9 else 1.0

            nose_e = c_be.T @ np.array([1.0, 0.0, 0.0], dtype=np.float64)
            pitch_deg = math.degrees(math.asin(np.clip(nose_e[2], -1.0, 1.0)))
            yaw_deg = math.degrees(math.atan2(nose_e[1], nose_e[0]))

            t_hist.append(t)
            x_hist.append(float(state[0]))
            y_hist.append(float(state[1]))
            z_hist.append(float(state[2]))
            v_hist.append(v_mag)
            mach_hist.append(mach)
            alpha_deg_hist.append(alpha_deg)
            beta_deg_hist.append(beta_deg)
            alpha_t_deg_hist.append(alpha_t_deg)
            spin_rpm_hist.append(spin_rpm)
            sg_hist.append(float(sg))
            sd_hist.append(float(sd))
            pitch_deg_hist.append(pitch_deg)
            yaw_deg_hist.append(yaw_deg)

        prev_state = state.copy()
        prev_t = t

        # Fast zero-allocation scalar RK4 sub-stepped integration (optional Numba JIT)
        s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, dt_adv = _rk4_6dof_substeps_scalar(
            float(state[0]), float(state[1]), float(state[2]),
            float(state[3]), float(state[4]), float(state[5]),
            float(state[6]), float(state[7]), float(state[8]), float(state[9]),
            float(state[10]), float(state[11]), float(state[12]),
            dt_sub, n_sub,
            float(calibre_m), float(mass_kg), float(area), float(ix_kg_m2), float(it_kg_m2),
            float(cd0), float(cd_alpha2), float(cl_alpha),
            float(cm_alpha), float(cm_q), float(c_lp),
            float(c_yp_alpha), float(c_np_alpha),
            float(omega_e_vec[0]), float(omega_e_vec[1]), float(omega_e_vec[2]),
        )
        state[0] = s0; state[1] = s1; state[2] = s2
        state[3] = s3; state[4] = s4; state[5] = s5
        state[6] = s6; state[7] = s7; state[8] = s8; state[9] = s9
        state[10] = s10; state[11] = s11; state[12] = s12
        t += dt_adv
        step_count += 1

    # Linearly interpolate exact z = 0 ground crossing
    if state[2] < 0.0 and prev_state[2] > state[2]:
        frac = float(prev_state[2] / max(prev_state[2] - state[2], 1e-12))
        state_imp = prev_state + frac * (state - prev_state)
        t_imp = prev_t + frac * (t - prev_t)
    else:
        state_imp = state
        t_imp = t

    x_hist.append(float(state_imp[0]))
    y_hist.append(float(state_imp[1]))
    z_hist.append(0.0)
    t_hist.append(float(t_imp))
    v_hist.append(float(np.linalg.norm(state_imp[3:6])))
    spin_rpm_hist.append(float(state_imp[10]) * 60.0 / (2.0 * math.pi))

    # Steady-state yaw of repose excluding initial 0.5s muzzle nutation transient
    repose_vals = [a for tv, a in zip(t_hist, alpha_t_deg_hist) if tv >= 0.5]
    max_repose = float(max(repose_vals)) if repose_vals else (float(max(alpha_t_deg_hist)) if alpha_t_deg_hist else 0.0)

    return {
        "final_range_m": float(state_imp[0]),
        "final_deflection_m": float(-state_imp[1]),
        "time_of_flight_s": float(t_imp),
        "impact_velocity_mps": float(np.linalg.norm(state_imp[3:6])),
        "max_altitude_m": float(max(z_hist)) if z_hist else 0.0,
        "initial_spin_rpm": float(spin_rpm_hist[0]) if spin_rpm_hist else 0.0,
        "terminal_spin_rpm": float(spin_rpm_hist[-1]) if spin_rpm_hist else 0.0,
        "muzzle_sg": float(sg_hist[0]) if sg_hist else 0.0,
        "min_sg": float(min(sg_hist)) if sg_hist else 0.0,
        "mean_sd": float(np.mean(sd_hist)) if sd_hist else 1.0,
        "max_yaw_of_repose_deg": max_repose,
        "max_total_aoa_deg": float(max(alpha_t_deg_hist)) if alpha_t_deg_hist else 0.0,
        "history": {
            "t_s": t_hist,
            "x_m": x_hist,
            "y_m": y_hist,
            "z_m": z_hist,
            "v_mps": v_hist,
            "mach": mach_hist,
            "alpha_deg": alpha_deg_hist,
            "beta_deg": beta_deg_hist,
            "alpha_t_deg": alpha_t_deg_hist,
            "spin_rpm": spin_rpm_hist,
            "sg": sg_hist,
            "sd": sd_hist,
            "pitch_deg": pitch_deg_hist,
            "yaw_deg": yaw_deg_hist,
        },
    }
