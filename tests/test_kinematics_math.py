"""Equation-level checks of the kinematics, flatness and allocation code against
docs/HOVERWISE_MATHEMATICAL_MODEL.pdf (forward and velocity kinematics, differential flatness,
rotor allocation). Each test states the equation it verifies.

Conventions (identical everywhere in the project): world z up, body x forward / y left / z up,
R = Rz(psi) Ry(theta) Rx(phi), omega_B = W(eta) eta_dot, rotor thrust f_i along +z_B.
"""
import os
import sys

import numpy as np
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from hoverwise.allocation import RotorAllocator
from hoverwise.control.controllers import BaseController
from hoverwise.dynamics import QuadcopterDynamics, QuadcopterParams
from hoverwise.kinematics import attitude_jacobian_w, attitude_jacobian_w_inv, check_kinematic_singularity, control_allocation_matrix, euler_to_rot_matrix, flatness_inverse_kinematics, forward_kinematics_rotors, full_velocity_jacobian, get_rotor_positions_body, homogeneous_transform, rot_matrix_to_euler, rot_x, rot_y, rot_z, tilt_from_force

RNG = np.random.default_rng(12345)


def _skew_vee(S):
    return np.array([S[2, 1], S[0, 2], S[1, 0]])


# ------------------------------------------------------------------ rotations
def test_rotation_is_zyx_product_and_in_SO3():
    for _ in range(50):
        phi, th, psi = RNG.uniform(-1.4, 1.4, 3)
        R = euler_to_rot_matrix(phi, th, psi)
        assert np.allclose(R, rot_z(psi) @ rot_y(th) @ rot_x(phi), atol=1e-12)
        assert np.allclose(R.T @ R, np.eye(3), atol=1e-12) and np.isclose(np.linalg.det(R), 1.0)


def test_euler_roundtrip_away_from_gimbal_lock():
    for _ in range(100):
        eta = np.array([RNG.uniform(-3, 3), RNG.uniform(-1.4, 1.4), RNG.uniform(-3, 3)])
        assert np.allclose(rot_matrix_to_euler(euler_to_rot_matrix(*eta)), eta, atol=1e-9)


def test_homogeneous_transform_maps_body_points_to_world():
    R, p = euler_to_rot_matrix(0.2, -0.3, 1.0), np.array([1.0, -2.0, 3.0])
    T = homogeneous_transform(R, p)
    q = np.array([0.1, 0.2, -0.3])
    assert np.allclose((T @ np.r_[q, 1.0])[:3], R @ q + p)
    assert np.allclose(np.linalg.inv(T)[:3, :3], R.T)


def test_rotor_forward_kinematics_matches_body_geometry():
    R, p = euler_to_rot_matrix(0.1, 0.2, -0.7), np.array([1.0, 2.0, 3.0])
    rw = forward_kinematics_rotors(p, R, 0.225, "x")
    assert np.allclose(rw, p + (R @ get_rotor_positions_body(0.225, "x").T).T)
    assert np.allclose(np.linalg.norm(get_rotor_positions_body(0.225, "x"), axis=1), 0.225)


# ------------------------------------------------------------- velocity kinematics
def test_attitude_jacobian_matches_rotation_rate():
    """[omega_B]_x = R^T R_dot  and  omega_B = W(eta) eta_dot  (checked by central differences)."""
    h = 1e-6
    for _ in range(50):
        eta = np.array([RNG.uniform(-1, 1), RNG.uniform(-1.2, 1.2), RNG.uniform(-3, 3)])
        eta_dot = RNG.normal(size=3)
        Rp = euler_to_rot_matrix(*(eta + h * eta_dot))
        Rm = euler_to_rot_matrix(*(eta - h * eta_dot))
        R = euler_to_rot_matrix(*eta)
        omega_fd = _skew_vee(R.T @ (Rp - Rm) / (2 * h))
        assert np.allclose(omega_fd, attitude_jacobian_w(eta[0], eta[1]) @ eta_dot, atol=1e-6)


def test_jacobian_inverse_determinant_and_singularity():
    for _ in range(50):
        phi, th = RNG.uniform(-1.3, 1.3, 2)
        W, Wi = attitude_jacobian_w(phi, th), attitude_jacobian_w_inv(phi, th)
        assert np.allclose(W @ Wi, np.eye(3), atol=1e-9)
        assert np.isclose(np.linalg.det(W), np.cos(th))
        assert np.isclose(check_kinematic_singularity(th)[1], abs(np.cos(th)))
    assert check_kinematic_singularity(np.pi / 2)[0]
    assert not check_kinematic_singularity(np.deg2rad(30.0))[0]
    # practical limit of the controllers: tilt <= 30 deg  =>  |cos(theta)| >= cos(30 deg) = 0.866
    assert np.cos(np.deg2rad(30.0)) > 0.86


def test_full_jacobian_maps_body_twist_to_generalised_rates():
    eta, v_b, w_b = np.array([0.2, -0.4, 1.1]), RNG.normal(size=3), RNG.normal(size=3)
    R = euler_to_rot_matrix(*eta)
    q_dot = full_velocity_jacobian(R, eta[0], eta[1]) @ np.r_[v_b, w_b]
    assert np.allclose(q_dot[:3], R @ v_b)
    assert np.allclose(attitude_jacobian_w(eta[0], eta[1]) @ q_dot[3:], w_b, atol=1e-9)


# ------------------------------------------------------------------- flatness
def test_flatness_yaw_alignment_and_force_direction():
    """R_d = Rz(psi_d) Ry(theta_d) Rx(phi_d) has Z-Y-X yaw exactly psi_d and R_d e3 = F/||F||."""
    m, g = 1.05, 9.81
    D = np.array([0.15, 0.15, 0.25])
    for _ in range(200):
        a, v, psi = RNG.normal(size=3) * 2, RNG.normal(size=3), RNG.uniform(-np.pi, np.pi)
        F = m * (a + [0, 0, g]) + D * v
        if F[2] < 0.3 * m * g:
            continue
        U, phi, th, R = flatness_inverse_kinematics(np.zeros(3), v, a, psi, m, g, D)
        assert np.isclose(U, np.linalg.norm(F))
        assert np.allclose(R[:, 2], F / np.linalg.norm(F), atol=1e-12)
        assert np.allclose(R, euler_to_rot_matrix(phi, th, psi), atol=1e-12)
        e = rot_matrix_to_euler(R)
        assert abs((e[2] - psi + np.pi) % (2 * np.pi) - np.pi) < 1e-9
        assert abs(phi) < np.pi / 2 and abs(th) < np.pi / 2


def test_flatness_matches_controller_tilt_and_hover_is_level():
    for _ in range(100):
        F, psi = RNG.normal(size=3) + [0, 0, 9.0], RNG.uniform(-np.pi, np.pi)
        a = BaseController._tilt_from_force(F, psi)
        b = tilt_from_force(F, psi)
        assert np.allclose(a[:2], b[:2]) and np.allclose(a[2], b[2])
    U, phi, th, R = flatness_inverse_kinematics(np.zeros(3), np.zeros(3), np.zeros(3), 0.7, 1.05, 9.81)
    assert np.isclose(U, 1.05 * 9.81) and abs(phi) < 1e-12 and abs(th) < 1e-12


def test_flatness_signs_follow_world_convention():
    """Accelerating along +x needs a forward force => theta > 0 for psi = 0 (R e3 tilts towards +x,
    i.e. the nose pitches down in the usual sense); accelerating along +y (left) needs roll phi < 0."""
    _, phi, th, _ = flatness_inverse_kinematics(np.zeros(3), np.zeros(3), [2.0, 0, 0], 0.0)
    assert th > 0 and abs(phi) < 1e-12
    _, phi, th, _ = flatness_inverse_kinematics(np.zeros(3), np.zeros(3), [0, 2.0, 0], 0.0)
    assert phi < 0 and abs(th) < 1e-12
    # same physical acceleration (+x world) with the vehicle yawed 90 deg: world +x is now the
    # body's RIGHT side; positive roll (about +x_B) lifts the left side and tilts z_B towards -y_B
    # (right), so phi > 0 and no pitch is needed.
    _, phi, th, _ = flatness_inverse_kinematics(np.zeros(3), np.zeros(3), [2.0, 0, 0], np.pi / 2)
    assert phi > 0 and abs(th) < 1e-12


# ------------------------------------------------------------------- allocation
def test_allocation_matrix_equals_rotor_geometry():
    """u = sum_i [f_i, y_i f_i, -x_i f_i, -sigma_i k f_i] with f_i = k_t w_i^2."""
    P = QuadcopterParams()
    B = control_allocation_matrix(P.arm_length, P.k_thrust, P.k_drag, P.config)
    pos = get_rotor_positions_body(P.arm_length, P.config)
    sigma = -np.sign(B[3])                      # +1 = CCW seen from above
    assert np.array_equal(sigma, [1, -1, 1, -1])
    k = P.k_drag / P.k_thrust
    M_expected = np.vstack([np.ones(4), pos[:, 1], -pos[:, 0], -sigma * k])
    assert np.allclose(B / P.k_thrust, M_expected, atol=1e-12)
    assert np.allclose(RotorAllocator(P).M, M_expected, atol=1e-12)
    assert np.allclose(QuadcopterDynamics(P).spin_dirs, sigma)


def test_allocation_roundtrip_and_symmetric_hover_split():
    P = QuadcopterParams()
    A = RotorAllocator(P)
    u = np.array([P.mass * P.gravity, 0.0, 0.0, 0.0])
    f, u_ach, sat = A.allocate(u)
    assert not sat and np.allclose(f, P.mass * P.gravity / 4.0) and np.allclose(u_ach, u)
    w_hover = np.sqrt(f / P.k_thrust)
    assert np.allclose(w_hover, QuadcopterDynamics(P).rotor_speeds)     # actuator state starts at hover
    # general wrench inside the feasible set round-trips: u = M f
    f_rand = RNG.uniform(1.0, 6.0, 4)
    assert np.allclose(A.allocate(A.M @ f_rand)[0], f_rand)
