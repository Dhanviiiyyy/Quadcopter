"""
Kinematics of the 6-DOF quadcopter (pure NumPy).

Forward kinematics: Z-Y-X Euler rotations R = Rz(psi) Ry(theta) Rx(phi) in SO(3),
homogeneous transforms in SE(3) and rotor positions in the world frame.
Velocity kinematics: omega = W(eta) eta_dot, its inverse, the 6x6 Jacobian and the
gimbal-lock check (det W = cos(theta), singular at theta = +/-90 deg).
Inverse kinematics: the differential-flatness map from (a_d, psi_d) to thrust and
attitude, and the rotor allocation u = B w^2 with its inverse.

See docs/HOVERWISE_MATHEMATICAL_MODEL.pdf, sections "Forward kinematics",
"Velocity kinematics and Jacobians" and "Differential flatness and desired attitude".
"""

import numpy as np


def rot_x(phi: float) -> np.ndarray:
    """Elementary rotation matrix around X-axis (Roll)."""
    c, s = np.cos(phi), np.sin(phi)
    return np.array([
        [1.0, 0.0, 0.0],
        [0.0, c, -s],
        [0.0, s, c]
    ], dtype=np.float64)


def rot_y(theta: float) -> np.ndarray:
    """Elementary rotation matrix around Y-axis (Pitch)."""
    c, s = np.cos(theta), np.sin(theta)
    return np.array([
        [c, 0.0, s],
        [0.0, 1.0, 0.0],
        [-s, 0.0, c]
    ], dtype=np.float64)


def rot_z(psi: float) -> np.ndarray:
    """Elementary rotation matrix around Z-axis (Yaw)."""
    c, s = np.cos(psi), np.sin(psi)
    return np.array([
        [c, -s, 0.0],
        [s, c, 0.0],
        [0.0, 0.0, 1.0]
    ], dtype=np.float64)


def euler_to_rot_matrix(phi: float, theta: float, psi: float) -> np.ndarray:
    """
    Rotation R_B^I (body {B} -> inertial {I}), Z-Y-X Tait-Bryan sequence:
        R = R_z(psi) R_y(theta) R_x(phi)
    """
    c_p, s_p = np.cos(phi), np.sin(phi)
    c_t, s_t = np.cos(theta), np.sin(theta)
    c_y, s_y = np.cos(psi), np.sin(psi)

    R = np.array([
        [c_y * c_t, c_y * s_t * s_p - s_y * c_p, c_y * s_t * c_p + s_y * s_p],
        [s_y * c_t, s_y * s_t * s_p + c_y * c_p, s_y * s_t * c_p - c_y * s_p],
        [-s_t,      c_t * s_p,                   c_t * c_p]
    ], dtype=np.float64)
    return R


def rot_matrix_to_euler(R: np.ndarray) -> np.ndarray:
    """
    Z-Y-X Euler angles [phi, theta, psi] (roll, pitch, yaw) of R.
    Handles gimbal lock when cos(theta) is near zero.
    """
    sin_theta = -np.clip(R[2, 0], -1.0, 1.0)
    theta = np.arcsin(sin_theta)

    cos_theta = np.cos(theta)
    if np.abs(cos_theta) > 1e-6:
        phi = np.arctan2(R[2, 1], R[2, 2])
        psi = np.arctan2(R[1, 0], R[0, 0])
    else:
        # gimbal lock: only psi -/+ phi is defined, so fix phi = 0
        phi = 0.0
        psi = np.arctan2(-R[0, 1], R[1, 1])

    return np.array([phi, theta, psi], dtype=np.float64)


def homogeneous_transform(R: np.ndarray, p: np.ndarray) -> np.ndarray:
    """
    4x4 homogeneous transform in SE(3):
        T = [[R, p],
             [0, 1]]
    """
    T = np.eye(4, dtype=np.float64)
    T[0:3, 0:3] = R
    T[0:3, 3] = p.flatten()
    return T


def get_rotor_positions_body(arm_length: float = 0.225, config: str = 'x') -> np.ndarray:
    """
    Rotor positions in the body frame {B}.

    Args:
        arm_length: Distance d from CoM to rotor center (meters).
        config: 'x' (X-configuration) or '+' (Plus-configuration).
    Returns:
        4x3 array where row i corresponds to rotor i+1 position [x, y, z].
    """
    d = arm_length
    if config.lower() == 'x':
        # Rotor 1: Front-Right (+x, -y), Rotor 2: Rear-Right (-x, -y)
        # Rotor 3: Rear-Left (-x, +y),  Rotor 4: Front-Left (+x, +y)
        d_diag = d / np.sqrt(2.0)
        return np.array([
            [ d_diag, -d_diag, 0.0],
            [-d_diag, -d_diag, 0.0],
            [-d_diag,  d_diag, 0.0],
            [ d_diag,  d_diag, 0.0]
        ], dtype=np.float64)
    elif config.lower() == '+':
        # Rotor 1: Front (+x), Rotor 2: Right (+y)
        # Rotor 3: Rear (-x),  Rotor 4: Left (-y)
        return np.array([
            [ d,  0.0, 0.0],
            [0.0,  d,  0.0],
            [-d,  0.0, 0.0],
            [0.0, -d,  0.0]
        ], dtype=np.float64)
    else:
        raise ValueError(f"Unknown quadcopter configuration: {config}")


def forward_kinematics_rotors(p_I: np.ndarray, R_B_I: np.ndarray, arm_length: float = 0.225, config: str = 'x') -> np.ndarray:
    """
    Rotor positions in the inertial frame {I}, returned as 4x3:
        p_rotor_i^I = p_I + R_B_I r_rotor_i^B
    """
    r_body = get_rotor_positions_body(arm_length, config)
    p_I = p_I.reshape(3, 1)
    # 3x4, one column per rotor
    r_inertial = p_I + R_B_I @ r_body.T
    return r_inertial.T


def attitude_jacobian_w(phi: float, theta: float) -> np.ndarray:
    """
    Attitude Jacobian W(eta): Euler rates -> body angular velocity [p, q, r]:
        omega^B = W(eta) eta_dot
    """
    c_p, s_p = np.cos(phi), np.sin(phi)
    c_t, s_t = np.cos(theta), np.sin(theta)

    W = np.array([
        [1.0,  0.0, -s_t],
        [0.0,  c_p,  s_p * c_t],
        [0.0, -s_p,  c_p * c_t]
    ], dtype=np.float64)
    return W


def attitude_jacobian_w_inv(phi: float, theta: float) -> np.ndarray:
    """
    Inverse attitude Jacobian:
        eta_dot = W(eta)^{-1} omega^B
    det W = cos(theta), singular at theta = +/- pi/2; |cos(theta)| is floored at 1e-4
    so the result stays finite near gimbal lock.
    """
    c_p, s_p = np.cos(phi), np.sin(phi)
    c_t, s_t = np.cos(theta), np.sin(theta)

    if np.abs(c_t) < 1e-4:
        c_t = np.sign(c_t) * 1e-4 if c_t != 0.0 else 1e-4

    t_t = s_t / c_t
    sec_t = 1.0 / c_t

    W_inv = np.array([
        [1.0, s_p * t_t,   c_p * t_t],
        [0.0, c_p,        -s_p],
        [0.0, s_p * sec_t, c_p * sec_t]
    ], dtype=np.float64)
    return W_inv


def full_velocity_jacobian(R_B_I: np.ndarray, phi: float, theta: float) -> np.ndarray:
    """
    6x6 velocity Jacobian from the body twist V^B = [v^B, omega^B] to the
    generalised rates q_dot = [p_dot_I, eta_dot]:
        q_dot = J(q) V^B,    J(q) = block_diag(R_B_I, W(eta)^{-1})
    """
    J = np.zeros((6, 6), dtype=np.float64)
    J[0:3, 0:3] = R_B_I
    J[3:6, 3:6] = attitude_jacobian_w_inv(phi, theta)
    return J


def check_kinematic_singularity(theta: float, threshold: float = 0.05) -> tuple[bool, float]:
    """
    Gimbal-lock check.

    Returns:
        (is_singular, manipulability_measure w = |det(W_eta)| = |cos(theta)|)
    """
    manipulability = float(np.abs(np.cos(theta)))
    is_singular = manipulability < threshold
    return is_singular, manipulability


def tilt_from_force(F: np.ndarray, psi: float) -> tuple[float, float, np.ndarray]:
    """
    Exact roll/pitch (Z-Y-X convention) that point the body z-axis along the force F.

    For R = R_z(psi) R_y(theta) R_x(phi) the body z-axis in the world frame satisfies
        R_z(psi)^T z_B = [cos(phi) sin(theta), -sin(phi), cos(phi) cos(theta)]^T.
    Setting z_B = F / ||F|| and f' = R_z(psi)^T F gives
        theta = atan2(f'_1, f'_3),   phi = atan2(-f'_2, sqrt(f'_1^2 + f'_3^2)).
    Shared by the flatness map below and the feedback controllers
    (hoverwise/control/controllers.py, BaseController._tilt_from_force).

    Returns (phi, theta, f') with f' = R_z(psi)^T F.
    """
    c, s = np.cos(psi), np.sin(psi)
    f1 = c * F[0] + s * F[1]
    f2 = -s * F[0] + c * F[1]
    f3 = F[2]
    theta = np.arctan2(f1, f3)
    phi = np.arctan2(-f2, np.hypot(f1, f3))
    return float(phi), float(theta), np.array([f1, f2, f3])


def flatness_inverse_kinematics(
    pos_des: np.ndarray,
    vel_des: np.ndarray,
    acc_des: np.ndarray,
    yaw_des: float,
    mass: float = 1.0,
    gravity: float = 9.81,
    drag_coeff=0.0
) -> tuple[float, float, float, np.ndarray]:
    """
    Differential-flatness inverse kinematics (Z-Y-X Euler convention).

    Flat outputs sigma = [x, y, z, psi]. Gives the collective thrust U_1 and the
    desired attitude from the translational reference and yaw psi_d
    (z up, gravity -g e3, linear drag F_D = -D v):
        F = m (a_d + g e3) + D v_d          (D: scalar or length-3 `drag_coeff`)
        U_1 = ||F||,    z_B = F / ||F||
        (phi_d, theta_d) = tilt_from_force(F, psi_d)
        R_d = R_z(psi_d) R_y(theta_d) R_x(phi_d) = [x_B  y_B  z_B]

    The Z-Y-X yaw of R_d is exactly psi_d and R_d e3 = F / ||F||.

    Returns:
        (U_1, phi_des, theta_des, R_des)
    """
    vel_des = np.asarray(vel_des, dtype=np.float64).flatten()
    acc_des = np.asarray(acc_des, dtype=np.float64).flatten()

    g_vec = np.array([0.0, 0.0, gravity], dtype=np.float64)
    D = np.broadcast_to(np.asarray(drag_coeff, dtype=np.float64), (3,))
    F = mass * (acc_des + g_vec) + D * vel_des

    thrust_mag = float(np.linalg.norm(F))
    if thrust_mag < 1e-4:                      # free fall: no thrust direction defined
        thrust_mag = mass * gravity
        F = np.array([0.0, 0.0, thrust_mag])

    phi_des, theta_des, _ = tilt_from_force(F, yaw_des)
    R_des = euler_to_rot_matrix(phi_des, theta_des, yaw_des)
    return thrust_mag, phi_des, theta_des, R_des


def control_allocation_matrix(arm_length: float = 0.225, k_t: float = 2.98e-5, k_d: float = 1.14e-6, config: str = 'x') -> np.ndarray:
    """
    4x4 allocation matrix B from squared rotor speeds to the virtual wrench:
        u = [U1, tau_phi, tau_theta, tau_psi]^T = B [w1^2, w2^2, w3^2, w4^2]^T

    For 'x' configuration (rotor i at body position (x_i, y_i, 0), thrust f_i = k_t w_i^2
    along +z_B, so tau = sum r_i x f_i e3 = [sum y_i f_i, -sum x_i f_i, .]):
        U1 = k_t * (w1^2 + w2^2 + w3^2 + w4^2)
        tau_phi   = (d/sqrt(2)) * k_t * (-w1^2 - w2^2 + w3^2 + w4^2)     (= sum y_i f_i)
        tau_theta = (d/sqrt(2)) * k_t * (-w1^2 + w2^2 + w3^2 - w4^2)     (= -sum x_i f_i)
        tau_psi   = k_d * (-w1^2 + w2^2 - w3^2 + w4^2)                   (= -k_d sum sigma_i w_i^2)
    """
    d = arm_length
    if config.lower() == 'x':
        c = d / np.sqrt(2.0)
        B = np.array([
            [ k_t,      k_t,      k_t,      k_t     ],
            [-c * k_t, -c * k_t,  c * k_t,  c * k_t ],
            [-c * k_t,  c * k_t,  c * k_t, -c * k_t ],
            [-k_d,      k_d,     -k_d,      k_d     ]
        ], dtype=np.float64)
    elif config.lower() == '+':
        B = np.array([
            [ k_t,      k_t,      k_t,      k_t     ],
            [ 0.0,     -d * k_t,  0.0,      d * k_t ],
            [-d * k_t,  0.0,      d * k_t,  0.0     ],
            [-k_d,      k_d,     -k_d,      k_d     ]
        ], dtype=np.float64)
    else:
        raise ValueError(f"Unknown config: {config}")
    return B


def inverse_control_allocation(u_virtual: np.ndarray, B: np.ndarray, min_rotor_speed: float = 0.0, max_rotor_speed: float = 1200.0) -> np.ndarray:
    """
    Rotor speeds from the virtual wrench (pseudo-inverse if B is singular):
        w_sq = B^{-1} u_virtual
        w_i = sqrt(max(0, w_sq_i)) clamped to [min_rotor_speed, max_rotor_speed]
    """
    try:
        w_sq = np.linalg.solve(B, u_virtual)
    except np.linalg.LinAlgError:
        w_sq = np.linalg.pinv(B) @ u_virtual

    w_sq_clipped = np.clip(w_sq, 0.0, max_rotor_speed**2)
    w_rotors = np.sqrt(w_sq_clipped)
    return np.clip(w_rotors, min_rotor_speed, max_rotor_speed)
