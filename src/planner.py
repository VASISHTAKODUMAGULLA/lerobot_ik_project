"""
Turn a Cartesian trajectory into a safe joint trajectory for the SO-101.

  1. IK at every sample (control rate), warm-started from the previous solution, so the
     arm stays in the same configuration and moves continuously along the path.
  2. Safety checks on the whole plan BEFORE anything moves:
       - IK converged at every sample (position error < IK_TOL)
       - joint limits kept with a margin
       - tool point and wrist above the table (minimum height)
       - joint step per control tick below a limit (no jumps)
  3. A smooth joint-space approach from the current pose to the start of the shape,
     and back to the rest pose at the end.

All joint values are LeRobot/MuJoCo joint readings q in RADIANS (5 arm joints).
"""
import numpy as np

from forward_kinematics import forward_kinematics, JOINT_LIMITS, DH_PARAMS, dh_matrix, joint_to_dh
from jacobian import geometric_jacobian

Q_MIN, Q_MAX = JOINT_LIMITS[:, 0], JOINT_LIMITS[:, 1]
LIMIT_MARGIN = np.deg2rad(5.0)        # stay 5 deg away from the joint limits
Z_MIN_TOOL = 0.02                     # tool point at least 2 cm above the table [m]
                                      # (the "table" plane draws at 3 cm: 1 cm margin for sag)
Z_MIN_WRIST = 0.06                    # wrist joint at least 6 cm above the base plate [m]
IK_TOL = 5e-5                         # 0.05 mm (a looser tolerance makes the commands jitter)
MAX_JOINT_SPEED = np.deg2rad(60.0)    # rad/s, checked per control tick

# Rest pose: arm folded, close to the LeRobot "rest" position [rad]
Q_REST = np.deg2rad([0.0, -100.0, 90.0, 65.0, 0.0])
# Ready pose: a comfortable pose in front of the robot, used as IK seed
Q_READY = np.deg2rad([0.0, -30.0, 40.0, 55.0, 0.0])


class PlanError(RuntimeError):
    pass


def quintic(tau):
    """Quintic time scaling s(tau), tau in [0, 1]."""
    tau = np.clip(tau, 0.0, 1.0)
    return 10 * tau**3 - 15 * tau**4 + 6 * tau**5


def ik_solve(target, q_seed, damping=0.01, max_iter=200, tol=IK_TOL,
             max_task_step=0.02, max_joint_step=0.15):
    """Damped-least-squares position IK (same method as inverse_kinematics.py), with
    step limits, joint-limit clamping (with margin) and a success flag."""
    lo, hi = Q_MIN + LIMIT_MARGIN, Q_MAX - LIMIT_MARGIN
    q = np.clip(np.asarray(q_seed, float), lo, hi)
    best_q, best_err = q.copy(), np.inf
    for _ in range(max_iter):
        e = target - forward_kinematics(q)[:3, 3]
        err = np.linalg.norm(e)
        if err < best_err:
            best_q, best_err = q.copy(), err
        if err < tol:
            break
        if err > max_task_step:
            e = e * (max_task_step / err)
        J = geometric_jacobian(q)[:3, :]
        dq = J.T @ np.linalg.solve(J @ J.T + damping**2 * np.eye(3), e)
        m = np.abs(dq).max()
        if m > max_joint_step:
            dq *= max_joint_step / m
        q = np.clip(q + dq, lo, hi)
    return best_q, best_err, best_err < tol


def joint_positions(q):
    """Origins of the DH frames {0}..{6} (for the height check)."""
    T = np.eye(4)
    pts = [T[:3, 3].copy()]
    for (d, a, al), th in zip(DH_PARAMS, joint_to_dh(q)):
        T = T @ dh_matrix(a, al, d, th)
        pts.append(T[:3, 3].copy())
    return np.array(pts)


def check_pose(q, label=""):
    problems = []
    if np.any(q < Q_MIN + LIMIT_MARGIN - 1e-6) or np.any(q > Q_MAX - LIMIT_MARGIN + 1e-6):
        problems.append("joint limit")
    pts = joint_positions(q)
    if pts[-1, 2] < Z_MIN_TOOL:
        problems.append(f"tool too low ({pts[-1, 2]*1000:.0f} mm)")
    if pts[3, 2] < Z_MIN_WRIST:
        problems.append(f"wrist too low ({pts[3, 2]*1000:.0f} mm)")
    return problems


def solve_path(t, p, q_seed):
    """IK for every Cartesian sample, warm-started. Raises PlanError if anything is unsafe."""
    q_traj = np.zeros((len(t), 5))
    q_prev, _, ok = ik_solve(p[0], q_seed, max_iter=500)
    if not ok:
        raise PlanError(f"start point {np.round(p[0]*1000,1)} mm is not reachable")
    dt = t[1] - t[0]
    for k, pk in enumerate(p):
        q, err, ok = ik_solve(pk, q_prev)
        if not ok:
            raise PlanError(f"IK failed at t = {t[k]:.2f} s, point {np.round(pk*1000,1)} mm "
                            f"(error {err*1000:.2f} mm)")
        probs = check_pose(q)
        if probs:
            raise PlanError(f"unsafe pose at t = {t[k]:.2f} s: {', '.join(probs)}")
        if k and np.abs(q - q_prev).max() > MAX_JOINT_SPEED * dt:
            raise PlanError(f"joint jump at t = {t[k]:.2f} s "
                            f"({np.rad2deg(np.abs(q - q_prev).max()):.1f} deg in one tick)")
        q_traj[k] = q
        q_prev = q
    return q_traj


def joint_move(q_from, q_to, dt, max_speed=np.deg2rad(30.0)):
    """Smooth quintic joint-space move (used for approach and retreat)."""
    q_from, q_to = np.asarray(q_from, float), np.asarray(q_to, float)
    T = max(1.875 * np.abs(q_to - q_from).max() / max_speed, 1.0)
    n = int(np.ceil(T / dt)) + 1
    s = quintic(np.linspace(0, 1, n))
    return q_from + s[:, None] * (q_to - q_from)


def plan_shape(traj, q_current, dt=0.02, dwell=0.5, name="shape"):
    """Full plan: approach -> dwell -> shape -> dwell -> retreat to the ready pose.
    traj = (traj_fn, duration) from trajectory.make_shape (traj_fn(t) -> (position, velocity)).
    Returns dict with time, joint trajectory, desired tool path (NaN outside the shape)
    and phase labels."""
    traj_fn, duration = traj
    t = np.arange(int(np.ceil(duration / dt)) + 1) * dt
    p = np.array([traj_fn(tk)[0] for tk in t])
    q_shape = solve_path(t, p, q_seed=Q_READY)
    approach = joint_move(q_current, q_shape[0], dt)
    for q in approach:                                   # the approach must be safe too
        if np.any(q < Q_MIN) or np.any(q > Q_MAX):
            raise PlanError("approach leaves the joint limits")
    nd = int(dwell / dt)
    retreat = joint_move(q_shape[-1], Q_READY, dt)
    Q = np.vstack([approach, np.repeat(q_shape[:1], nd, 0), q_shape,
                   np.repeat(q_shape[-1:], nd, 0), retreat])
    P = np.full((len(Q), 3), np.nan)
    i0 = len(approach) + nd
    P[i0:i0 + len(p)] = p
    phase = np.array(["approach"] * len(approach) + ["dwell"] * nd + ["shape"] * len(p)
                     + ["dwell"] * nd + ["retreat"] * len(retreat))
    return dict(t=np.arange(len(Q)) * dt, q=Q, p_des=P, phase=phase, dt=dt, name=name)
