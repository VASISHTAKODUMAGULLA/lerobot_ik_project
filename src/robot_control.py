import time
import numpy as np

from forward_kinematics import forward_kinematics
from inverse_kinematics import inverse_kinematics


def get_tcp_position(q):
    """Return the TCP XYZ position calculated from joint configuration q"""
    transform = np.asarray(forward_kinematics(np.asarray(q, dtype=float)),
                           dtype=float)

    if transform.shape == (4, 4):
        return transform[:3, 3].copy()

    flat = transform.reshape(-1)
    if flat.size < 3:
        raise ValueError(
            "forward_kinematics(q) must return a 4x4 transform "
            "or at least three position values."
        )
    return flat[:3].copy()


def cartesian_control_step(desired_position, q_actual, kp=1.0, max_cartesian_step=0.01,):

    desired_position = np.asarray(desired_position, dtype=float).reshape(3)
    q_actual = np.asarray(q_actual, dtype=float).copy()

    if not 0.0 < kp <= 1.0:
        raise ValueError("kp must be greater than 0 and no greater than 1.")

    actual_position = get_tcp_position(q_actual)
    position_error = desired_position - actual_position

    correction = kp * position_error

    if max_cartesian_step is not None:
        max_cartesian_step = float(max_cartesian_step)
        if max_cartesian_step <= 0.0:
            raise ValueError("max_cartesian_step must be positive or None.")

        correction_norm = np.linalg.norm(correction)
        if correction_norm > max_cartesian_step:
            correction *= max_cartesian_step / correction_norm

    commanded_position = actual_position + correction
    q_command = np.asarray(
        inverse_kinematics(commanded_position, q_actual), dtype=float
    ).reshape(-1)

    if q_command.size != q_actual.size:
        raise ValueError(
            "inverse_kinematics returned a different number of joints "
            "than the supplied q_actual."
        )

    return q_command, actual_position, position_error, commanded_position


def follow_trajectory(
    traj_fn,
    duration,
    q_start,
    dt=0.02,
    get_joint_positions=None,
    kp=1.0,
    max_cartesian_step=0.01,
):
    if dt <= 0:
        raise ValueError("dt must be positive.")
    if duration < 0:
        raise ValueError("duration cannot be negative.")

    q_command_previous = np.asarray(q_start, dtype=float).copy()
    number_of_steps = int(np.floor(duration / dt)) + 1

    for step in range(number_of_steps):
        t = min(step * dt, duration)
        desired_position, _desired_velocity = traj_fn(t)
        desired_position = np.asarray(desired_position, dtype=float).reshape(3)

        if get_joint_positions is None:
            q_actual = q_command_previous.copy()
        else:
            q_actual = np.asarray(get_joint_positions(), dtype=float).copy()

        q_command, actual_position, position_error, _ = (
            cartesian_control_step(
                desired_position,
                q_actual,
                kp=kp,
                max_cartesian_step=max_cartesian_step,
            )
        )

        q_command_previous = q_command.copy()

        yield (
            t,
            desired_position,
            q_command,
            actual_position,
            position_error,
        )


def run_hardware_trajectory(
    traj_fn,
    duration,
    get_joint_positions,
    send_joint_positions,
    q_start,
    dt=0.02,
    kp=1.0,
    max_cartesian_step=0.01,
    sleep=True,):

    results = []

    for t, p_des, q_cmd, p_actual, error in follow_trajectory(
        traj_fn=traj_fn,
        duration=duration,
        q_start=q_start,
        dt=dt,
        get_joint_positions=get_joint_positions,
        kp=kp,
        max_cartesian_step=max_cartesian_step,
    ):
        send_joint_positions(q_cmd)
        results.append((t, p_des.copy(), q_cmd.copy(),
                        p_actual.copy(), error.copy()))

        if sleep:
            time.sleep(dt)

    return results