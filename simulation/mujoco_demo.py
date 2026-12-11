import os
import sys
import argparse
import time

import numpy as np

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC_PATH = os.path.join(PROJECT_ROOT, "src")

if SRC_PATH not in sys.path:
    sys.path.insert(0, SRC_PATH)

from forward_kinematics import forward_kinematics
from robot_control import follow_trajectory
from trajectory import make_circle, make_rectangle, make_square, make_triangle

import mujoco


MODEL_PATH = os.path.join(PROJECT_ROOT, "model_files", "scene.xml")
TCP_SITE = "gripperframe"
ARM_JOINTS = 5
INITIAL_Q = np.array([0.0, -0.6, 0.3, 1.5, 0.0])


def make_trajectory(args):
    """Create trajectory and duration based on command-line arguments args"""
    center = [args.center_x, args.center_y]

    if args.shape == "square":
        return make_square(center, args.size, args.z, args.segment_time, args.dwell)
    if args.shape == "rectangle":
        return make_rectangle(
            center, args.size, args.size * args.aspect,
            args.z, args.segment_time, args.dwell
        )
    if args.shape == "triangle":
        return make_triangle(center, args.size, args.z, args.segment_time, args.dwell)

    return make_circle(center, args.size / 2, args.z, args.duration)


def get_tcp_position(q):
    transform = np.asarray(forward_kinematics(q), dtype=float)

    if transform.shape == (4, 4):
        return transform[:3, 3]

    return transform.reshape(-1)[:3]


def run_simulation(model, data, trajectory, duration, dt, sim_viewer=None):
    # convert site name to site ID
    site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, TCP_SITE)

    # set robot to initial joint configuration
    q = INITIAL_Q.copy()
    data.qpos[:ARM_JOINTS] = q
    data.ctrl[:ARM_JOINTS] = q
    mujoco.mj_forward(model, data)

    # step the simulation for a short time to allow the robot to settle
    for _ in range(int(1 / model.opt.timestep)):
        mujoco.mj_step(model, data)

    # record time, desired positions, and actual measured MUJOCO positions into lists
    times = []
    desired_positions = []
    actual_positions = []

    # control time dt into number of simulation steps
    # each joint command is sent for this many simulation steps
    steps_per_control = max(
        1, round(dt / model.opt.timestep)
    )

    control_steps = follow_trajectory(
        traj_fn=trajectory,
        duration=duration,
        q_start=INITIAL_Q,
        dt=dt,
        get_joint_positions=lambda: data.qpos[:ARM_JOINTS].copy(),
        kp=1.0,     # gain for cartesian control step
        max_cartesian_step=0.01,)

    #iterate through follow trajectory results
    for t, desired_position, q_command, _, _ in control_steps:
        # set the joint command in the MuJoCo data structure
        data.ctrl[:ARM_JOINTS] = q_command

        for _ in range(steps_per_control):
            mujoco.mj_step(model, data)

        #reciord time, desired position, and actual measured MuJoCo position
        times.append(t)
        desired_positions.append(desired_position)
        actual_positions.append(data.site_xpos[site_id].copy())

        if sim_viewer is not None:
            sim_viewer.sync()
            time.sleep(dt)

    return (
        np.asarray(times),
        np.asarray(desired_positions),
        np.asarray(actual_positions),
    )


"""
helper function to parse command-line arguments
main function to run the simulation with the specified parameters
"""

def parse_arguments():
    """ process command-line arguments into a namespace object"""
    parser = argparse.ArgumentParser()

    parser.add_argument("--shape", type=str, default="square",
                        choices=["square", "rectangle", "triangle", "circle"])

    parser.add_argument("--size", type=float, default=0.06)
    parser.add_argument("--aspect", type=float, default=0.6)
    parser.add_argument("--center-x", type=float, default=0.22)
    parser.add_argument("--center-y", type=float, default=0.0)
    parser.add_argument("--z", type=float, default=0.05)
    parser.add_argument("--segment-time", type=float, default=2.5)
    parser.add_argument("--dwell", type=float, default=0.3)
    parser.add_argument("--duration", type=float, default=10.0)
    parser.add_argument("--dt", type=float, default=0.02)
    parser.add_argument("--viewer", action="store_true")

    return parser.parse_args()

def main():
    args = parse_arguments()

    model = mujoco.MjModel.from_xml_path(MODEL_PATH)
    data = mujoco.MjData(model)

    trajectory, duration = make_trajectory(args)

    print(f"Trajectory: {args.shape}")
    print(f"Duration: {duration:.2f} seconds")

    if args.viewer:
        from mujoco import viewer

        with viewer.launch_passive(model, data) as sim_viewer:
            run_simulation(
                model, data, trajectory, duration, args.dt, sim_viewer
            )
    else:
        run_simulation(
            model, data, trajectory, duration, args.dt
        )

    print("Simulation completed.")

if __name__ == "__main__":
    main()