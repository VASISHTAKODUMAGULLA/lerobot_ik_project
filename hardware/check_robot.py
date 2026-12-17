"""
Step 0 on the real robot: check that the robot's joint readings match our kinematic model.
Run this BEFORE run_shapes_robot.py.

    python hardware/check_robot.py                 # read only (COM6, kittu_lerobot)
    python hardware/check_robot.py --goto zero     # move slowly to q = 0

Read-only mode prints the joint angles and the tool point from our forward kinematics
5 times per second. Move the arm by hand (torque is on, so gently, or use --goto) and check:

  1. q = 0 pose: upper arm almost vertical (~14 deg forward), forearm and gripper
     horizontal, pointing forward. In that pose our FK says the tool point is at
     about x = 352 mm, y = 0, z = 234 mm (frame {0}: on the table under the pan axis).
  2. Signs: increasing shoulder_pan turns the arm to the robot's RIGHT (y gets negative);
     increasing shoulder_lift / elbow_flex / wrist_flex tilts the arm FORWARD / DOWN.
  3. Measure the tool point with a ruler in 2-3 poses and compare with the printed value.
     A few mm is fine; 20+ mm or a wrong direction means calibration or SIGN/OFFSET is wrong.
"""
import os
import sys
import time
import argparse

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
from forward_kinematics import forward_kinematics
from planner import joint_move, Q_READY, Q_REST
from robot_io import SO101Bus

POSES = {"zero": np.zeros(5), "ready": Q_READY, "rest": Q_REST}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="COM6")
    ap.add_argument("--id", default="kittu_lerobot", help="calibration file name in calibration_files/")
    ap.add_argument("--goto", choices=list(POSES), help="move slowly to this pose first")
    args = ap.parse_args()

    robot = SO101Bus(args.port, args.id)
    robot.connect()
    print('connected; joint readings in the robot frame follow')
    try:
        if args.goto:
            q0 = robot.read_q()
            target = POSES[args.goto]
            print(f"Moving slowly from {np.rad2deg(q0).round(1)} to {np.rad2deg(target).round(1)} deg "
                  "- press Ctrl+C to stop")
            for q in joint_move(q0, target, dt=0.02, max_speed=np.deg2rad(15)):
                robot.send_q(q); time.sleep(0.02)
        print("\njoint angles [deg]: pan lift elbow wflex wroll   |  tool point {0} [mm]   (Ctrl+C to quit)")
        while True:
            q = robot.read_q()
            p = forward_kinematics(q)[:3, 3] * 1000
            print(f"\r{np.rad2deg(q).round(1)}  |  x {p[0]:6.1f}  y {p[1]:6.1f}  z {p[2]:6.1f}   ",
                  end="", flush=True)
            time.sleep(0.2)
    except KeyboardInterrupt:
        print("\nstopped")
    finally:
        robot.disconnect()
