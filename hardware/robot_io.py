"""
Robot interface built on the course utilities (so101_utils.py): Feetech motor bus,
calibration from calibration_files/<ROBOT_NAME>.json, joint angles in DEGREES.

Our controller works in RADIANS with joint order
    [shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll];
this module converts in both directions and keeps the gripper where it is.
"""
import os
import sys
import json
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
HERE = os.path.dirname(os.path.abspath(__file__))            # so101_utils.py is in this folder
if HERE not in sys.path:
    sys.path.insert(0, HERE)

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
MIN_RANGE_TICKS = 1000        # a calibrated body joint should span at least ~90 deg (4096 ticks = 360 deg)


def check_calibration(robot_name):
    """Refuse to run with a calibration file that would block a joint."""
    path = os.path.join(ROOT, "calibration_files", f"{robot_name}.json")
    with open(path) as f:
        cal = json.load(f)
    bad = []
    for j in JOINTS:
        span = cal[j]["range_max"] - cal[j]["range_min"]
        if span < MIN_RANGE_TICKS:
            bad.append(f"{j}: range {cal[j]['range_min']}..{cal[j]['range_max']} = {span} ticks "
                       f"({span * 360 / 4096:.1f} deg)")
    if bad:
        raise RuntimeError(
            "Calibration file looks wrong - these joints barely moved during calibration:\n  "
            + "\n  ".join(bad)
            + "\nThe servos are limited to this range, so the joint cannot move. Recalibrate with\n"
              "  lerobot-calibrate --robot.type=so101_follower --robot.port=COM6 --robot.id=" + robot_name
            + "\nmoving EVERY joint through its full range, then copy the new json file into "
              "calibration_files/.")
    return cal


class SO101Bus:
    def __init__(self, port, robot_name, p_gain=16, d_gain=32, dead_zone=None):
        """p_gain/d_gain: the servos' internal position-loop gains (LeRobot uses P=16, D=32;
        the Feetech factory default is P=32). A higher P tracks better under gravity, too high
        makes the arm buzz/oscillate. dead_zone: if given, write CW/CCW_Dead_Zone (ticks) -
        the servo ignores position errors smaller than this, which causes stick-slip on slow
        motions; 0 or 1 makes small motions smoother."""
        self.port, self.robot_name = port, robot_name
        self.p_gain, self.d_gain, self.dead_zone = int(p_gain), int(d_gain), dead_zone
        self.bus = None
        self.gripper = None

    def connect(self):
        check_calibration(self.robot_name)
        from so101_utils import load_calibration                     # course utilities
        from lerobot.motors import Motor, MotorNormMode
        from lerobot.motors.feetech import FeetechMotorsBus, OperatingMode
        cwd = os.getcwd()
        os.chdir(ROOT)                                               # load_calibration uses a relative path
        try:
            calibration = load_calibration(self.robot_name)
        finally:
            os.chdir(cwd)
        deg = MotorNormMode.DEGREES
        self.bus = FeetechMotorsBus(
            port=self.port,
            motors={"shoulder_pan": Motor(1, "sts3215", deg), "shoulder_lift": Motor(2, "sts3215", deg),
                    "elbow_flex": Motor(3, "sts3215", deg), "wrist_flex": Motor(4, "sts3215", deg),
                    "wrist_roll": Motor(5, "sts3215", deg),
                    "gripper": Motor(6, "sts3215", MotorNormMode.RANGE_0_100)},
            calibration=calibration)
        self.bus.connect(True)
        # Same settings as so101_utils.setup_motors(), plus: set the goal to the present
        # position BEFORE torque comes back on, so the arm does not jump to an old goal.
        with self.bus.torque_disabled():
            self.bus.configure_motors()
            for m in self.bus.motors:
                self.bus.write("Operating_Mode", m, OperatingMode.POSITION.value)
                gripper = (m == "gripper")         # keep the gripper on the LeRobot defaults
                self.bus.write("P_Coefficient", m, 16 if gripper else self.p_gain)
                self.bus.write("I_Coefficient", m, 0)
                self.bus.write("D_Coefficient", m, 32 if gripper else self.d_gain)
                if self.dead_zone is not None and not gripper:
                    try:
                        self.bus.write("CW_Dead_Zone", m, int(self.dead_zone))
                        self.bus.write("CCW_Dead_Zone", m, int(self.dead_zone))
                    except Exception as ex:
                        print(f"could not set the dead zone on {m}: {ex}")
            present = self.bus.sync_read("Present_Position")
            self.bus.sync_write("Goal_Position", present)
        self.gripper = present["gripper"]

    def read_q(self):
        pos = self.bus.sync_read("Present_Position")
        return np.deg2rad([pos[j] for j in JOINTS])

    def send_q(self, q):
        goal = {j: float(np.rad2deg(v)) for j, v in zip(JOINTS, q)}
        goal["gripper"] = float(self.gripper)
        self.bus.sync_write("Goal_Position", goal)

    def disconnect(self, release=False):
        """Close the port. By default the motors keep torque so the arm does not drop;
        release=True switches torque off (arm goes limp: only when it rests on the table)."""
        if self.bus is not None:
            self.bus.disconnect(disable_torque=release)


class DryRun:
    """Stands in for the robot: no hardware, follows commands perfectly."""

    def __init__(self, q_start):
        self.q = np.asarray(q_start, float).copy()

    def connect(self):
        pass

    def read_q(self):
        return self.q.copy()

    def send_q(self, q):
        self.q = np.asarray(q, float).copy()

    def disconnect(self, release=False):
        pass
