"""
Run the Cartesian shape trajectories on the MuJoCo model of the SO-101.

The joint plan from planner.py is streamed at the control rate (50 Hz, zero-order hold)
into the model's position actuators - the same thing the hardware script sends to the
real servos. The actual tool point is recorded from MuJoCo and compared with the
desired path.

    python sim/run_shapes_mujoco.py                       # all shapes, vertical plane
    python sim/run_shapes_mujoco.py --shape circle --plane horizontal
    python sim/run_shapes_mujoco.py --shape square --viewer   # watch it live
"""
import os
import sys
import time
import argparse

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

import numpy as np
import mujoco
from trajectory import make_shape, SHAPES, PLANES
from planner import plan_shape, Q_REST
from forward_kinematics import T_BASE_0

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
SCENE = os.path.join(ROOT, "model_files", "scene.xml")
OUT = os.path.join(ROOT, "results")


class Sim:
    def __init__(self, scene=SCENE):
        self.m = mujoco.MjModel.from_xml_path(scene)
        self.d = mujoco.MjData(self.m)
        self.qadr = [self.m.joint(n).qposadr[0] for n in JOINTS]
        self.act = [self.m.actuator(n).id for n in JOINTS]
        self.grip = self.m.actuator("gripper").id

    def reset(self, q):
        mujoco.mj_resetData(self.m, self.d)
        for a, qi in zip(self.qadr, q):
            self.d.qpos[a] = qi
        self.command(q)
        mujoco.mj_forward(self.m, self.d)

    def command(self, q):
        for a, qi in zip(self.act, q):
            self.d.ctrl[a] = qi
        self.d.ctrl[self.grip] = 0.0

    def q(self):
        return np.array([self.d.qpos[a] for a in self.qadr])

    def tool_point(self):
        """Tool centre point in frame {0}: gripper site projected onto the wrist-roll axis."""
        j = self.m.joint("wrist_roll").id
        a, u = self.d.xanchor[j], self.d.xaxis[j]
        s = self.d.site_xpos[self.m.site("gripperframe").id]
        return a + np.dot(s - a, u) * u - T_BASE_0[:3, 3]


def run(plan, sim, viewer=None):
    """Stream the plan into the simulator. Returns measured joints and tool points per tick."""
    n_sub = int(round(plan["dt"] / sim.m.opt.timestep))
    sim.reset(plan["q"][0])
    Qm, Pm = [], []
    for k, q_cmd in enumerate(plan["q"]):
        t0 = time.time()
        sim.command(q_cmd)
        for _ in range(n_sub):
            mujoco.mj_step(sim.m, sim.d)
        Qm.append(sim.q()); Pm.append(sim.tool_point())
        if viewer is not None:
            if not viewer.is_running():
                break
            viewer.sync()
            time.sleep(max(0.0, plan["dt"] - (time.time() - t0)))
    return np.array(Qm), np.array(Pm)


def evaluate(plan, Qm, Pm):
    sh = plan["phase"] == "shape"
    e = np.linalg.norm(Pm[sh] - plan["p_des"][sh], axis=1) * 1000
    eq = np.rad2deg(np.abs(Qm[sh] - plan["q"][sh])).max(0)
    return dict(rms=np.sqrt(np.mean(e**2)), max=e.max(), joint_lag=eq)


def plot(plan, Pm, plane_name, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sh = plan["phase"] == "shape"
    if plane_name == "horizontal":            # top view: x forward, y left
        to2d, lab = (lambda P: np.c_[-P[:, 1], P[:, 0]] * 1000), ("-y (robot's right) [mm]", "x (forward) [mm]")
    else:                                     # front view of the vertical plane
        to2d, lab = (lambda P: np.c_[-P[:, 1], P[:, 2]] * 1000), ("-y (robot's right) [mm]", "z (up) [mm]")
    D, A = to2d(plan["p_des"][sh]), to2d(Pm[sh])
    e = np.linalg.norm(Pm[sh] - plan["p_des"][sh], axis=1) * 1000
    t = plan["t"][sh] - plan["t"][sh][0]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4), gridspec_kw=dict(width_ratios=[1, 1.4]))
    a1.plot(D[:, 0], D[:, 1], "--", color="#191919", lw=1.3, label="Desired")
    a1.plot(A[:, 0], A[:, 1], color="#257de0", lw=2, label="Simulated")
    title = f"{plan['name']} ({plane_name} plane)" if plan["name"] != "waypoints" else "waypoints (3D path, projected)"
    a1.set(aspect="equal", xlabel=lab[0], ylabel=lab[1], title=title)
    a1.legend(frameon=False, fontsize=8)
    a2.plot(t, e, color="#f47230", lw=1.8)
    a2.set(xlabel="Time in shape [s]", ylabel="Tool position error [mm]",
           title=f"Tracking error: RMS {np.sqrt(np.mean(e**2)):.2f} mm, max {e.max():.2f} mm")
    for a in (a1, a2):
        a.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--shape", choices=SHAPES + ["all"], default="all")
    ap.add_argument("--plane", choices=PLANES, default="vertical")
    ap.add_argument("--segment-time", type=float, default=3.0, help="seconds per straight edge")
    ap.add_argument("--circle-time", type=float, default=12.0, help="seconds for the circle")
    ap.add_argument("--viewer", action="store_true", help="show the MuJoCo viewer (real time)")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    sim = Sim()
    shapes = SHAPES if args.shape == "all" else [args.shape]
    viewer = None
    if args.viewer:
        import mujoco.viewer
        viewer = mujoco.viewer.launch_passive(sim.m, sim.d)
    print(f"{'shape':10s} {'duration':>9s} {'RMS err':>9s} {'max err':>9s}   max joint lag [deg]")
    for s in shapes:
        plan = plan_shape(make_shape(s, plane=args.plane, segment_time=args.segment_time,
                                     circle_time=args.circle_time), Q_REST, name=s)
        Qm, Pm = run(plan, sim, viewer)
        r = evaluate(plan, Qm, Pm)
        print(f"{s:10s} {plan['t'][-1]:8.1f}s {r['rms']:8.2f}mm {r['max']:8.2f}mm   {r['joint_lag'].round(2)}")
        plot(plan, Pm, args.plane, os.path.join(OUT, f"sim_{s}_{args.plane}.png"))
    if viewer is not None:
        viewer.close()
    print(f"plots saved in {OUT}")
