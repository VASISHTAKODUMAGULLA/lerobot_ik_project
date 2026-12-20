"""
Visual FK check in MuJoCo: the DH frames computed by src/forward_kinematics.py are drawn
on top of the simulated SO-101. If the model is right, every frame sits on its joint
and the magenta ball sits between the gripper jaws, in every pose.

Live (opens the MuJoCo window, move the sliders in the "Control" panel on the right):
    python tests/view_fk.py /home/nao/lerobot/model_files/scene.xml

Start in a given pose (degrees, 5 arm joints):
    python tests/view_fk.py /home/nao/lerobot/model_files/scene.xml --pose 30 -40 60 -20 45

Save a picture instead of opening a window (for the report):
    python tests/view_fk.py /home/nao/lerobot/model_files/scene.xml --pose 30 -40 60 -20 45 --save fk_check.png
"""
import os
import sys
import time
import argparse

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import numpy as np
import mujoco
from forward_kinematics import (forward_kinematics, joint_to_dh, dh_matrix,
                                DH_PARAMS, T_BASE_0)

JOINT_NAMES = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]


def all_frames(q):
    """Poses of the DH frames {0}..{6} in the MuJoCo world frame."""
    T = T_BASE_0.copy()
    frames = [T.copy()]
    for (d, a, alpha), th in zip(DH_PARAMS, joint_to_dh(q)):
        T = T @ dh_matrix(a, alpha, d, th)
        frames.append(T.copy())
    return frames


def mujoco_tool_point(model, data):
    """Tool centre point according to MuJoCo ('gripperframe' site projected on the roll axis)."""
    j = model.joint("wrist_roll").id
    a, u = data.xanchor[j], data.xaxis[j]
    s = data.site_xpos[model.site("gripperframe").id]
    return a + np.dot(s - a, u) * u


def draw_frames(scn, q):
    """Add arrows (x red, y green, z blue), white link lines and a magenta tool ball."""
    F = all_frames(q)

    def new_geom(gtype):
        g = scn.geoms[scn.ngeom]
        scn.ngeom += 1
        mujoco.mjv_initGeom(g, gtype, np.zeros(3), np.zeros(3), np.eye(3).ravel(),
                            np.ones(4, dtype=np.float32))
        return g

    for i, T in enumerate(F):
        o = T[:3, 3]
        L = 0.05 if i in (0, 6) else 0.038
        for k, rgba in enumerate([(1, .1, .1, 1), (.1, .85, .1, 1), (.15, .45, 1, 1)]):
            g = new_geom(mujoco.mjtGeom.mjGEOM_ARROW)
            mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_ARROW, 0.0045, o, o + L * T[:3, k])
            g.rgba[:] = rgba
        if i > 0:
            g = new_geom(mujoco.mjtGeom.mjGEOM_CAPSULE)
            mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.0025, F[i - 1][:3, 3], o)
            g.rgba[:] = (1, 1, 1, 0.9)
    g = new_geom(mujoco.mjtGeom.mjGEOM_SPHERE)
    g.size[:] = (0.009, 0, 0)
    g.pos[:] = F[-1][:3, 3]
    g.rgba[:] = (1, 0, 1, 1)


def make_robot_transparent(model, alpha=0.5):
    """So the frames inside the robot are visible."""
    floor_mat = -1
    for i in range(model.ngeom):
        if model.geom(i).name == "floor":
            floor_mat = model.geom_matid[i]
        else:
            model.geom_rgba[i, 3] = alpha
    for i in range(model.nmat):
        if i != floor_mat:
            model.mat_rgba[i, 3] = alpha
    model.mat_reflectance[:] = 0


def get_q(model, data):
    return np.array([data.qpos[model.joint(n).qposadr[0]] for n in JOINT_NAMES])


def set_pose(model, data, q):
    for n, qi in zip(JOINT_NAMES, q):
        data.qpos[model.joint(n).qposadr[0]] = qi
        if n in [model.actuator(i).name for i in range(model.nu)]:
            data.ctrl[model.actuator(n).id] = qi      # actuator holds the pose
    mujoco.mj_forward(model, data)


def error_mm(model, data):
    q = get_q(model, data)
    p_fk = forward_kinematics(q, in_mujoco_frame=True)[:3, 3]
    return 1000 * np.linalg.norm(p_fk - mujoco_tool_point(model, data)), q


def save_picture(model, data, q, path):
    model.vis.global_.offwidth = max(model.vis.global_.offwidth, 800)
    model.vis.global_.offheight = max(model.vis.global_.offheight, 600)
    r = mujoco.Renderer(model, 600, 800)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = (0.19, 0, 0.2)
    cam.distance, cam.azimuth, cam.elevation = 0.62, 90, -4      # side view
    r.update_scene(data, camera=cam)
    draw_frames(r.scene, q)
    img = r.render()
    try:
        from PIL import Image
        Image.fromarray(img).save(path)
    except ImportError:
        import matplotlib.pyplot as plt
        plt.imsave(path, img)
    print(f"Saved {path}")


def live(model, data):
    import mujoco.viewer
    with mujoco.viewer.launch_passive(model, data) as v:
        last = 0.0
        while v.is_running():
            t0 = time.time()
            mujoco.mj_step(model, data)
            with v.lock():
                v.user_scn.ngeom = 0
                draw_frames(v.user_scn, get_q(model, data))
            v.sync()
            if time.time() - last > 0.5:
                err, q = error_mm(model, data)
                print(f"\rq = {np.degrees(q).round(1)} deg   FK error = {err:.2f} mm   ", end="", flush=True)
                last = time.time()
            time.sleep(max(0.0, model.opt.timestep - (time.time() - t0)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("xml", nargs="?", default="/home/nao/lerobot/model_files/scene.xml")
    ap.add_argument("--pose", nargs=5, type=float, metavar="DEG",
                    help="start pose: pan lift elbow wrist_flex wrist_roll [deg]")
    ap.add_argument("--save", metavar="PNG", help="save a picture instead of opening a window")
    args = ap.parse_args()

    model = mujoco.MjModel.from_xml_path(args.xml)
    data = mujoco.MjData(model)
    make_robot_transparent(model)
    q0 = np.radians(args.pose) if args.pose else np.zeros(5)
    set_pose(model, data, q0)

    err, _ = error_mm(model, data)
    print(f"Start pose q = {np.degrees(q0).round(1)} deg   FK error = {err:.2f} mm")
    if args.save:
        save_picture(model, data, q0, args.save)
    else:
        live(model, data)
