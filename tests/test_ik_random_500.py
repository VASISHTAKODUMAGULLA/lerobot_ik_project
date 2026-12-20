"""
Random-target test for the SO-101 IK.

Each target is made by picking random joint angles within the joint limits and
running FK on them, so every target is guaranteed to be reachable. IK is then
started from q = 0 (and, if it fails, from a few random start poses) and the
result is checked with both the DH model and MuJoCo.

Run from the repo root:
    python tests/test_ik_random.py
    python tests/test_ik_random.py --n 1000 --restarts 0 --seed 1
    python tests/test_ik_random.py --no-mujoco        (DH model only)
"""

import argparse
import os
import sys
import time

import numpy as np

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC_PATH = os.path.join(PROJECT_ROOT, "src")
if SRC_PATH not in sys.path:
    sys.path.insert(0, SRC_PATH)

from forward_kinematics import forward_kinematics, T_BASE_0, JOINT_LIMITS
from inverse_kinematics import inverse_kinematics

Q_MIN, Q_MAX = JOINT_LIMITS[:, 0], JOINT_LIMITS[:, 1]
JOINT_NAMES = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]


# ---------------------------------------------------------------- MuJoCo helpers
class MujocoChecker:
    def __init__(self, scene_path, site_name="gripperframe"):
        import mujoco
        self.mj = mujoco
        self.model = mujoco.MjModel.from_xml_path(scene_path)
        self.data = mujoco.MjData(self.model)
        self.addrs = [self.model.jnt_qposadr[self.model.joint(n).id] for n in JOINT_NAMES]
        self.roll_id = self.model.joint("wrist_roll").id
        self.site_id = self.model.site(site_name).id

    def tool_point(self, q):
        """TCP on the wrist-roll axis (removes the 7.9 mm site offset), MuJoCo frame."""
        for addr, qi in zip(self.addrs, q):
            self.data.qpos[addr] = qi
        self.mj.mj_forward(self.model, self.data)
        a = self.data.xanchor[self.roll_id]
        u = self.data.xaxis[self.roll_id]
        s = self.data.site_xpos[self.site_id]
        return a + np.dot(s - a, u) * u


# ---------------------------------------------------------------- IK wrapper
IK_TOL = 1e-4  # metres, same tolerance as inverse_kinematics.py


def run_ik(target_0, q_start):
    """Works with both IK versions:
    old one returns q only, new one returns (q, error, converged)."""
    out = inverse_kinematics(target_0, q_start)
    q = out[0] if isinstance(out, tuple) else out
    err = np.linalg.norm(target_0 - forward_kinematics(q)[:3, 3])
    return q, err < IK_TOL


def solve(target_0, rng, restarts):
    """IK from q = 0, then from random start poses if it fails.
    Returns (q, converged, attempts used)."""
    q, ok = run_ik(target_0, np.zeros(5))
    attempts = 1
    while not ok and attempts <= restarts:
        q, ok = run_ik(target_0, rng.uniform(Q_MIN, Q_MAX))
        attempts += 1
    return q, ok, attempts


def pct(x, p):
    return np.percentile(x, p) if len(x) else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=500, help="number of random targets")
    ap.add_argument("--seed", type=int, default=0, help="random seed (same seed = same targets)")
    ap.add_argument("--restarts", type=int, default=5, help="random restarts after a failed solve")
    ap.add_argument("--tol-mm", type=float, default=1.0, help="pass threshold for MuJoCo error [mm]")
    ap.add_argument("--no-mujoco", action="store_true", help="skip the MuJoCo check")
    args = ap.parse_args()

    np.set_printoptions(suppress=True, precision=1)
    rng = np.random.default_rng(args.seed)
    mj = None if args.no_mujoco else MujocoChecker(
        os.path.join(PROJECT_ROOT, "model_files", "scene.xml"))

    fk_err, mj_err, model_diff, attempts_used, conv_flags = [], [], [], [], []
    first_try = converged = limit_violations = 0
    failures = []
    t0 = time.perf_counter()

    for k in range(args.n):
        q_true = rng.uniform(Q_MIN, Q_MAX)
        target = forward_kinematics(q_true, return_matrix=False, in_mujoco_frame=True)[0]
        target_0 = target - T_BASE_0[:3, 3]

        q, ok, attempts = solve(target_0, rng, args.restarts)
        converged += ok
        conv_flags.append(ok)
        first_try += ok and attempts == 1
        attempts_used.append(attempts)
        limit_violations += np.any(q < Q_MIN - 1e-9) or np.any(q > Q_MAX + 1e-9)

        p_fk = forward_kinematics(q, return_matrix=False, in_mujoco_frame=True)[0]
        fk_err.append(np.linalg.norm(target - p_fk) * 1000)
        if mj:
            p_mj = mj.tool_point(q)
            mj_err.append(np.linalg.norm(target - p_mj) * 1000)
            model_diff.append(np.linalg.norm(p_fk - p_mj) * 1000)
        if not ok:
            failures.append((k, target * 1000, fk_err[-1], np.rad2deg(q_true)))

    elapsed = time.perf_counter() - t0
    fk_err = np.array(fk_err)
    ok_mask = np.array(conv_flags, dtype=bool)  # converged solutions only

    print(f"\nRandom IK test: {args.n} reachable targets, seed {args.seed}, "
          f"up to {args.restarts} restarts")
    print("-" * 70)
    print(f"Converged from q = 0 (first try)   : {first_try}/{args.n} "
          f"({100*first_try/args.n:.1f} %)")
    print(f"Converged incl. restarts           : {converged}/{args.n} "
          f"({100*converged/args.n:.1f} %)")
    print(f"Mean attempts per target           : {np.mean(attempts_used):.2f}")
    print(f"Joint-limit violations             : {limit_violations}")
    print(f"Time                               : {elapsed:.1f} s "
          f"({1000*elapsed/args.n:.1f} ms per target)")

    conv_fk = fk_err[ok_mask]
    print(f"\nFK error, converged [mm]           : median {pct(conv_fk,50):.3f}, "
          f"95th {pct(conv_fk,95):.3f}, max {conv_fk.max() if len(conv_fk) else float('nan'):.3f}")
    if mj:
        mj_err, model_diff = np.array(mj_err), np.array(model_diff)
        conv_mj = mj_err[ok_mask]
        passed = int(np.sum(conv_mj < args.tol_mm))
        print(f"MuJoCo error, converged [mm]       : median {pct(conv_mj,50):.3f}, "
              f"95th {pct(conv_mj,95):.3f}, max {conv_mj.max() if len(conv_mj) else float('nan'):.3f}")
        print(f"Model difference FK vs MuJoCo [mm] : median {pct(model_diff,50):.3f}, "
              f"max {model_diff.max():.3f}")
        print(f"PASS (MuJoCo error < {args.tol_mm} mm)       : {passed}/{args.n}")

    if failures:
        print(f"\nFailed targets ({len(failures)}), first 10:")
        print(f"  {'#':>4}  {'target [mm]':<26} {'final err [mm]':>14}   q used to make target [deg]")
        for k, t, e, qd in failures[:10]:
            print(f"  {k:>4}  {str(np.round(t, 1)):<26} {e:>14.2f}   {np.round(qd, 1)}")


if __name__ == "__main__":
    main()
