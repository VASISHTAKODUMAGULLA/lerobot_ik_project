"""
Trace a shape with the real SO-101 using our kinematic model, IK, trajectory generation
and controller.

    # 1) dry run (default): plans everything and prints/plots, the robot does NOT move
    python hardware/run_shapes_robot.py --shape square

    # 2) really move
    python hardware/run_shapes_robot.py --port COM6 --id kittu_lerobot --shape square --execute

Options: --shape square|rectangle|triangle|circle|waypoints, --plane vertical|horizontal,
         --segment-time 3 (s per edge), --circle-time 12 (s), --rate 50 (Hz)

Pipeline
  read current joints -> plan (IK at every sample, warm-started) -> safety checks on the
  whole plan -> move to the zero pose -> stream joint targets at a fixed rate to the servos
  (their internal position controllers track them) -> monitor the measured joints every
  tick and abort if they deviate -> retreat -> fold to the rest pose -> log + plot.
  Every run: current pose -> zero pose -> approach -> shape -> retreat -> rest pose (motors stay
  on and hold it; --release switches them off).

Safety
  * nothing moves without --execute (with it, the arm starts moving at once, no prompt)
  * the full plan is checked before moving: IK converged everywhere, joint limits with
    5 deg margin, tool and wrist above the table, no joint jumps
  * abort if a measured joint is more than ABORT_DEG away from its command (blocked or
    colliding arm), or on Ctrl+C: the arm then holds its current position and folds
    slowly to the rest pose before torque is released
  * keep a hand on the power switch during the first runs
"""
import os
import sys
import csv
import time
import argparse

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
from forward_kinematics import forward_kinematics
from trajectory import make_shape, SHAPES, PLANES
from planner import plan_shape, joint_move, check_pose, PlanError, Q_REST, Q_READY

Q_ZERO = np.zeros(5)      # every run starts from the zero ("L") pose
MOVE_SPEED = np.deg2rad(20)   # joint speed for the moves to zero and back to rest
from robot_io import SO101Bus, DryRun

ABORT_DEG = 15.0          # measured vs commanded joint difference that triggers an abort
OUT = os.path.join(ROOT, "results")

# ---- Iterative learning control (ILC) -------------------------------------------------------
# The servos track slowly (shoulder/elbow lag ~0.4-0.5 s) and sag under gravity (~1-2 deg),
# and both errors repeat almost identically from run to run. ILC learns a per-tick joint
# offset from the previous run's measured error and adds it to the commands of the next run:
#     corr_new[k] = corr_old[k] - ILC_GAIN * (q_meas[k + lag] - q_ref[k])
ILC_GAIN = 0.6
ILC_MAX = np.deg2rad(8.0)  # never correct a joint by more than this
ILC_SMOOTH = 9             # moving-average window [ticks] so measurement noise is not learned
MAX_SEND_STEP = np.deg2rad(60.0)  # max joint change per second in the corrected commands


def ilc_file(shape, plane, rate):
    return os.path.join(OUT, f"ilc_{shape}_{plane}_{rate:.0f}hz.npz")


def load_correction(path, plan):
    """Learned correction, or None if it was learned on a different path (size/timing changed)."""
    d = np.load(path)
    q_ref = plan["q"][plan["phase"] == "shape"]
    if d["q_ref"].shape != q_ref.shape or np.abs(d["q_ref"] - q_ref).max() > 1e-4:
        return None
    return d["corr"]


def _ramp(n, rising):
    s = np.linspace(0.0, 1.0, n) if rising else np.linspace(1.0, 0.0, n)
    return 10 * s**3 - 15 * s**4 + 6 * s**5


def apply_correction(plan, corr):
    """Nominal plan + learned offsets. Offsets ramp in during the dwell before the shape and
    out during the dwell after it, so the commands have no step."""
    Q = plan["q"].copy()
    ph = plan["phase"]
    idx = np.flatnonzero(ph == "shape")
    if corr.shape != (len(idx), 5):
        raise PlanError("the stored correction does not match this plan (other timing/shape); "
                        "delete it or run with --learn --reset")
    Q[idx] += corr
    dw = np.flatnonzero(ph == "dwell")
    pre, post = dw[dw < idx[0]], dw[dw > idx[-1]]
    Q[pre] += _ramp(len(pre), True)[:, None] * corr[0]
    Q[post] += _ramp(len(post), False)[:, None] * corr[-1]
    for k, q in enumerate(Q):                       # the corrected plan must be safe too
        probs = check_pose(q)
        if probs and ph[k] in ("dwell", "shape"):
            raise PlanError(f"corrected command unsafe at tick {k}: {', '.join(probs)}")
    if np.abs(np.diff(Q, axis=0)).max() > MAX_SEND_STEP * plan["dt"]:
        raise PlanError("corrected commands jump; delete the correction file (--reset)")
    return Q


def _lag(sent, meas, max_lag=50):
    """Ticks by which meas trails sent (best shift after removing the mean offset)."""
    if np.ptp(sent) < np.deg2rad(0.5):
        return 0
    cost = [np.var(meas[L:] - sent[:len(sent) - L]) for L in range(max_lag)]
    return int(np.argmin(cost))


def update_correction(plan, Qsent, Qm, corr_old):
    idx = np.flatnonzero(plan["phase"] == "shape")
    n = len(Qm)
    e_full = Qm - plan["q"][:n]                      # measured minus NOMINAL reference
    corr = corr_old.copy()
    lags = []
    for j in range(5):
        L = _lag(Qsent[idx, j], Qm[idx, j])
        lags.append(L)
        k = np.minimum(idx + L, n - 1)               # error caused by the command at idx
        corr[:, j] -= ILC_GAIN * e_full[k, j]
    w = ILC_SMOOTH
    pad = np.pad(corr, ((w // 2, w // 2), (0, 0)), mode="edge")
    corr = np.array([np.convolve(pad[:, j], np.ones(w) / w, mode="valid") for j in range(5)]).T
    corr = np.clip(corr, -ILC_MAX, ILC_MAX)
    print("ILC: lag per joint [ms]", [L * plan["dt"] * 1000 for L in lags],
          " max correction [deg]", np.rad2deg(np.abs(corr).max(0)).round(2))
    return corr


def stream(robot, Q, dt, monitor=True):
    """Send joint targets at a fixed rate. Returns measured joints (or raises on abort)."""
    measured = []
    t_next = time.perf_counter()
    for k, q_cmd in enumerate(Q):
        robot.send_q(q_cmd)
        q_meas = robot.read_q()
        measured.append(q_meas)
        if monitor and k > 5:
            dev = np.rad2deg(np.abs(q_meas - Q[k - 1])).max()
            if dev > ABORT_DEG:
                raise RuntimeError(f"ABORT: joint deviates {dev:.1f} deg from its command")
        t_next += dt
        time.sleep(max(0.0, t_next - time.perf_counter()))
    return np.array(measured)


def move_to(robot, q_target, dt):
    """Slow joint-space move from wherever the arm is now (also from a pose slightly past the
    planner's limit margin, e.g. a rest pose that sagged) to q_target."""
    q0 = robot.read_q()
    stream(robot, list(joint_move(q0, q_target, dt, max_speed=MOVE_SPEED)), dt)


def fold_to_rest(robot, dt):
    move_to(robot, Q_REST, dt)


def save(plan, Qsent, Qm, name):
    """q_cmd = nominal IK plan, q_sent = what was sent (nominal + ILC correction)."""
    os.makedirs(OUT, exist_ok=True)
    n = len(Qm)
    Pm = np.array([forward_kinematics(q)[:3, 3] for q in Qm])
    with open(os.path.join(OUT, f"{name}.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t", "phase"] + [f"q_cmd_{i}" for i in range(5)] + [f"q_meas_{i}" for i in range(5)]
                   + ["x_des", "y_des", "z_des", "x_meas", "y_meas", "z_meas"]
                   + [f"q_sent_{i}" for i in range(5)])
        for k in range(n):
            w.writerow([f"{plan['t'][k]:.3f}", plan["phase"][k]] + list(np.round(plan["q"][k], 5))
                       + list(np.round(Qm[k], 5)) + list(np.round(plan["p_des"][k], 5)) + list(np.round(Pm[k], 5))
                       + list(np.round(Qsent[k], 5)))
    sh = plan["phase"][:n] == "shape"
    if sh.any():
        e = np.linalg.norm(Pm[sh] - plan["p_des"][:n][sh], axis=1) * 1000
        print(f"tool error (FK of measured joints): RMS {np.sqrt(np.mean(e**2)):.1f} mm, max {e.max():.1f} mm")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig = plt.figure(figsize=(6, 5))
        ax = fig.add_subplot(projection="3d")
        D = plan["p_des"][:n][sh] * 1000
        M = Pm[sh] * 1000
        ax.plot(*D.T, "--", color="#191919", label="Desired")
        ax.plot(*M.T, color="#257de0", label="Measured (FK of joint readings)")
        ax.set(xlabel="x [mm]", ylabel="y [mm]", zlabel="z [mm]", title=name)
        ax.legend()
        fig.savefig(os.path.join(OUT, f"{name}.png"), dpi=150); plt.close(fig)
    except Exception as ex:
        print("plot skipped:", ex)
    print(f"log and plot saved in {OUT}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="COM6", help="serial port, e.g. COM6")
    ap.add_argument("--id", default="kittu_lerobot", help="calibration file name in calibration_files/")
    ap.add_argument("--shape", choices=SHAPES, default="square")
    ap.add_argument("--plane", choices=PLANES, default="vertical")
    ap.add_argument("--segment-time", type=float, default=3.0, help="seconds per straight edge (>= 2)")
    ap.add_argument("--circle-time", type=float, default=12.0, help="seconds for the circle (>= 8)")
    ap.add_argument("--rate", type=float, default=50.0, help="control rate [Hz]")
    ap.add_argument("--execute", action="store_true", help="really move the robot")
    ap.add_argument("--release", action="store_true",
                    help="switch motor torque off at the end (default: keep holding the rest pose)")
    ap.add_argument("--p-gain", type=int, default=16, help="servo P gain, shoulder..wrist (LeRobot 16, try 24-32)")
    ap.add_argument("--d-gain", type=int, default=32, help="servo D gain (raise it if a higher P makes the arm buzz)")
    ap.add_argument("--dead-zone", type=int, default=None, help="servo dead zone [ticks], e.g. 0 or 1 (default: leave as is)")
    ap.add_argument("--learn", action="store_true",
                    help="use the learned correction from earlier runs and update it after this run")
    ap.add_argument("--reset", action="store_true", help="forget the learned correction first")
    args = ap.parse_args()
    if args.segment_time < 2.0 or args.circle_time < 8.0:
        sys.exit("too fast: use --segment-time >= 2 and --circle-time >= 8")
    if not 8 <= args.p_gain <= 40 or not 0 <= args.d_gain <= 64:
        sys.exit("use --p-gain in 8..40 and --d-gain in 0..64")
    dt = 1.0 / args.rate

    if args.execute:
        robot = SO101Bus(args.port, args.id, p_gain=args.p_gain, d_gain=args.d_gain,
                         dead_zone=args.dead_zone)
    else:
        robot = DryRun(Q_REST)
        print("DRY RUN: the robot will not move (add --execute to move it)")
    robot.connect()

    try:
        q_now = robot.read_q()
        print("current joints [deg]:", np.rad2deg(q_now).round(1))
        traj = make_shape(args.shape, plane=args.plane, segment_time=args.segment_time,
                          circle_time=args.circle_time)
        try:   # the whole plan is checked BEFORE anything moves; it starts at the zero pose
            plan = plan_shape(traj, Q_ZERO, dt=dt, name=args.shape)
        except PlanError as e:
            sys.exit(f"PLAN REJECTED, robot not moved: {e}")
        sh = plan["phase"] == "shape"
        print(f"plan OK: {args.shape} in the {args.plane} plane, {plan['t'][-1]:.1f} s total "
              f"({sh.sum()*dt:.1f} s on the shape), {len(plan['q'])} commands at {args.rate:.0f} Hz")
        print("joint range during the shape [deg]: min", np.rad2deg(plan["q"][sh].min(0)).round(1),
              " max", np.rad2deg(plan["q"][sh].max(0)).round(1))

        corr_path = ilc_file(args.shape, args.plane, args.rate)
        corr = np.zeros((sh.sum(), 5))
        if args.learn and args.reset and os.path.exists(corr_path):
            os.remove(corr_path)
            print("learned correction deleted")
        if args.learn and os.path.exists(corr_path):
            loaded = load_correction(corr_path, plan)
            if loaded is None:
                print("stored correction was learned on a different path (size/timing changed): "
                      "starting fresh")
            else:
                corr = loaded
                print(f"using learned correction {os.path.basename(corr_path)} "
                      f"(max {np.rad2deg(np.abs(corr).max(0)).round(2)} deg)")
        try:
            Q_send = apply_correction(plan, corr)
        except PlanError as e:
            sys.exit(f"PLAN REJECTED, robot not moved: {e}")

        if args.execute:
            print("moving to the zero pose ...")
            move_to(robot, Q_ZERO, dt)
            time.sleep(0.5)
            print("tracing the shape ...")
        Qm = stream(robot, Q_send, dt)
        if args.execute:
            print("shape done, folding to rest pose")
            fold_to_rest(robot, dt)
        save(plan, Q_send, Qm, f"robot_{args.shape}_{args.plane}" + ("" if args.execute else "_dryrun"))
        if args.learn and args.execute:
            np.savez(corr_path, corr=update_correction(plan, Q_send, Qm, corr), q_ref=plan["q"][sh])
            print(f"correction updated -> {os.path.basename(corr_path)}; run again with --learn to use it")
    except (KeyboardInterrupt, RuntimeError) as e:
        print(f"\n{e if str(e) else 'Ctrl+C'} - holding position, then folding to rest")
        try:
            robot.send_q(robot.read_q())
            time.sleep(0.5)
            fold_to_rest(robot, dt)
        except KeyboardInterrupt:
            print("second Ctrl+C: releasing - support the arm!")
    finally:
        # Torque stays on by default: the arm holds the rest pose. --release switches it off
        # (the folded rest pose leans on the arm's own stops, so it settles there).
        release = args.execute and args.release
        if release:
            print("motors off - the arm settles into its rest pose")
        elif args.execute:
            print("motors stay on, holding the rest pose (use --release to switch them off)")
        robot.disconnect(release=release)
