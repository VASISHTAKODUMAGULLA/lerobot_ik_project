"""
Make the README figures from the real-robot logs in results/ (no robot needed).

    python results/make_figures.py

Run it again after new runs; it reads robot_<shape>_<plane>.csv and writes
robot_vertical.png, robot_table.png and robot_waypoints.png in results/figures/.
"""
import os
import sys
import csv

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(RESULTS, "figures")
sys.path.insert(0, os.path.join(RESULTS, "..", "src"))
from trajectory import DEMO_WAYPOINTS

SHAPES = ["circle", "square", "triangle", "rectangle"]
INK, MUTED, BLUE = "#191919", "#666666", "#257de0"

plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": "#cccccc",
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#ebebeb", "axes.axisbelow": True})


def load(shape, plane):
    """Desired and measured tool path [mm], time [s] and whether a learned correction was used."""
    with open(os.path.join(RESULTS, f"robot_{shape}_{plane}.csv")) as f:
        rows = [r for r in csv.DictReader(f) if r["phase"] == "shape"]

    def cols(names):
        return np.array([[float(r[c]) for c in names] for r in rows])
    des = cols(["x_des", "y_des", "z_des"]) * 1000
    meas = cols(["x_meas", "y_meas", "z_meas"]) * 1000
    t = cols(["t"])[:, 0]
    corr = cols([f"q_sent_{i}" for i in range(5)]) - cols([f"q_cmd_{i}" for i in range(5)])
    return des, meas, t - t[0], np.abs(corr).max() > 1e-4


def draw(ax, x_des, y_des, x_meas, y_meas):
    ax.plot(x_meas, y_meas, color=BLUE, lw=2, label="Measured")
    ax.plot(x_des, y_des, "--", color=INK, lw=1.3, label="Desired")


def title(ax, shape, des, meas, learned):
    rms = np.sqrt(np.mean(np.sum((meas - des) ** 2, axis=1)))
    ax.set_title(f"{shape.capitalize()}, {'with' if learned else 'without'} learning\n"
                 f"RMS error {rms:.1f} mm", fontsize=10, color=INK)


def finish(fig, ax, name):
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncols=2, frameon=False)
    path = os.path.join(OUT, name)
    fig.savefig(path, dpi=150, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    print("saved", path)


def vertical():
    """Front view: what someone facing along the robot's forward direction sees."""
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.9), sharex=True, sharey=True, layout="constrained")
    for ax, s in zip(axes, SHAPES):
        des, meas, _, learned = load(s, "vertical")
        draw(ax, -des[:, 1], des[:, 2], -meas[:, 1], meas[:, 2])
        title(ax, s, des, meas, learned)
        ax.set(aspect="equal", xlabel="Robot's right [mm]")
    axes[0].set_ylabel("Height above table [mm]")
    finish(fig, axes[0], "robot_vertical.png")


def table():
    """Top view, and the height over time (the sag is invisible from above)."""
    fig, axes = plt.subplots(2, 4, figsize=(12, 6.2), sharex="row", sharey="row", layout="constrained",
                             gridspec_kw=dict(height_ratios=[2.1, 1]))
    for (top, low), s in zip(axes.T, SHAPES):
        des, meas, t, learned = load(s, "table")
        draw(top, -des[:, 1], des[:, 0], -meas[:, 1], meas[:, 0])
        title(top, s, des, meas, learned)
        top.set(aspect="equal", xlabel="Robot's right [mm]")
        draw(low, t, des[:, 2], t, meas[:, 2])
        low.set(xlabel="Time [s]", ylim=(0, 40))
    axes[0, 0].set_ylabel("Forward [mm]")
    axes[1, 0].set_ylabel("Height above table [mm]")
    finish(fig, axes[0, 0], "robot_table.png")


def waypoints():
    """The 3D waypoint path: the path in space, and each coordinate over time."""
    des, meas, t, learned = load("waypoints", "vertical")
    fig = plt.figure(figsize=(12, 5), layout="constrained")
    grid = fig.add_gridspec(3, 2, width_ratios=[1, 1.15])
    ax = fig.add_subplot(grid[:, 0], projection="3d")
    ax.plot(*meas.T, color=BLUE, lw=2, label="Measured")
    ax.plot(*des.T, "--", color=INK, lw=1.3, label="Desired")
    points = np.array(DEMO_WAYPOINTS[:-1]) * 1000              # the last point is P1 again
    ax.scatter(*points.T, color=INK, s=22, depthshade=False)
    for k, p in enumerate(points):
        ax.text(p[0], p[1], p[2] + 6, "P1 = P6" if k == 0 else f"P{k + 1}", color=INK)
    ax.set(xlabel="x, forward [mm]", ylabel="y, left [mm]", zlabel="z, up [mm]")
    ax.set_box_aspect(np.ptp(des, axis=0), zoom=0.85)
    ax.locator_params(nbins=5)
    ax.view_init(elev=25, azim=-60)
    title(ax, "waypoints", des, meas, learned)
    first = None
    for k, name in enumerate(["x", "y", "z"]):
        a = fig.add_subplot(grid[k, 1], sharex=first)
        first = first or a
        draw(a, t, des[:, k], t, meas[:, k])
        a.set_ylabel(f"{name} [mm]")
        a.tick_params(labelbottom=k == 2)
    a.set_xlabel("Time [s]")
    finish(fig, ax, "robot_waypoints.png")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    vertical()
    table()
    waypoints()
