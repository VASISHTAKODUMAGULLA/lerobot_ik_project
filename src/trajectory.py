import numpy as np


def quintic(s):
    s = np.clip(s, 0.0, 1.0)
    f  = 10*s**3 - 15*s**4 + 6*s**5
    df = 30*s**2 - 60*s**3 + 30*s**4
    return f, df


def make_waypoints_trajectory(waypoints, segment_time=2.0, dwell=0.3):
    wp = np.asarray(waypoints, dtype=float)
    n_seg = len(wp) - 1
    if n_seg < 1:
        raise ValueError("Need at least two waypoints")

    if np.isscalar(segment_time):
        seg_t = np.full(n_seg, float(segment_time))
    else:
        seg_t = np.asarray(segment_time, dtype=float)

    # build time intervals
    t_start = np.zeros(n_seg)
    t_end   = np.zeros(n_seg)
    t = 0.0
    for i in range(n_seg):
        t_start[i] = t
        t += seg_t[i]
        t_end[i] = t
        if i < n_seg - 1:
            t += dwell
    duration = t

    def traj_fn(t):
        t = float(np.clip(t, 0.0, duration))
        for i in range(n_seg):
            if t <= t_end[i] or i == n_seg - 1:
                if t < t_start[i]:          # dwell period
                    return wp[i].copy(), np.zeros(3)
                s = (t - t_start[i]) / seg_t[i]
                f, df = quintic(s)
                d = wp[i+1] - wp[i]
                p = wp[i] + f * d
                v = (df * d) / seg_t[i]
                return p, v
        return wp[-1].copy(), np.zeros(3)

    return traj_fn, duration


""" functions for generating specific trajectory shapes """

def make_square(center, side, z, segment_time=2.5, dwell=0.3):
    c = np.asarray(center, dtype=float)
    half = side / 2.0
    pts = np.array([
        [c[0]-half, c[1]-half, z],
        [c[0]+half, c[1]-half, z],
        [c[0]+half, c[1]+half, z],
        [c[0]-half, c[1]+half, z],
        [c[0]-half, c[1]-half, z],   # close the loop
    ])
    return make_waypoints_trajectory(pts, segment_time, dwell)


def make_rectangle(center, width, height, z, segment_time=2.5, dwell=0.3):
    c = np.asarray(center, dtype=float)
    pts = np.array([
        [c[0]-width/2, c[1]-height/2, z],
        [c[0]+width/2, c[1]-height/2, z],
        [c[0]+width/2, c[1]+height/2, z],
        [c[0]-width/2, c[1]+height/2, z],
        [c[0]-width/2, c[1]-height/2, z],
    ])
    return make_waypoints_trajectory(pts, segment_time, dwell)


def make_triangle(center, side, z, segment_time=2.5, dwell=0.3):
    c = np.asarray(center, dtype=float)
    h = np.sqrt(3)/2 * side
    pts = np.array([
        [c[0],          c[1] + 2*h/3, z],
        [c[0] - side/2, c[1] - h/3,   z],
        [c[0] + side/2, c[1] - h/3,   z],
        [c[0],          c[1] + 2*h/3, z],
    ])
    return make_waypoints_trajectory(pts, segment_time, dwell)


def make_circle(center, radius, z, duration=10.0):
    c = np.array([center[0], center[1], z], dtype=float)
    r = float(radius)
    T = float(duration)

    def traj_fn(t):
        t = float(np.clip(t, 0.0, T))
        s = t / T
        f, df = quintic(s)
        theta  = 2 * np.pi * f
        dtheta = 2 * np.pi * df / T
        p = c + r * np.array([np.cos(theta), np.sin(theta), 0.0])
        v = r * dtheta * np.array([-np.sin(theta), np.cos(theta), 0.0])
        return p, v

    return traj_fn, T


# ===========================================================================
# Shape factory used by sim/run_shapes_mujoco.py and hardware/run_shapes_robot.py.
# Uses the functions above for the horizontal plane; the vertical plane (a "whiteboard"
# in front of the robot) uses the same waypoint trajectory with 3D corner points.
# All positions in frame {0} (x forward, y left, z up), metres.
# ===========================================================================
SHAPES = ["square", "rectangle", "triangle", "circle", "waypoints"]

HORIZONTAL = dict(center=(0.22, 0.0), z=0.12)            # 12 cm above the base plate
TABLE = dict(center=(0.22, 0.0), z=0.03)                 # just above the table: gripper end 3 cm up
VERTICAL = dict(x=0.22, center=(0.0, 0.20))              # plane x = 22 cm, centre y = 0, z = 20 cm
PLANES = ["horizontal", "table", "vertical"]

DEMO_WAYPOINTS = [                                       # P1 -> ... -> PN, a 3D path
    (0.22, 0.00, 0.15),
    (0.25, 0.06, 0.12),
    (0.18, 0.08, 0.20),
    (0.16, -0.04, 0.18),
    (0.26, -0.07, 0.10),
    (0.22, 0.00, 0.15),
]


def _vertical(points_2d):
    """2D shape points (right, up) -> 3D points on the vertical plane x = const."""
    x, (yc, zc) = VERTICAL["x"], VERTICAL["center"]
    return np.array([[x, yc - u, zc + v] for u, v in points_2d])   # 'right' = robot's right (-y)


def make_circle_vertical(radius, duration=10.0):
    x, (yc, zc) = VERTICAL["x"], VERTICAL["center"]
    T = float(duration)

    def traj_fn(t):
        t = float(np.clip(t, 0.0, T))
        f, df = quintic(t / T)
        th, dth = 2 * np.pi * f, 2 * np.pi * df / T
        p = np.array([x, yc - radius * np.cos(th), zc + radius * np.sin(th)])
        v = radius * dth * np.array([0.0, np.sin(th), np.cos(th)])
        return p, v
    return traj_fn, T


def make_shape(name, plane="vertical", segment_time=3.0, circle_time=12.0,
               side=0.12, width=0.15, height=0.09, radius=0.06, points=None):
    """Returns (traj_fn, duration). traj_fn(t) -> (position, velocity)."""
    if name == "waypoints":
        return make_waypoints_trajectory(points if points is not None else DEMO_WAYPOINTS, segment_time)
    if plane in ("horizontal", "table"):              # same shapes, only the height differs
        cfg = HORIZONTAL if plane == "horizontal" else TABLE
        c, z = cfg["center"], cfg["z"]
        if name == "square":
            return make_square(c, side, z, segment_time)
        if name == "rectangle":
            return make_rectangle(c, width, height, z, segment_time)
        if name == "triangle":
            return make_triangle(c, side, z, segment_time)
        if name == "circle":
            return make_circle(c, radius, z, circle_time)
    elif plane == "vertical":
        h, w2, h2 = side / 2, width / 2, height / 2
        tri_h = np.sqrt(3) / 2 * side
        pts = {"square": [(-h, -h), (h, -h), (h, h), (-h, h), (-h, -h)],
               "rectangle": [(-w2, -h2), (w2, -h2), (w2, h2), (-w2, h2), (-w2, -h2)],
               "triangle": [(0, 2 * tri_h / 3), (-side / 2, -tri_h / 3), (side / 2, -tri_h / 3),
                            (0, 2 * tri_h / 3)]}
        if name in pts:
            return make_waypoints_trajectory(_vertical(pts[name]), segment_time)
        if name == "circle":
            return make_circle_vertical(radius, circle_time)
    raise ValueError(f"unknown shape/plane: {name!r} / {plane!r}")
