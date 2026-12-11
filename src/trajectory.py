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