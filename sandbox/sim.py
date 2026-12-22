"""SANDBOX, not official code. Two-camera triangulation simulation.

What it does:
  1. Makes a fake serve (a parabola with gravity), sampled at 60 Hz.
  2. Projects it into two fake cameras (pinhole model, no lens distortion).
  3. Adds 1 px of random pixel noise (like a real detector would have).
  4. Triangulates back to 3D with cv2.triangulatePoints and measures the error.
  5. Builds an error map over the whole court at 3 heights.
  6. Compares two camera modes (Mode A cropped/120 fps vs Mode B full/56 fps).
  7. Optionally compares again with both cameras moved 2 m back.

Conventions (same as CLAUDE.md):
  World:  meters, origin at a court corner, x along the 16 m length,
          y across the 8 m width, z up (sand = 0). Net at x = 8.
  Camera: x = right, y = down, z = forward (depth). Pixel origin top-left.

Run it (from the sandbox folder):
  python sim.py           cameras on the sideline (y = 0)
  python sim.py --back    ALSO test cameras moved 2 m back (y = -2) and compare
"""
import argparse
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

# =============================================================================
# 0. SETTINGS - change things here
# =============================================================================
COURT_L, COURT_W, NET_X = 16.0, 8.0, 8.0

CAM1_XY = (0.0, 0.0)      # camera 1 position on the ground plan (x, y)
CAM2_XY = (16.0, 0.0)     # camera 2: the mirror image, other end of the sideline
CAM_HEIGHT = 2.0          # meters above the sand
AIM_AT = (8.0, 4.0)       # both cameras pan to face this point (court center)
TILT_DEG = 12.0           # how far each camera points down below horizontal
SETBACK_Y = -2.0          # where the cameras go with --back

# Camera Module 3 Wide (IMX708) modes. Same fx in both: the crop just throws
# away the edges of the sensor, it does not zoom. So each pixel covers the same
# angle in both modes; Mode B simply sees a wider area.
MODES = {
    "Mode A (120 fps, crop)": dict(w=1536, h=864, f=933.0, cx=768.0, cy=432.0),
    "Mode B (56 fps, full)":  dict(w=2304, h=1296, f=933.0, cx=1152.0, cy=648.0),
}

PIXEL_NOISE = 1.0         # sigma of the Gaussian pixel noise, in pixels
N_TRIALS = 50             # noise trials averaged per grid point in the error map
GRID_STEP = 0.5           # spacing of the error-map grid, meters
HEIGHTS = (0.5, 2.0, 4.0) # error-map heights, meters
G = 9.81                  # gravity, m/s^2
SEED = 0                  # fixed random seed, so every run gives the same numbers


# =============================================================================
# CAMERA MODEL: K, R, t, P = K [R | t]
# =============================================================================
def make_K(mode):
    """Intrinsics K: turns camera coordinates (meters) into pixels.
    u = fx * xc/zc + cx,   v = fy * yc/zc + cy."""
    return np.array([[mode["f"], 0.0,       mode["cx"]],
                     [0.0,       mode["f"], mode["cy"]],
                     [0.0,       0.0,       1.0]])


def make_R_t(cam_pos, aim_xy, tilt_deg):
    """Extrinsics: where the camera is (cam_pos) and which way it points.

    Pan is computed so the camera faces aim_xy (seen from above);
    tilt points it down by tilt_deg. Returns R, t with X_cam = R @ X_world + t.
    """
    C = np.asarray(cam_pos, dtype=float)
    pan = np.arctan2(aim_xy[1] - C[1], aim_xy[0] - C[0])   # angle from world +x toward +y
    tilt = np.radians(tilt_deg)
    up = np.array([0.0, 0.0, 1.0])

    # The camera's three axes, written in world coordinates:
    forward = np.array([np.cos(tilt) * np.cos(pan),   # camera z (where it looks)
                        np.cos(tilt) * np.sin(pan),
                        -np.sin(tilt)])               # negative = pointing down
    right = np.cross(forward, up)                     # camera x
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)                   # camera y

    # Each ROW of R is one camera axis, so R @ X does three dot products:
    # "how far along right / down / forward is this point?"
    R = np.vstack([right, down, forward])
    t = -R @ C            # moves the world so the camera center sits at (0, 0, 0)
    return R, t


def make_cameras(mode, cam_y_offset=0.0):
    """Build both cameras for one mode. cam_y_offset moves both along y (e.g. -2)."""
    cams = []
    for name, (x, y) in (("cam1", CAM1_XY), ("cam2", CAM2_XY)):
        pos = (x, y + cam_y_offset, CAM_HEIGHT)
        K = make_K(mode)
        R, t = make_R_t(pos, AIM_AT, TILT_DEG)
        P = K @ np.hstack([R, t.reshape(3, 1)])       # 3x4 projection matrix
        cams.append(dict(name=name, pos=pos, K=K, R=R, t=t, P=P,
                         w=mode["w"], h=mode["h"]))
    return cams


def project(cam, X_world):
    """World points (N x 3) -> pixels (N x 2) and a 'visible' flag per point.

    Homogeneous coordinates: append a 1, multiply by P, divide by the 3rd value
    (which is the depth zc). Visible = in front of the camera AND inside the frame.
    """
    X = np.atleast_2d(X_world)
    X_h = np.hstack([X, np.ones((len(X), 1))])        # (x, y, z, 1)
    x = (cam["P"] @ X_h.T).T                          # (fx*xc + cx*zc, fy*yc + cy*zc, zc)
    depth = x[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = x[:, :2] / depth[:, None]
    visible = ((depth > 0.1)
               & (uv[:, 0] >= 0) & (uv[:, 0] < cam["w"])
               & (uv[:, 1] >= 0) & (uv[:, 1] < cam["h"]))
    return uv, visible


# =============================================================================
# TRIANGULATION
# =============================================================================
def triangulate(cam1, cam2, uv1, uv2):
    """Pixels in both cameras (N x 2 each) -> 3D world points (N x 3).

    The idea: each pixel says "the ball is somewhere on this ray". Two rays from
    two cameras cross (almost) at the ball. Because of noise they don't cross
    exactly, so OpenCV finds the best compromise:
      each camera gives 2 linear equations in the unknown point X = (x, y, z, 1):
          u * (row3 of P . X) - (row1 of P . X) = 0
          v * (row3 of P . X) - (row2 of P . X) = 0
      2 cameras -> 4 equations, solved by least squares (SVD). This is "DLT".
    The answer comes back homogeneous (x, y, z, w), so we divide by w.
    """
    X_h = cv2.triangulatePoints(cam1["P"], cam2["P"],
                                uv1.T.astype(np.float64), uv2.T.astype(np.float64))
    return (X_h[:3] / X_h[3]).T


# =============================================================================
# STEP 1: fake serve
# =============================================================================
def make_serve(start=(1.0, 4.0, 2.5), land=(14.0, 3.0, 0.0), flight_time=1.2, fps=60):
    """A ball flying with gravity only (no air drag, no spin).

    Position:  p(t) = p0 + v0 * t + (0, 0, -g t^2 / 2)
    We know where it starts, where it lands and how long it flies (T), so:
      horizontal speed = distance / T            (constant, nothing pushes sideways)
      vertical speed vz from  z_land = z0 + vz*T - g T^2 / 2
    """
    p0, p1 = np.array(start), np.array(land)
    T = flight_time
    v0 = (p1 - p0) / T
    v0[2] = (p1[2] - p0[2] + 0.5 * G * T**2) / T
    t = np.arange(0.0, T + 1e-9, 1.0 / fps)
    pts = p0 + np.outer(t, v0)
    pts[:, 2] -= 0.5 * G * t**2
    return t, pts


# =============================================================================
# STEPS 2-4: project the serve, add noise, triangulate, measure error
# =============================================================================
def run_serve(cams, serve, rng, verbose=True):
    cam1, cam2 = cams
    uv1, vis1 = project(cam1, serve)
    uv2, vis2 = project(cam2, serve)
    both = vis1 & vis2
    if verbose:
        print(f"  Step 2: {len(serve)} ball positions. Outside image: "
              f"cam1 {np.sum(~vis1)}, cam2 {np.sum(~vis2)}. Seen by both: {np.sum(both)}")
    if not both.any():
        return dict(seen=0, n=len(serve), mean_cm=np.nan, max_cm=np.nan)

    # Sanity check: with NO noise, triangulation should give back the exact points.
    exact = triangulate(cam1, cam2, uv1[both], uv2[both])
    clean_err = np.linalg.norm(exact - serve[both], axis=1).max()

    # Step 3: Gaussian pixel noise, sigma = PIXEL_NOISE, independent in u and v.
    noisy1 = uv1[both] + rng.normal(0, PIXEL_NOISE, (both.sum(), 2))
    noisy2 = uv2[both] + rng.normal(0, PIXEL_NOISE, (both.sum(), 2))

    # Step 4: triangulate the noisy pixels and compare to the truth.
    est = triangulate(cam1, cam2, noisy1, noisy2)
    err_cm = 100 * np.linalg.norm(est - serve[both], axis=1)    # straight-line 3D distance
    if verbose:
        print(f"  Step 4: no-noise check max error {100 * clean_err:.1e} cm (should be ~0)")
        print(f"          with {PIXEL_NOISE:g} px noise: mean {err_cm.mean():.1f} cm, "
              f"max {err_cm.max():.1f} cm")
    return dict(seen=int(both.sum()), n=len(serve), mean_cm=err_cm.mean(), max_cm=err_cm.max())


# =============================================================================
# STEP 5: error map over the court
# =============================================================================
def error_map(cams, height, rng):
    """Average triangulation error (cm) at every grid point at one height.

    For each point: project into both cameras, add noise N_TRIALS times,
    triangulate each time, average the error. NaN where a camera can't see it.
    """
    cam1, cam2 = cams
    xs = np.arange(0, COURT_L + 1e-9, GRID_STEP)
    ys = np.arange(0, COURT_W + 1e-9, GRID_STEP)
    gx, gy = np.meshgrid(xs, ys)                     # rows = y, columns = x
    pts = np.column_stack([gx.ravel(), gy.ravel(), np.full(gx.size, height)])

    uv1, vis1 = project(cam1, pts)
    uv2, vis2 = project(cam2, pts)
    both = vis1 & vis2
    err = np.full(len(pts), np.nan)

    if both.any():
        # Do all trials in one go: repeat each visible point N_TRIALS times.
        n = both.sum()
        rep1 = np.repeat(uv1[both], N_TRIALS, axis=0)
        rep2 = np.repeat(uv2[both], N_TRIALS, axis=0)
        truth = np.repeat(pts[both], N_TRIALS, axis=0)
        rep1 += rng.normal(0, PIXEL_NOISE, rep1.shape)
        rep2 += rng.normal(0, PIXEL_NOISE, rep2.shape)
        est = triangulate(cam1, cam2, rep1, rep2)
        e = 100 * np.linalg.norm(est - truth, axis=1)
        err[both] = e.reshape(n, N_TRIALS).mean(axis=1)

    return dict(xs=xs, ys=ys, err=err.reshape(gx.shape),
                unseen=(~both).reshape(gx.shape), gx=gx, gy=gy)


def summarize_map(m):
    """Coverage (% of grid seen by both) and median / 90th-percentile error."""
    e = m["err"][~np.isnan(m["err"])]
    cover = 100 * e.size / m["err"].size
    if e.size == 0:
        return cover, np.nan, np.nan
    return cover, np.median(e), np.percentile(e, 90)


# =============================================================================
# PLOTTING
# =============================================================================
def plot_maps(results, out_path):
    """One row per configuration, one column per height. Same color scale everywhere."""
    rows = len(results)
    fig, axes = plt.subplots(rows, len(HEIGHTS), figsize=(5 * len(HEIGHTS), 3.2 * rows),
                             squeeze=False, constrained_layout=True)

    # Shared color limit: 95th percentile of all errors, so a few huge values
    # near the cameras' baseline don't wash out the rest.
    all_err = np.concatenate([m["err"][~np.isnan(m["err"])].ravel()
                              for r in results for m in r["maps"]])
    vmax = np.percentile(all_err, 95) if all_err.size else 1.0

    for row, r in enumerate(results):
        for col, (h, m) in enumerate(zip(HEIGHTS, r["maps"])):
            ax = axes[row, col]
            s = GRID_STEP / 2
            im = ax.imshow(m["err"], origin="lower", cmap="viridis", vmin=0, vmax=vmax,
                           extent=(m["xs"][0] - s, m["xs"][-1] + s, m["ys"][0] - s, m["ys"][-1] + s))
            # Points one of the cameras can't see:
            ax.scatter(m["gx"][m["unseen"]], m["gy"][m["unseen"]], marker="x", s=10,
                       color="tab:red", linewidths=0.8, label="not seen by both")
            # Court outline, net, cameras:
            ax.plot([0, COURT_L, COURT_L, 0, 0], [0, 0, COURT_W, COURT_W, 0], color="k", lw=1)
            ax.plot([NET_X, NET_X], [0, COURT_W], color="k", lw=1, ls="--")
            for cam in r["cams"]:
                ax.plot(cam["pos"][0], cam["pos"][1], marker="^", color="tab:orange",
                        markersize=9, markeredgecolor="k")
            ax.set_xlim(-1, COURT_L + 1)
            ax.set_ylim(min(-1, SETBACK_Y - 0.5), COURT_W + 1)
            ax.set_aspect("equal")
            ax.set_title(f"{r['label']}\nheight {h} m", fontsize=9)
            ax.set_xlabel("x (m)")
            ax.set_ylabel("y (m)")
    fig.colorbar(im, ax=axes, shrink=0.8, label=f"mean 3D error (cm), {PIXEL_NOISE:g} px noise")
    axes[0, 0].legend(loc="upper left", fontsize=7)
    fig.savefig(out_path, dpi=120)
    print(f"\nSaved error maps to {out_path}")
    return fig


# =============================================================================
# MAIN: run everything (step 6 = both modes, step 7 = --back)
# =============================================================================
def main():
    parser = argparse.ArgumentParser(description="Two-camera triangulation simulation")
    parser.add_argument("--back", action="store_true",
                        help=f"also test both cameras moved back to y = {SETBACK_Y:g} m")
    args = parser.parse_args()

    rng = np.random.default_rng(SEED)
    t, serve = make_serve()
    print(f"Step 1: serve from {serve[0].round(2)} to {serve[-1].round(2)}, "
          f"{len(t)} samples at 60 Hz, peak height {serve[:, 2].max():.2f} m, "
          f"height over the net {np.interp(NET_X, serve[:, 0], serve[:, 2]):.2f} m")

    placements = [("sideline y=0", 0.0)]
    if args.back:
        placements.append((f"set back y={SETBACK_Y:g}", SETBACK_Y))

    results = []
    for place_label, y_off in placements:
        for mode_label, mode in MODES.items():
            label = f"{mode_label}, {place_label}"
            print(f"\n=== {label} ===")
            cams = make_cameras(mode, y_off)
            hfov = np.degrees(2 * np.arctan(mode["w"] / 2 / mode["f"]))
            vfov = np.degrees(2 * np.arctan(mode["h"] / 2 / mode["f"]))
            print(f"  Field of view: {hfov:.0f} deg wide x {vfov:.0f} deg tall")
            serve_res = run_serve(cams, serve, rng)
            maps = [error_map(cams, h, rng) for h in HEIGHTS]
            results.append(dict(label=label, cams=cams, serve=serve_res, maps=maps))

    # Step 6/7: comparison table
    print("\n=== Comparison ===")
    print(f"{'configuration':38s} {'serve seen':>10s} {'serve mean':>10s} {'serve max':>9s}")
    for r in results:
        s = r["serve"]
        print(f"{r['label']:38s} {s['seen']:>4d}/{s['n']:<5d} {s['mean_cm']:>8.1f}cm {s['max_cm']:>7.1f}cm")
    print(f"\n{'error map (court grid)':38s} " +
          "  ".join(f"{'h=' + str(h) + ' m: cover / median / p90':>32s}" for h in HEIGHTS))
    for r in results:
        cells = []
        for m in r["maps"]:
            cover, med, p90 = summarize_map(m)
            cells.append(f"{cover:5.0f}% / {med:5.1f} cm / {p90:5.1f} cm")
        print(f"{r['label']:38s} " + "  ".join(f"{c:>32s}" for c in cells))
    print("\ncover = % of court grid points seen by BOTH cameras; "
          "median / p90 = error over those points.")

    plot_maps(results, Path(__file__).with_name("sim_error_map.png"))
    plt.show()


if __name__ == "__main__":
    main()
