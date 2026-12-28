#!/usr/bin/env python3
"""Extrinsic calibration: WHERE each camera is and WHICH WAY it points (runs on the Mac).

Needs, in calibration/:
    cam_A.json, cam_B.json            intrinsics (K, dist) from calibrate.py
    extrinsic_A.jpg, extrinsic_B.jpg  one photo per camera from pi/capture_one.py,
                                      taken with the cameras in their FINAL spots

Two kinds of known points ("targets"); use the SAME one for both cameras:

  --target board  (default)  the real chessboard, 7x7 inner corners, 0.030 m
                  squares, lying flat. Found automatically.
        python3 calibration/extrinsics.py
        python3 calibration/extrinsics.py --rotate-B 90     # if B picked another origin

  --target table  the 4 Sharpie dots at the court corners. Pass their MEASURED
                  center-to-center distances: --size 1.05 0.49 (length, width, m).
                  You click them on each image (a window opens).
        python3 calibration/extrinsics.py --target table
        python3 calibration/extrinsics.py --target table --reclick   # click again

    Click order (same rule for both cameras, hard to get wrong):
        FIRST the dot labeled "1", then the other three going AROUND the
        table, in either direction (clockwise or counter-clockwise).
    The script tries both directions and keeps the one that puts the camera
    ABOVE the table (the other one is a mirror image: camera below it).
    World coordinates it builds (same as before):
        origin = the dot next to "1" across the SHORT (54 cm) edge,
        x along the LONG edge, y along the short edge toward "1", z up,
        so the "1" dot is at (0, W, 0).
    The table is much bigger than the chessboard, so it gives a more accurate
    pose (a 1 px click error moves less, relative to the size of the target).

Outputs:
    cam_A.json, cam_B.json         same files, now also with R, t, rvec, C
    extrinsic_A_axes.jpg, ..._B_   world axes drawn at the origin: x red, y green,
                                   z blue (0.1 m). CHECK both start at the same
                                   physical corner and point the same way.
    extrinsics_3d.png              3D picture of the target and both cameras

THE IDEA
World coordinates: the target lies flat, so every known point has z = 0, the
origin is its first point, x and y run along its edges, z points up.
We know each point's world position X (meters) and we measure its pixel u.
The camera model says  u = K * distort( R X + t ).  K and dist are already
known; solvePnP ("Perspective-n-Point") finds the rotation R and translation t
that make the predicted pixels match the measured ones best (least squares).
  - R (3x3): rows = the camera's right / down / forward directions, written
    in world coordinates.  t = where the world origin is, in camera coordinates.
  - The camera's position in the world: X_cam = R X + t is zero at the camera
    center, so  X = -R^T t  =  C.  (R^T undoes R because R is a rotation.)
"""
import argparse
import datetime
import json
import os
import sys

os.environ.setdefault("OPENCV_OPENCL_RUNTIME", "disabled")  # quiet OpenCL warnings on the Mac

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PATTERN = (7, 7)            # inner corners of the real chessboard
SQUARE = 0.030              # meters
TABLE = [1.05, 0.55]        # dot-to-dot length (x), width (y), meters; set with --size
AXIS_LEN = 0.10             # drawn axes length, meters


# ------------------------------------------------------------- the target --
def board_world():
    """Corner k = (row, col) of the 7x7 grid sits at (col*sq, row*sq, 0)."""
    cols, rows = PATTERN
    pts = np.zeros((cols * rows, 3), np.float64)
    pts[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * SQUARE
    return pts


def table_world():
    L, W = TABLE
    return np.array([[0, 0, 0], [L, 0, 0], [L, W, 0], [0, W, 0]], np.float64)


def find_board(gray):
    """Chessboard corners (same detector chain as calibrate.py), refined."""
    sb = getattr(cv2, "findChessboardCornersSB", None)
    base = cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_EXHAUSTIVE
    boosted = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(gray)
    corners = None
    for img in (gray, boosted):
        for flags in (base | cv2.CALIB_CB_ACCURACY, base):
            found, c = sb(img, PATTERN, flags=flags)
            if found:
                corners = c
                break
        if corners is None:
            found, c = cv2.findChessboardCorners(
                img, PATTERN, flags=cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE)
            corners = c if found else None
        if corners is not None:
            break
    if corners is None:
        return None
    corners = corners.reshape(-1, 2).astype(np.float32)
    # cornerSubPix refines each corner to ~0.1 px. Its search window must be
    # smaller than one square IN THE IMAGE: a board on the floor 1-2 m away
    # can have squares only ~10 px wide, so size the window from the data.
    cols, _ = PATTERN
    square_px = np.median(np.linalg.norm(np.diff(corners.reshape(-1, cols, 2), axis=1), axis=2))
    half = int(np.clip(square_px * 0.3, 2, 5))
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    corners = cv2.cornerSubPix(gray, corners.reshape(-1, 1, 2), (half, half), (-1, -1), crit)
    print(f"  board found: squares ~{square_px:.1f} px wide in the image "
          f"(subpixel window {2 * half + 1} px)")
    return corners.reshape(-1, 2)


def rotate_grid(corners, degrees):
    """The 7x7 board looks the same turned 90 deg, so the detector may start
    counting at any of its 4 corners. Rotating the grid of detected corners
    by 90/180/270 deg moves which physical corner is "first" (= the origin)."""
    cols, rows = PATTERN
    g = corners.reshape(rows, cols, 2)
    return np.rot90(g, k=degrees // 90).reshape(-1, 2).copy()


def transpose_grid(corners):
    """Swap rows and columns: same origin corner, x and y exchanged.
    Used when the detected order is a MIRROR image of the world (then z
    would point down into the floor and the camera would come out below it)."""
    cols, rows = PATTERN
    return corners.reshape(rows, cols, 2).transpose(1, 0, 2).reshape(-1, 2).copy()


# ----------------------------------------------------------- table clicks --
def refine_dot(gray, u, v):
    """Move a click onto the center of the nearby dark dot (Sharpie).
    Inside a window around the click: threshold 'clearly darker than the white
    paper', erase thin lines (the court lines touching the dot) with a small
    'opening' (shrink then grow back: 1-2 px lines vanish, blobs survive),
    take the dark blob nearest the click and return its center of mass.
    The window starts small and grows until the whole blob fits inside it
    (near dots can be 40+ px wide, far ones 4 px tall).
    Falls back to the raw click if nothing dot-like is there."""
    h, w = gray.shape
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    for r in (15, 30, 50):
        x0, y0 = max(int(u) - r, 0), max(int(v) - r, 0)
        x1, y1 = min(int(u) + r + 1, w), min(int(v) + r + 1, h)
        win = gray[y0:y1, x0:x1]
        if win.size < 25:                       # click at/over the image border
            return u, v, False
        dark, paper = int(win.min()), int(np.percentile(win, 90))
        if paper - dark < 25:                   # no real contrast: not a dot
            return u, v, False
        mask = (win < (dark + paper) / 2).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        n, lab, stats, cents = cv2.connectedComponentsWithStats(mask)
        best, best_d = None, 1e9
        for i in range(1, n):
            if stats[i, cv2.CC_STAT_AREA] < 6:
                continue
            d = np.hypot(cents[i, 0] + x0 - u, cents[i, 1] + y0 - v)
            if d < best_d:
                best, best_d = i, d
        if best is None or best_d > r:
            return u, v, False
        bx, by, bw, bh = stats[best, :4]
        # Blob cut off by the window edge (and not by the image edge)? Grow the window.
        cut = ((bx == 0 and x0 > 0) or (by == 0 and y0 > 0) or
               (bx + bw == x1 - x0 and x1 < w) or (by + bh == y1 - y0 and y1 < h))
        if not cut:
            return cents[best, 0] + x0, cents[best, 1] + y0, True
    return u, v, False


def click_points(img, cam):
    """Window: click the 4 dots in order. Backspace = undo, Enter = done, Esc = quit.
    A 4x magnifier follows the mouse, to hit the dot centers precisely."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    names = ['the "1" dot', "next dot around", "next dot around", "last dot"]
    pts, mouse = [], [0, 0]
    win = f"camera {cam}: click the table dots"

    def on_mouse(event, x, y, flags, param):
        mouse[:] = [x, y]
        if event == cv2.EVENT_LBUTTONDOWN and len(pts) < 4:
            ru, rv, ok = refine_dot(gray, x, y)
            pts.append((ru, rv))
            print(f"  {names[len(pts) - 1]}: click ({x}, {y}) -> "
                  f"{'dot center' if ok else 'raw click (no dot found)'} ({ru:.1f}, {rv:.1f})")

    cv2.namedWindow(win)
    cv2.setMouseCallback(win, on_mouse)
    print(f'camera {cam}: click the "1" dot first, then the other 3 going around the table '
          "(either direction). Backspace = undo, Enter = done.")
    while True:
        show = img.copy()
        for i, (u, v) in enumerate(pts):
            cv2.circle(show, (int(round(u)), int(round(v))), 6, (0, 0, 255), 2)
            cv2.putText(show, str(i + 1), (int(u) + 8, int(v) - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        msg = f"next: {names[len(pts)]}" if len(pts) < 4 else "Enter = accept, Backspace = undo"
        cv2.putText(show, msg, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4)
        cv2.putText(show, msg, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        # Magnifier: 40x40 px around the mouse, blown up 4x, top-right corner.
        x, y = mouse
        pad = cv2.copyMakeBorder(img, 20, 20, 20, 20, cv2.BORDER_CONSTANT)
        zoom = cv2.resize(pad[y:y + 40, x:x + 40], (160, 160), interpolation=cv2.INTER_NEAREST)
        cv2.line(zoom, (80, 70), (80, 90), (0, 255, 255), 1)
        cv2.line(zoom, (70, 80), (90, 80), (0, 255, 255), 1)
        show[0:160, -160:] = zoom
        cv2.imshow(win, show)
        key = cv2.waitKey(20) & 0xFF
        if key in (8, 127) and pts:
            pts.pop()
        elif key in (13, 10) and len(pts) == 4:
            break
        elif key == 27:
            cv2.destroyWindow(win)
            raise SystemExit("cancelled")
    cv2.destroyWindow(win)
    cv2.waitKey(1)
    return np.array(pts, np.float64)


# ------------------------------------------------------------------ solve --
def solve(world, pix, K, dist, planar4=False):
    """solvePnP: find R, t so that projecting the world points lands on the pixels.
    With exactly 4 points on one plane, IPPE is the right solver (made for
    flat targets); with many points the default iterative solver is fine."""
    flag = cv2.SOLVEPNP_IPPE if planar4 else cv2.SOLVEPNP_ITERATIVE
    ok, rvec, tvec = cv2.solvePnP(world, pix.reshape(-1, 1, 2), K, dist, flags=flag)
    if not ok:
        raise SystemExit("solvePnP failed")
    # Polish with Levenberg-Marquardt (a few more least-squares steps).
    rvec, tvec = cv2.solvePnPRefineLM(world, pix.reshape(-1, 1, 2), K, dist, rvec, tvec)
    # Rodrigues: rvec is a compact rotation (axis * angle); turn it into the 3x3 R.
    R, _ = cv2.Rodrigues(rvec)
    C = (-R.T @ tvec).ravel()
    proj, _ = cv2.projectPoints(world, rvec, tvec, K, dist)
    err = np.linalg.norm(proj.reshape(-1, 2) - pix.reshape(-1, 2), axis=1)
    return rvec, tvec, R, C, err


def draw_axes(img, K, dist, rvec, tvec, world, pix, cam, label):
    out = img.copy()
    for u, v in pix.reshape(-1, 2):
        cv2.circle(out, (int(round(u)), int(round(v))), 3, (0, 255, 255), -1)
    # Outline of the target, reprojected through the solved pose (should sit on it).
    outline = world if len(world) == 4 else world[[0, PATTERN[0] - 1, -1, -PATTERN[0]]]
    o, _ = cv2.projectPoints(outline, rvec, tvec, K, dist)
    cv2.polylines(out, [o.reshape(-1, 2).astype(np.int32)], True, (255, 0, 255), 1)
    # drawFrameAxes projects the origin and the 3 axis tips: x red, y green, z blue.
    cv2.drawFrameAxes(out, K, dist, rvec, tvec, AXIS_LEN, 3)
    o0, _ = cv2.projectPoints(np.zeros((1, 3)), rvec, tvec, K, dist)
    u0, v0 = o0.ravel().astype(int)
    cv2.putText(out, "origin", (u0 + 8, v0 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(out, f"camera {cam}  {label}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (255, 255, 255), 2)
    return out


def do_camera(cam, args):
    calib_path = os.path.join(args.dir, f"cam_{cam}.json")
    img_path = os.path.join(args.dir, f"extrinsic_{cam}.jpg")
    with open(calib_path) as f:
        calib = json.load(f)
    K, dist = np.array(calib["K"]), np.array(calib["dist"])
    img = cv2.imread(img_path)
    if img is None:
        raise SystemExit(f"can't read {img_path} (copy it from the Pi with scp)")
    h, w = img.shape[:2]
    if [w, h] != calib["image_size"]:
        raise SystemExit(f"{img_path} is {w}x{h} but cam_{cam} was calibrated at "
                         f"{calib['image_size']}: same resolution needed")
    print(f"\n=== camera {cam} ===")

    if args.target == "board":
        world = board_world()
        pix = find_board(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
        if pix is None:
            raise SystemExit(f"  no {PATTERN[0]}x{PATTERN[1]} chessboard found in {img_path}")
        rot = getattr(args, f"rotate_{cam}")
        if rot:
            pix = rotate_grid(pix, rot)
            print(f"  corner order rotated {rot} deg")
        rvec, tvec, R, C, err = solve(world, pix, K, dist)
        if C[2] < 0:
            # Mirrored order -> camera "under the floor". Swap x and y, solve again.
            pix = transpose_grid(pix)
            rvec, tvec, R, C, err = solve(world, pix, K, dist)
            print("  detected order was mirrored (camera came out below the floor): "
                  "swapped x and y")
        label = f"board, rotate {rot}"
    else:
        clicks_path = os.path.join(args.dir, f"extrinsic_clicks_{cam}.json")
        world = table_world()
        if os.path.exists(clicks_path) and not args.reclick:
            with open(clicks_path) as f:
                pix = np.array(json.load(f)["pixels"], np.float64)   # already in origin, +x, diag, +y order
            print(f"  using saved clicks from {os.path.basename(clicks_path)} (--reclick to redo)")
            rvec, tvec, R, C, err = solve(world, pix, K, dist, planar4=True)
        else:
            clicks = click_points(img, cam)
            # clicks[0] = the "1" dot = world (0, W). Going around one way the
            # next dots are (L, W), (L, 0), (0, 0); the other way (0, 0), (L, 0), (L, W).
            # Reorder the clicks to the world order origin, +x, diagonal, +y for both
            # guesses, solve both, keep the one with the camera above the table.
            options = {"long edge first": clicks[[3, 2, 1, 0]], "short edge first": clicks[[1, 2, 3, 0]]}
            results = {}
            for name, p in options.items():
                rv, tv, R_, C_, e_ = solve(world, p, K, dist, planar4=True)
                results[name] = (p, rv, tv, R_, C_, e_)
                print(f"  if you went around via the {name}: camera height {C_[2]:+.3f} m, "
                      f"error {e_.mean():.2f} px")
            ok = {k: v for k, v in results.items() if v[4][2] > 0}
            if not ok:
                raise SystemExit("  both directions put the camera below the table: "
                                 "check the dots were clicked going around the table")
            name = min(ok, key=lambda k: ok[k][5].mean())
            pix, rvec, tvec, R, C, err = ok[name]
            print(f"  -> you went around via the {name}")
            with open(clicks_path, "w") as f:
                json.dump({"pixels": pix.tolist(), "order": "origin, +x, diagonal, +y",
                           "clicked": clicks.tolist(), "clicked_order": '"1" dot first, then around'},
                          f, indent=2)
        label = "table dots"

    print("  R (rows = camera right / down / forward, in world coordinates):")
    for row in R:
        print("    [" + "  ".join(f"{x:+.4f}" for x in row) + "]")
    print("  t (world origin seen from the camera, m):", np.round(tvec.ravel(), 4))
    print(f"  camera position C = -R^T t: x {C[0]:+.3f}  y {C[1]:+.3f}  z {C[2]:+.3f} m")
    print(f"  distance from origin {np.linalg.norm(C):.3f} m, height above the "
          f"{'floor/board' if args.target == 'board' else 'table'} {C[2]:.3f} m")
    fwd = R[2]   # 3rd row of R = forward (optical axis) in world coordinates
    tilt = np.degrees(np.arcsin(-fwd[2]))
    print(f"  looking {tilt:.1f} deg downward, heading {np.degrees(np.arctan2(fwd[1], fwd[0])):.1f} deg "
          "(0 = +x, 90 = +y)")
    print(f"  reprojection error: mean {err.mean():.3f} px, max {err.max():.3f} px")
    if err.max() > 2:
        print("  WARNING: max error > 2 px: a point was mis-clicked, the click ORDER differs\n"
              "  from the other camera, or --size doesn't match the real dot distances")

    out = draw_axes(img, K, dist, rvec, tvec, world, pix, cam, label)
    axes_path = os.path.join(args.dir, f"extrinsic_{cam}_axes.jpg")
    cv2.imwrite(axes_path, out)
    print("  saved", os.path.relpath(axes_path))

    calib.update({
        "rvec": rvec.ravel().tolist(),
        "R": R.tolist(),
        "t": tvec.ravel().tolist(),
        "C": C.tolist(),
        "extrinsics": {"target": label, "reproj_mean_px": float(err.mean()),
                       "reproj_max_px": float(err.max()),
                       "world": "origin at target point 1, x/y along its edges, z up, meters",
                       "date": datetime.date.today().isoformat(),
                       **({"court_m": list(TABLE)} if label.startswith("table") else {})},
    })
    with open(calib_path, "w") as f:
        json.dump(calib, f, indent=2)
    print("  saved R, t into", os.path.relpath(calib_path))
    return {"cam": cam, "K": K, "dist": dist, "R": R, "C": C, "size": (w, h)}


# ------------------------------------------------------------------- plot --
def plot_3d(cams, args):
    import matplotlib
    if args.no_show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(projection="3d")
    if args.target == "board":
        L = Wd = SQUARE * (PATTERN[0] - 1)
    else:
        L, Wd = TABLE
    rect = np.array([[0, 0, 0], [L, 0, 0], [L, Wd, 0], [0, Wd, 0], [0, 0, 0]])
    ax.plot(*rect.T, "k-", lw=2)
    ax.plot_trisurf([0, L, L, 0], [0, 0, Wd, Wd], [0, 0, 0, 0], color="0.85", alpha=0.6)
    for vec, col in ((np.array([1, 0, 0]), "r"), (np.array([0, 1, 0]), "g"), (np.array([0, 0, 1]), "b")):
        ax.quiver(0, 0, 0, *(vec * AXIS_LEN), color=col)

    far = max(np.linalg.norm(c["C"]) for c in cams)
    depth = 0.12 * far                  # frustum drawn this far in front of the camera
    pts = [rect]
    for c, color in zip(cams, ("tab:blue", "tab:orange")):
        w, h = c["size"]
        # Rays through the 4 image corners: undistort the pixel -> normalized
        # (x/z, y/z) -> direction (x, y, 1) in camera coords -> R^T to world.
        corners = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float64).reshape(-1, 1, 2)
        norm = cv2.undistortPoints(corners, c["K"], c["dist"]).reshape(-1, 2)
        dirs = np.column_stack([norm, np.ones(4)]) @ c["R"]     # = (R^T d) for each row
        # Each direction has forward component 1, so "depth * dirs" puts all 4
        # tips on one flat rectangle 'depth' meters in front of the camera.
        tips = c["C"] + depth * dirs
        for tp in tips:
            ax.plot(*np.array([c["C"], tp]).T, color=color, lw=1)
        ax.plot(*np.vstack([tips, tips[:1]]).T, color=color, lw=1.5)
        fwd = c["R"][2]
        ax.quiver(*c["C"], *(fwd * depth * 2.5), color=color, lw=2)
        ax.scatter(*c["C"], color=color, s=60)
        # Dashed drop line to z = 0: makes the height readable in a 3D view.
        ax.plot([c["C"][0]] * 2, [c["C"][1]] * 2, [0, c["C"][2]], color=color, ls="--", lw=1)
        ax.scatter(c["C"][0], c["C"][1], 0, color=color, s=15, marker="x")
        ax.text(*c["C"], f"  {c['cam']}", color=color, fontsize=12, weight="bold")
        pts += [c["C"][None], tips]

    # Equal axis scales: same meters per unit in x, y and z.
    allp = np.vstack(pts)
    lo, hi = allp.min(0), allp.max(0)
    mid, half = (lo + hi) / 2, (hi - lo).max() / 2
    ax.set_xlim(mid[0] - half, mid[0] + half)
    ax.set_ylim(mid[1] - half, mid[1] + half)
    ax.set_zlim(max(mid[2] - half, -0.05), max(mid[2] - half, -0.05) + 2 * half)
    ax.set_box_aspect((1, 1, 1))
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)"); ax.set_zlabel("z (m)")
    ax.set_title("target on the floor/table + both cameras (arrow = viewing direction)")
    path = os.path.join(args.dir, "extrinsics_3d.png")
    fig.savefig(path, dpi=120)
    print("\nsaved", os.path.relpath(path))
    if not args.no_show:
        plt.show()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", choices=["board", "table"], default="board")
    ap.add_argument("--cams", nargs="+", default=["A", "B"])
    ap.add_argument("--rotate-A", type=int, choices=[0, 90, 180, 270], default=0)
    ap.add_argument("--rotate-B", type=int, choices=[0, 90, 180, 270], default=0,
                    help="rotate B's corner order until its origin + x axis match A's")
    ap.add_argument("--reclick", action="store_true", help="table: click the dots again")
    ap.add_argument("--size", nargs=2, type=float, metavar=("LENGTH", "WIDTH"),
                    help="table: measured dot-to-dot distances in meters (default: the home measurements, ./go.sh measure home)")
    ap.add_argument("--dir", default=HERE, help="folder with cam_*.json + extrinsic_*.jpg")
    ap.add_argument("--no-show", action="store_true", help="save the 3D plot, don't open it")
    args = ap.parse_args()
    if args.size:
        TABLE[:] = args.size
    elif args.target == "table" and os.path.abspath(args.dir) == HERE:
        sys.path.insert(0, os.path.join(os.path.dirname(HERE), "mac"))
        import places
        TABLE[:] = places.load("home")["court"]
    print(f"table dots: {TABLE[0]:.3f} x {TABLE[1]:.3f} m" if args.target == "table" else "")

    cams = [do_camera(c, args) for c in args.cams]

    if len(cams) == 2:
        a, b = cams
        base = np.linalg.norm(a["C"] - b["C"])
        # Angle between the two cameras' lines of sight to the origin: the
        # bigger (up to ~90 deg), the better triangulation pins down depth.
        ra, rb = -a["C"] / np.linalg.norm(a["C"]), -b["C"] / np.linalg.norm(b["C"])
        ang = np.degrees(np.arccos(np.clip(ra @ rb, -1, 1)))
        print(f"\ndistance between the cameras (baseline): {base:.3f} m")
        print(f"angle between their lines of sight at the origin: {ang:.1f} deg")
        print("NOW CHECK the two *_axes.jpg images: same physical origin corner, "
              "red x along the same edge in both?")
        if args.target == "board":
            print("If not, rerun with --rotate-B 90 (or 180, 270) until they match.")
    plot_3d(cams, args)


if __name__ == "__main__":
    main()
