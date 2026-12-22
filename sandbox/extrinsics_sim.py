#!/usr/bin/env python3
"""Test calibration/extrinsics.py on fake photos from cameras whose pose we KNOW.
(Sandbox: not official code.)

    python3 sandbox/extrinsics_sim.py            # board + table, compare with truth
    python3 sandbox/extrinsics_sim.py --click-noise 2

Scene (table coordinates: origin at a table corner dot, x along the 105 cm
edge, y along the 55 cm edge, z up): a gray floor-level plane, the light
table top with 4 black dots at its corners, and the 7x7-inner-corner 30 mm
chessboard lying on it. Cameras use the REAL K + dist of A and B.
The plane z = 0 is drawn with a homography (pixel ~ K [r1 r2 t] (x, y, 1)),
then the lens distortion is added with remap (same trick as calib_sim.py).
Everything goes to sandbox/extr_sim/ (the real calibration files are untouched).
"""
import argparse
import json
import os
import shutil
import subprocess
import sys

os.environ.setdefault("OPENCV_OPENCL_RUNTIME", "disabled")
import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(HERE, "extr_sim")
sys.path.insert(0, os.path.join(ROOT, "calibration"))
import extrinsics as ex  # noqa: E402  (for refine_dot)

MM = 1000                     # texture pixels per meter (1 mm per pixel)
X0, Y0, X1, Y1 = -0.30, -0.30, 1.35, 0.85     # textured area, meters
BOARD_AT = np.array([0.45, 0.12])             # board's first inner corner on the table
TABLE_L, TABLE_W = ex.TABLE
# True camera centers (table coords) and where they look.
CAMS = {"A": (np.array([-0.55, -0.60, 0.85]), np.array([0.55, 0.30, 0.0])),
        "B": (np.array([1.60, -0.55, 0.80]), np.array([0.50, 0.30, 0.0]))}


def look_at(C, target):
    """R whose rows are the camera's right, down, forward in world coords."""
    f = (target - C) / np.linalg.norm(target - C)
    r = np.cross(f, [0, 0, 1]); r /= np.linalg.norm(r)
    d = np.cross(f, r)
    return np.vstack([r, d, f])


def texture():
    w, h = int((X1 - X0) * MM), int((Y1 - Y0) * MM)
    tex = np.full((h, w), 90, np.uint8)                       # floor
    px = lambda x, y: (int(round((x - X0) * MM)), int(round((y - Y0) * MM)))
    cv2.rectangle(tex, px(-0.02, -0.02), px(TABLE_L + 0.02, TABLE_W + 0.02), 205, -1)  # table top
    sq = ex.SQUARE
    bx, by = BOARD_AT
    cv2.rectangle(tex, px(bx - 2 * sq, by - 2 * sq), px(bx + 8 * sq, by + 8 * sq), 250, -1)
    for i in range(8):
        for j in range(8):
            if (i + j) % 2 == 0:
                cv2.rectangle(tex, px(bx + (i - 1) * sq, by + (j - 1) * sq),
                              px(bx + i * sq, by + j * sq), 15, -1)
    for x, y in [(0, 0), (TABLE_L, 0), (TABLE_L, TABLE_W), (0, TABLE_W)]:
        cv2.circle(tex, px(x, y), 8, 10, -1)                   # 16 mm Sharpie dots
    # Smooth the 1 mm texture a little: warpPerspective samples it without
    # anti-aliasing, so far-away small things (dots) could vanish between samples.
    tex = cv2.GaussianBlur(tex, (0, 0), 2.5)
    # texture pixel -> world (x, y, 1)
    A = np.array([[1 / MM, 0, X0], [0, 1 / MM, Y0], [0, 0, 1]])
    return tex, A


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--click-noise", type=float, default=0.7, help="px, for the table clicks")
    ap.add_argument("--board-closer", type=float, default=0.45,
                    help="board test: cameras moved to this fraction of their distance "
                         "to the board (a 30 mm square is too small to detect from far)")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    tex, A = texture()
    truth = render(tex, A, CAMS, args.click_noise)

    run = lambda *a: subprocess.run([sys.executable, os.path.join(ROOT, "calibration", "extrinsics.py"),
                                     "--dir", OUT, "--no-show", *a], check=True)

    print("\n##### TABLE target #####", flush=True)
    run("--target", "table")
    print("\n=== truth vs found (table coordinates) ===")
    for cam in CAMS:
        C = np.array(json.load(open(os.path.join(OUT, f"cam_{cam}.json")))["C"])
        print(f"  {cam}: true {truth[cam]}  found {np.round(C, 4)}  "
              f"error {1000 * np.linalg.norm(C - truth[cam]):.1f} mm")

    print("\n##### BOARD target (same cameras) #####", flush=True)
    r = subprocess.run([sys.executable, os.path.join(ROOT, "calibration", "extrinsics.py"),
                        "--dir", OUT, "--no-show", "--target", "board"])
    if r.returncode:
        print("  -> as expected from this far: squares too small to detect.")

    centre = np.array([*(BOARD_AT + 3 * ex.SQUARE), 0])
    near = {cam: (centre + args.board_closer * (C - centre), centre) for cam, (C, _) in CAMS.items()}
    print(f"\n##### BOARD target, cameras at {args.board_closer:.0%} of the distance #####", flush=True)
    truth = render(tex, A, near, args.click_noise)
    run("--target", "board")
    print("\n=== truth vs found (board coordinates; origin = whichever corner was picked) ===")
    sq6 = ex.SQUARE * 6
    for cam in CAMS:
        C = np.array(json.load(open(os.path.join(OUT, f"cam_{cam}.json")))["C"])
        c = truth[cam] - [*BOARD_AT, 0]     # relative to the board's corner (0,0)
        # The 4 possible origins / axis directions of the symmetric board:
        cands = {"corner (0,0)": [c[0], c[1]], "corner (6,0)": [c[1], sq6 - c[0]],
                 "corner (6,6)": [sq6 - c[0], sq6 - c[1]], "corner (0,6)": [sq6 - c[1], c[0]]}
        name, xy = min(cands.items(), key=lambda kv: np.hypot(*(np.array(kv[1]) - C[:2])))
        true_b = np.array([*xy, c[2]])
        print(f"  {cam}: origin picked = board {name}; true {np.round(true_b, 4)}  "
              f"found {np.round(C, 4)}  error {1000 * np.linalg.norm(C - true_b):.1f} mm")


def render(tex, A, cams, click_noise):
    """Fake photo per camera (+ fake clicks on the dots). Returns true centers."""
    rng = np.random.default_rng(3)
    truth = {}
    for cam, (C, target) in cams.items():
        calib = json.load(open(os.path.join(ROOT, "calibration", f"cam_{cam}.json")))
        calib = {k: calib[k] for k in ("camera", "image_size", "K", "dist")}  # intrinsics only
        json.dump(calib, open(os.path.join(OUT, f"cam_{cam}.json"), "w"), indent=2)
        K, dist = np.array(calib["K"]), np.array(calib["dist"])
        W, H = calib["image_size"]
        R = look_at(C, target)
        t = -R @ C
        Hm = K @ np.column_stack([R[:, 0], R[:, 1], t]) @ A
        pin = cv2.warpPerspective(tex, Hm, (W, H), borderValue=60)
        uu, vv = np.meshgrid(np.arange(W), np.arange(H))
        p = np.stack([uu, vv], -1).reshape(-1, 1, 2).astype(np.float32)
        und = cv2.undistortPoints(p, K, dist, P=K).reshape(H, W, 2).astype(np.float32)
        img = cv2.remap(pin, und[..., 0], und[..., 1], cv2.INTER_LINEAR)
        img = cv2.GaussianBlur(img, (3, 3), 0)
        img = np.clip(img + rng.normal(0, 2, img.shape), 0, 255).astype(np.uint8)
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        cv2.imwrite(os.path.join(OUT, f"extrinsic_{cam}.jpg"), img)
        # True dot pixels -> fake "clicks" (a bit off), and a refine_dot check.
        dots, _ = cv2.projectPoints(ex.table_world(), cv2.Rodrigues(R)[0], t, K, dist)
        dots = dots.reshape(-1, 2)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        moved = [np.hypot(*(np.array(ex.refine_dot(gray, u + 4, v - 3)[:2]) - (u, v)))
                 for u, v in dots]
        print(f"camera {cam}: dot refine from a click 5 px off -> "
              f"{np.round(moved, 2)} px from the true center")
        clicks = dots + rng.normal(0, click_noise, dots.shape)
        json.dump({"pixels": clicks.tolist()},
                  open(os.path.join(OUT, f"extrinsic_clicks_{cam}.json"), "w"))
        truth[cam] = C
    return truth


if __name__ == "__main__":
    main()
