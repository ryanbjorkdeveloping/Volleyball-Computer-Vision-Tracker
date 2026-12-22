#!/usr/bin/env python3
"""Fake calibration photos from a camera we KNOW, to test calibration/calibrate.py.
(Sandbox: not official code.)

Run from the project folder:
    python3 sandbox/calib_sim.py                 # 40 photos, then calibrate them
    python3 sandbox/calib_sim.py --n 10          # fewer photos: how much worse?
    python3 sandbox/calib_sim.py --k1 -0.4       # stronger barrel distortion
    python3 sandbox/calib_sim.py --center-only   # board never near the edges

It renders the 7x7-inner-corner, 30 mm chessboard at random poses through a
camera with a chosen K and distortion, saves calib_S_*.jpg to
sandbox/calib_sim_images/, runs calibrate.py on them, and compares the answer
with the truth. If the script works, the numbers should come back close.

How one fake photo is made:
  1. Board -> perfect pinhole image. A flat board (z = 0) seen by a pinhole
     camera is a homography: pixel ~ K [r1 r2 t] (x, y, 1). (r3 drops out
     because z = 0.) warpPerspective draws the board with it.
  2. Add lens distortion. For every pixel of the distorted output, ask
     undistortPoints "where would this pixel be in the perfect pinhole image?"
     and copy the color from there (remap).
"""
import argparse
import glob
import json
import os
import subprocess
import sys

os.environ.setdefault("OPENCV_OPENCL_RUNTIME", "disabled")
import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(HERE, "calib_sim_images")
W, H = 1152, 648          # same output size as the real Pis
SQUARE = 0.030            # meters
PX = 40                   # texture pixels per square (drawing detail only)


def board_texture():
    """8x8 squares (= 7x7 inner corners) with a one-square white border."""
    tex = np.full((10 * PX, 10 * PX), 255, np.uint8)
    for i in range(8):
        for j in range(8):
            if (i + j) % 2 == 0:
                tex[(j + 1) * PX:(j + 2) * PX, (i + 1) * PX:(i + 2) * PX] = 0
    # Texture pixel -> board meters, with the first inner corner as (0, 0).
    s = PX / SQUARE
    A = np.array([[1 / s, 0, -2 * PX / s], [0, 1 / s, -2 * PX / s], [0, 0, 1]])
    return tex, A


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40, help="photos to try")
    ap.add_argument("--fx", type=float, default=466)
    ap.add_argument("--cx", type=float, default=580)
    ap.add_argument("--cy", type=float, default=320)
    ap.add_argument("--k1", type=float, default=-0.25)
    ap.add_argument("--k2", type=float, default=0.08)
    ap.add_argument("--noise", type=float, default=2.0, help="pixel noise (gray levels)")
    ap.add_argument("--center-only", action="store_true",
                    help="keep the board near the image center")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    K = np.array([[args.fx, 0, args.cx], [0, args.fx, args.cy], [0, 0, 1.0]])
    dist = np.array([args.k1, args.k2, 0.001, -0.001, -0.01])

    tex, A = board_texture()
    # Lookup table: distorted pixel -> where it sits in the perfect pinhole image.
    uu, vv = np.meshgrid(np.arange(W), np.arange(H))
    pts = np.stack([uu, vv], -1).reshape(-1, 1, 2).astype(np.float32)
    und = cv2.undistortPoints(pts, K, dist, P=K).reshape(H, W, 2).astype(np.float32)

    os.makedirs(OUT, exist_ok=True)
    for f in glob.glob(os.path.join(OUT, "calib_S_*.jpg")):
        os.remove(f)

    rng = np.random.default_rng(args.seed)
    spread = 0.3 if args.center_only else 1.0
    for k in range(args.n):
        rvec = rng.normal(0, 0.5, 3)                     # random tilt
        t = np.array([rng.uniform(-0.35, 0.25) * spread,  # left/right (m)
                      rng.uniform(-0.2, 0.15) * spread,   # up/down (m)
                      rng.uniform(0.35, 0.7)])            # distance (m)
        R, _ = cv2.Rodrigues(rvec)
        Hm = K @ np.column_stack([R[:, 0], R[:, 1], t]) @ A
        pinhole = cv2.warpPerspective(tex, Hm, (W, H), borderValue=180)
        img = cv2.remap(pinhole, und[..., 0], und[..., 1], cv2.INTER_LINEAR)
        img = cv2.GaussianBlur(img, (3, 3), 0)           # a little lens blur
        img = np.clip(img + rng.normal(0, args.noise, img.shape), 0, 255).astype(np.uint8)
        cv2.imwrite(os.path.join(OUT, f"calib_S_{k:03d}.jpg"),
                    cv2.cvtColor(img, cv2.COLOR_GRAY2BGR))
    print(f"rendered {args.n} fake photos into {OUT}")
    print("(some will be skipped: random poses put the board partly off-screen)\n", flush=True)

    # Calibrate them with the real script, then compare.
    subprocess.run([sys.executable, os.path.join(ROOT, "calibration", "calibrate.py"),
                    "S", "--images", OUT, "--pattern", "7x7", "--square", str(SQUARE)],
                   check=True)
    res_path = os.path.join(ROOT, "calibration", "cam_S.json")
    with open(res_path) as f:
        res = json.load(f)
    Kf, df = np.array(res["K"]), res["dist"]
    print("\n=== truth vs calibrate.py ===")
    for name, true, got in [("fx", K[0, 0], Kf[0, 0]), ("fy", K[1, 1], Kf[1, 1]),
                            ("cx", K[0, 2], Kf[0, 2]), ("cy", K[1, 2], Kf[1, 2]),
                            ("k1", dist[0], df[0]), ("k2", dist[1], df[1])]:
        print(f"  {name}: true {true:9.4f}   found {got:9.4f}   diff {got - true:+.4f}")

    # Keep the real calibration folder clean: the fake results live in sandbox/.
    os.replace(res_path, os.path.join(HERE, "calib_sim_result.json"))
    os.replace(os.path.join(ROOT, "calibration", "undistort_S.jpg"),
               os.path.join(HERE, "calib_sim_undistort.jpg"))
    print("\nresults moved to sandbox/calib_sim_result.json and sandbox/calib_sim_undistort.jpg")


if __name__ == "__main__":
    main()
