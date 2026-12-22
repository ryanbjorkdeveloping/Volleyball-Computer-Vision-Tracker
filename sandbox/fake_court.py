#!/usr/bin/env python3
"""NOT official: render a fake beach-court photo through a real camera model,
from a KNOWN camera pose, to test mac/court_detect.py.

    python3 sandbox/fake_court.py                # renders + tests both cameras
    python3 sandbox/fake_court.py --color white  # white tape instead of blue
Images go to sandbox/fake_court_A.jpg / _B.jpg.
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "mac"))
import court_detect as cd  # noqa: E402

L, W, TAPE = 16.0, 8.0, 0.05
X0, Y0, RES = -8.0, -8.0, 0.01          # texture: world (X0, Y0) at pixel 0, 1 cm per pixel


def look_at(C, target):
    f = np.asarray(target, float) - C
    f /= np.linalg.norm(f)
    r = np.cross(f, [0, 0, 1.0]); r /= np.linalg.norm(r)
    return np.vstack([r, np.cross(f, r), f])


def make_texture(color, rng):
    w, h = int((L + 16) / RES), int((W + 16) / RES)
    sand = np.zeros((h, w, 3), np.float32)
    sand[:] = (150, 190, 215)                                 # BGR beige
    noise = cv2.GaussianBlur(rng.normal(0, 1, (h // 8, w // 8)).astype(np.float32), (0, 0), 3)
    sand += cv2.resize(noise, (w, h))[..., None] * 25        # big soft brightness patches
    sand += rng.normal(0, 6, (h, w, 1)).astype(np.float32)   # grain
    for _ in range(400):                                      # footprints / dug sand
        x, y = rng.integers(0, w), rng.integers(0, h)
        cv2.ellipse(sand, (int(x), int(y)), (int(rng.integers(6, 18)), int(rng.integers(10, 25))),
                    float(rng.uniform(0, 180)), 0, 360, (120, 160, 185), -1)
    tape = {"blue": (170, 90, 30), "white": (235, 240, 240), "red": (40, 40, 200)}[color]
    def wx(x): return int(round((x - X0) / RES))
    def wy(y): return int(round((y - Y0) / RES))
    t = int(TAPE / RES)
    for (xa, ya, xb, yb) in ((0, 0, L, TAPE), (0, W - TAPE, L, W), (0, 0, TAPE, W), (L - TAPE, 0, L, W)):
        cv2.rectangle(sand, (wx(xa), wy(ya)), (wx(xb) - 1, wy(yb) - 1), tape, -1)
    for _ in range(3):                                        # sand blown over the tape here and there
        x, y = rng.uniform(0, L), rng.choice([0.02, W - 0.02])
        cv2.circle(sand, (wx(x), wy(y)), int(rng.integers(5, 12)), (150, 190, 215), -1)
    del t
    return np.clip(sand, 0, 255).astype(np.uint8)


def render(tex, calib, R, C, rng, scale=2):
    K, dist = np.array(calib["K"]), np.array(calib["dist"])
    w, h = calib["image_size"]
    us, vs = np.meshgrid(np.arange(w * scale) / scale, np.arange(h * scale) / scale)
    pix = np.stack([us, vs], -1).reshape(-1, 1, 2).astype(np.float64)
    n = cv2.undistortPoints(pix, K, dist).reshape(-1, 2)
    d = np.column_stack([n, np.ones(len(n))]) @ R             # world ray directions
    t = np.where(d[:, 2] < -1e-6, -C[2] / np.where(d[:, 2] < -1e-6, d[:, 2], -1), -1)
    P = C + t[:, None] * d
    mx = ((P[:, 0] - X0) / RES).reshape(us.shape).astype(np.float32)
    my = ((P[:, 1] - Y0) / RES).reshape(us.shape).astype(np.float32)
    ground = (t > 0).reshape(us.shape) & (mx >= 0) & (my >= 0) & (mx < tex.shape[1]) & (my < tex.shape[0])
    img = cv2.remap(tex, mx, my, cv2.INTER_LINEAR, borderValue=(150, 190, 215))
    sky = np.zeros_like(img); sky[:] = (235, 200, 150)
    img = np.where(ground[..., None], img, sky)
    img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
    # two "players": dark-ish blobs standing on the court
    for X in ([5.0, 3.0], [11.0, 5.5]):
        foot, head = np.array([*X, 0.0]), np.array([*X, 1.85])
        rv, _ = cv2.Rodrigues(R)
        p, _ = cv2.projectPoints(np.array([foot, head]), rv, -R @ C, K, dist)
        (u0, v0), (u1, v1) = p.reshape(-1, 2)
        wpx = max(int(abs(v0 - v1) * 0.25), 2)
        cv2.line(img, (int(u0), int(v0)), (int(u1), int(v1)), (60, 90, 140), wpx)
        cv2.circle(img, (int(u1), int(v1)), max(wpx // 2, 2), (70, 110, 170), -1)
    img = np.clip(img.astype(np.float32) + rng.normal(0, 3, img.shape), 0, 255).astype(np.uint8)
    return img


POSES = {"A": ([-2.5, -2.5, 2.2], [8, 4, 0.5]), "B": ([18.5, -2.5, 2.2], [8, 4, 0.5])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--color", default="blue", choices=["blue", "white", "red"])
    args = ap.parse_args()
    rng = np.random.default_rng(3)
    tex = make_texture(args.color, rng)
    L_in, W_in = L - TAPE, W - TAPE      # detector finds tape CENTERS: 2.5 cm inside the outer edge
    for cam, (C, target) in POSES.items():
        with open(os.path.join(ROOT, "calibration", f"cam_{cam}.json")) as f:
            calib = json.load(f)
        C = np.array(C, float)
        R = look_at(C, target)
        img = render(tex, calib, R, C, rng)
        path = os.path.join(ROOT, "sandbox", f"fake_court_{cam}.jpg")
        cv2.imwrite(path, img)
        K, dist = np.array(calib["K"]), np.array(calib["dist"])
        res = cd.detect_court(img, K, dist, (L, W), color="auto")
        rv, _ = cv2.Rodrigues(R)
        true_c = np.array([[TAPE / 2, TAPE / 2, 0], [L - TAPE / 2, TAPE / 2, 0],
                           [L - TAPE / 2, W - TAPE / 2, 0], [TAPE / 2, W - TAPE / 2, 0]])
        tp, _ = cv2.projectPoints(true_c, rv, -R @ C, K, dist)
        tp = tp.reshape(-1, 2)
        print(f"camera {cam}: {res['n_lines']} lines found", end="")
        if res["corners"] is None:
            print(" -> NO COURT FOUND")
            continue
        found = np.array(res["corners"])
        d = [np.min(np.linalg.norm(tp - p, axis=1)) for p in found]
        print(f", court found (score {res['score']:.2f}, shape ratio {res['shape_ratio']:.2f})")
        print("  corner error vs truth (px):", " ".join(f"{x:.2f}" for x in d))
        # which found corner is the true origin (0,0)? mark it and solve
        marked = int(np.argmin(np.linalg.norm(found - tp[0], axis=1)))
        sol = cd.orient_and_solve(found, marked, (L_in, W_in), K, dist)
        print(f"  pose: camera at ({sol['C'][0] + TAPE / 2:.3f}, {sol['C'][1] + TAPE / 2:.3f}, "
              f"{sol['C'][2]:.3f}) vs true ({C[0]}, {C[1]}, {C[2]}); origin rule: {sol['origin_rule']}; "
              f"error {sol['err'].mean():.2f} px")


if __name__ == "__main__":
    main()
