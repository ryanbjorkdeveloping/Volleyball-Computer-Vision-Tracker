#!/usr/bin/env python3
"""NOT official: two fake Pis for testing mac/tracker.py without hardware.

A ball bounces over the table along a KNOWN path. Each fake camera free-runs
at its own frame rate and phase (like the real ones), projects the ball
through the REAL calibration (calibration/cam_A.json / cam_B.json, full lens
model), applies the rolling-shutter time, adds pixel noise and dropouts, and
sends {cam, frame_id, t, u, v, r} to UDP port 5005, exactly like
pi/ball_live.py --mac.

    python3 sandbox/fake_pis.py                  # run 10 s, then compare
    python3 sandbox/fake_pis.py --offset-ms 5    # B's clock 5 ms wrong

Run mac/tracker.py first (in another terminal); afterwards
    python3 sandbox/fake_pis.py --check mac/logs/track_....csv
compares the tracker's 3D points with the true path.
"""
import argparse
import json
import os
import socket
import time

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R_BALL, G, BOUNCE = 0.0335, 9.81, 0.75
PERIOD = 2.0
H, READOUT = 648, 1 / 56.0      # image height, rolling-shutter readout (s)


def truth(t):
    """Ball center at time t: a 2 s loop, rolling from x 0.15 to 1.0 with bounces."""
    s = t % PERIOD
    x = 0.15 + 0.85 * s / PERIOD
    y = 0.27 + 0.12 * np.sin(2 * np.pi * s / PERIOD)
    # bounces: up at 1.9 m/s, each bounce loses 25% of its speed
    vz, tt = 1.9, s
    while True:
        dur = 2 * vz / G
        if tt < dur or vz < 0.2:
            z = R_BALL + max(0.0, vz * tt - 0.5 * G * tt * tt)
            break
        tt -= dur
        vz *= BOUNCE
    return np.array([x, y, z])


def load(cam):
    with open(os.path.join(ROOT, "calibration", f"cam_{cam}.json")) as f:
        d = json.load(f)
    return dict(K=np.array(d["K"]), dist=np.array(d["dist"]),
                rvec=np.array(d["rvec"], float).reshape(3, 1), t=np.array(d["t"], float).reshape(3, 1))


def project(c, X):
    p, _ = cv2.projectPoints(X.reshape(1, 3), c["rvec"], c["t"], c["K"], c["dist"])
    return p.ravel()


def run(args):
    fam, _, _, _, dest = socket.getaddrinfo(args.host, 5005, type=socket.SOCK_DGRAM)[0]
    sock = socket.socket(fam, socket.SOCK_DGRAM)
    rng = np.random.default_rng(1)
    cams = {
        "A": dict(load("A"), fps=50.0, phase=0.0037, offset=0.0, n=0),
        "B": dict(load("B"), fps=49.7, phase=0.0121, offset=args.offset_ms / 1000, n=0),
    }
    t0 = time.time()
    sent = 0
    while time.time() - t0 < args.duration:
        now = time.time()
        for name, c in cams.items():
            frame_start = t0 + c["phase"] + c["n"] / c["fps"]
            if frame_start > now - 0.02:     # frame not "captured + processed" yet
                continue
            c["n"] += 1
            # rolling shutter: the row the ball is on is read at a later time;
            # solve t = frame_start + v(t)/H * readout (2 rounds is plenty)
            t = frame_start
            for _ in range(3):
                u, v = project(c, truth(t))
                t = frame_start + np.clip(v, 0, H) / H * READOUT
            if not (0 <= u < 1152 and 0 <= v < 648) or rng.random() < args.drop:
                continue
            u += rng.normal(0, args.noise)
            v += rng.normal(0, args.noise)
            msg = {"cam": name, "frame_id": c["n"], "t": t + c["offset"],
                   "u": float(u), "v": float(v), "r": 20.0}
            sock.sendto(json.dumps(msg).encode(), dest)
            sent += 1
        time.sleep(0.002)
    print(f"sent {sent} detections in {args.duration:.0f} s")


def check(path):
    a = np.genfromtxt(path, delimiter=",", names=True, dtype=None, encoding="utf-8")
    if a.size == 0:
        raise SystemExit("no points in the log")
    kinds = sorted(set(a["kind"])) if "kind" in a.dtype.names else [None]
    for kind in kinds:
        rows = a if kind is None else a[a["kind"] == kind]
        est = np.column_stack([rows["x"], rows["y"], rows["z"]]).astype(float)
        true = np.array([truth(t) for t in rows["t"]])
        err = np.linalg.norm(est - true, axis=1) * 1000
        print(f"{kind or 'all'}: {len(err)} 3D points vs the true path:")
        print(f"  error median {np.median(err):.1f} mm, 90% {np.percentile(err, 90):.1f} mm, max {err.max():.1f} mm")
        print(f"  ray gap median {1000 * np.median(rows['ray_gap_m'].astype(float)):.1f} mm")
        print(f"  height error median {1000 * np.median(np.abs(est[:, 2] - true[:, 2])):.1f} mm")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1", help="where the tracker runs (::1 tests IPv6)")
    ap.add_argument("--duration", type=float, default=10)
    ap.add_argument("--noise", type=float, default=0.5, help="pixel noise (px)")
    ap.add_argument("--drop", type=float, default=0.05, help="fraction of frames with no detection")
    ap.add_argument("--offset-ms", type=float, default=0.0, help="B's clock error (ms)")
    ap.add_argument("--check", metavar="CSV", help="compare a tracker log with the true path")
    args = ap.parse_args()
    if args.check:
        check(args.check)
    else:
        run(args)


if __name__ == "__main__":
    main()
