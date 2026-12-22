#!/usr/bin/env python3
"""NOT official: two fake Pis at a BEACH court, with junk, to test the physics filter.

The ball plays a rally loop (serve, pass, set, spike, bounce, then held still
before the next serve). Each fake camera (real lens model from
calibration/cam_A/B.json, placed 2.5 m behind two court corners, 2.2 m high)
sends up to 5 candidates per frame, like pi/ball_live.py:
  - the ball (sometimes missing, 0.7 px noise)
  - the ball's SHADOW on the sand (a real 3D point, seen by both cameras!)
  - two players' HEADS walking around at 1.8 m (real 3D points too)
  - a still yellow SIGN next to the court
  - random CLUTTER blobs (hands, shirts), different in each camera
The "best" blob (u, v) is often NOT the ball, as happened at the beach.

    python3 mac/tracker.py --beach --no-plot --duration 25 --calib sandbox/fake_beach_calib
    python3 sandbox/fake_beach_pis.py --duration 22          # in a second terminal
    python3 sandbox/fake_beach_pis.py --check mac/logs/track_....csv
(--setup only writes the fake camera files in sandbox/fake_beach_calib/.)
"""
import argparse
import json
import os
import socket
import time

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CALIB = os.path.join(ROOT, "sandbox", "fake_beach_calib")
G = np.array([0, 0, -9.81])
H, READOUT, W_IMG = 648, 1 / 56.0, 1152
POSES = {"A": ([-2.5, -2.5, 2.2], [8, 4, 0.5]), "B": ([18.5, -2.5, 2.2], [8, 4, 0.5])}
R_BALL = 0.105
# rally: (start point, end point, flight time s); after the last one the ball is held still
FLIGHTS = [((-1.0, 4.5, 2.8), (13.0, 3.0, 0.8), 1.1),      # serve
           ((13.0, 3.0, 0.8), (9.0, 4.5, 2.4), 1.2),       # pass
           ((9.0, 4.5, 2.4), (9.2, 1.5, 2.9), 1.3),        # set
           ((9.2, 1.5, 2.9), (3.0, 5.5, R_BALL), 0.45),    # spike into the sand
           ((3.0, 5.5, R_BALL), (1.5, 6.5, R_BALL), 0.5)]  # bounce
HOLD = ((-1.0, 4.5, 1.2), 1.2)                             # server holds the ball (not a flight)
PERIOD = sum(f[2] for f in FLIGHTS) + HOLD[1]


def truth(t):
    """(position, in_flight) at time t."""
    s = t % PERIOD
    for p0, p1, T in FLIGHTS:
        if s < T:
            p0, p1 = np.array(p0), np.array(p1)
            v0 = (p1 - p0) / T - 0.5 * G * T
            return p0 + v0 * s + 0.5 * G * s * s, True
        s -= T
    return np.array(HOLD[0]) + 0.01 * np.sin(20 * s), False


def look_at(C, target):
    f = np.asarray(target, float) - C
    f /= np.linalg.norm(f)
    r = np.cross(f, [0, 0, 1.0]); r /= np.linalg.norm(r)
    return np.vstack([r, np.cross(f, r), f])


def setup():
    """Fake beach cameras: real K + distortion, new positions."""
    os.makedirs(CALIB, exist_ok=True)
    cams = {}
    for cam, (C, target) in POSES.items():
        with open(os.path.join(ROOT, "calibration", f"cam_{cam}.json")) as f:
            d = json.load(f)
        C = np.array(C, float)
        R = look_at(C, target)
        t = -R @ C
        d.update(R=R.tolist(), t=t.tolist(), C=C.tolist(), rvec=cv2.Rodrigues(R)[0].ravel().tolist())
        with open(os.path.join(CALIB, f"cam_{cam}.json"), "w") as f:
            json.dump(d, f, indent=1)
        cams[cam] = dict(K=np.array(d["K"]), dist=np.array(d["dist"]), R=R, t=t.reshape(3, 1),
                         rvec=cv2.Rodrigues(R)[0])
    return cams


def project(c, X):
    if (c["R"] @ X + c["t"].ravel())[2] <= 0.1:
        return None                               # behind the camera
    p, _ = cv2.projectPoints(X.reshape(1, 3), c["rvec"], c["t"], c["K"], c["dist"])
    u, v = p.ravel()
    return (u, v) if 0 <= u < W_IMG and 0 <= v < H else None


def world_things(t):
    """3D junk that both cameras see: (name, point)."""
    ball, _ = truth(t)
    sun = np.array([0.5, 0.2])                     # shadow shift per meter of height
    shadow = np.array([*(ball[:2] + sun * ball[2]), 0.0])
    head1 = np.array([13 + 1.2 * np.sin(t / 1.7), 3 + 0.8 * np.sin(t / 2.3), 1.8])
    head2 = np.array([9 + 1.0 * np.sin(t / 1.3 + 1), 4 + 1.5 * np.sin(t / 2.9), 1.75])
    sign = np.array([17.0, -1.0, 1.0])
    return [("shadow", shadow), ("head", head1), ("head", head2), ("sign", sign)]


def run(args, cams):
    fam, _, _, _, dest = socket.getaddrinfo(args.host, 5005, type=socket.SOCK_DGRAM)[0]
    sock = socket.socket(fam, socket.SOCK_DGRAM)
    rng = np.random.default_rng(2)
    st = {"A": dict(fps=50.0, phase=0.0037, n=0), "B": dict(fps=49.7, phase=0.0121, n=0)}
    clutter = {k: rng.uniform([0, 0], [W_IMG, H], (3, 2)) for k in st}
    t0 = time.time()
    sent = best_is_ball = ball_seen = 0
    while time.time() - t0 < args.duration:
        now = time.time()
        for name, s in st.items():
            c = cams[name]
            frame_start = t0 + s["phase"] + s["n"] / s["fps"]
            if frame_start > now - 0.02:
                continue
            s["n"] += 1
            cands = []

            def add(kind, point_at, score):
                # rolling shutter: the object's row is read later in the frame
                t = frame_start
                uv = None
                for _ in range(3):
                    uv = project(c, point_at(t))
                    if uv is None:
                        return
                    t = frame_start + uv[1] / H * READOUT
                u, v = uv[0] + rng.normal(0, args.noise), uv[1] + rng.normal(0, args.noise)
                cands.append((score, kind, u, v, t))

            if rng.random() > args.drop:
                add("ball", lambda tt: truth(tt)[0], rng.uniform(*args.ball_score))
            for i, (kind, _) in enumerate(world_things(0)):
                if rng.random() > 0.15:
                    add(kind, lambda tt, i=i: world_things(tt)[i][1], rng.uniform(0.3, 1.2))
            # clutter: blobs wandering around this camera's picture only
            cl = clutter[name]
            cl += rng.normal(0, 6, cl.shape)
            respawn = rng.random(len(cl)) < 0.02
            cl[respawn] = rng.uniform([0, 0], [W_IMG, H], (respawn.sum(), 2))
            cl[:] = np.clip(cl, 0, [W_IMG - 1, H - 1])
            for u, v in cl:
                if rng.random() > 0.3:
                    cands.append((rng.uniform(0.3, 1.2), "clutter", u, v, frame_start + v / H * READOUT))
            if not cands:
                continue
            cands.sort(reverse=True)
            cands = cands[:5]
            best = cands[0]
            ball_seen += any(k == "ball" for _, k, *_ in cands)
            best_is_ball += best[1] == "ball"
            msg = {"cam": name, "frame_id": s["n"], "t": best[4], "u": float(best[2]), "v": float(best[3]),
                   "r": 5.0, "c": [[float(u), float(v), 5.0, t] for _, _, u, v, t in cands]}
            sock.sendto(json.dumps(msg).encode(), dest)
            sent += 1
        time.sleep(0.002)
    print(f"sent {sent} frames in {args.duration:.0f} s; the ball was among the candidates in "
          f"{100 * ball_seen / max(sent, 1):.0f}%, the BEST blob was the ball in only "
          f"{100 * best_is_ball / max(sent, 1):.0f}%")


def check(path):
    a = np.genfromtxt(path, delimiter=",", names=True, dtype=None, encoding="utf-8")
    if a.size == 0:
        raise SystemExit("no points in the log")
    for kind in ("raw", "ball"):
        rows = a[a["kind"] == kind]
        if len(rows) == 0:
            print(f"{kind}: no points")
            continue
        est = np.column_stack([rows["x"], rows["y"], rows["z"]]).astype(float)
        tr = [truth(t) for t in rows["t"]]
        err = np.linalg.norm(est - np.array([p for p, _ in tr]), axis=1)
        good = err < 0.5
        print(f"{kind:4s}: {len(rows)} points, {100 * good.mean():.0f}% are the ball (within 0.5 m), "
              f"{(~good).sum()} are junk; error of the good ones median {100 * np.median(err[good]):.1f} cm"
              if good.any() else f"{kind}: {len(rows)} points, none near the ball")
        if kind == "ball":
            # how much of each flight was found?
            t_lo, t_hi = rows["t"].min(), rows["t"].max()
            ts = np.arange(t_lo, t_hi, 0.02)
            fl = np.array([truth(t)[1] for t in ts])
            found = np.array([np.any(np.abs(rows["t"][good] - t) < 0.03) for t in ts])
            print(f"      ball in flight found at {100 * found[fl].mean():.0f}% of moments "
                  f"(the first ~0.2 s of a new rally is needed to recognise the parabola)")
            if "track" in a.dtype.names:
                print(f"      {len(set(rows['track']))} flight pieces accepted")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--duration", type=float, default=22)
    ap.add_argument("--noise", type=float, default=0.7, help="pixel noise (px)")
    ap.add_argument("--drop", type=float, default=0.1, help="fraction of frames where the ball is missed")
    ap.add_argument("--ball-score", nargs=2, type=float, default=[0.4, 1.0], metavar=("LO", "HI"),
                    help="how ball-like the ball looks vs junk (0.3-1.2): higher = in the top 5 more often")
    ap.add_argument("--check", metavar="CSV")
    ap.add_argument("--setup", action="store_true", help="only write the fake camera files")
    args = ap.parse_args()
    if args.check:
        check(args.check)
        return
    cams = setup()
    if not args.setup:
        run(args, cams)


if __name__ == "__main__":
    main()
