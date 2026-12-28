#!/usr/bin/env python3
"""Live 3D ball tracker (runs on the Mac).

Receives ball detections from both Pis ({cam, frame_id, t, u, v} over UDP port
5005, sent by pi/ball_live.py --mac <this Mac's IP>), pairs camera A and B by
TIME, triangulates, and shows the ball live over the court in 3D.

Usage (from the project folder):
    python3 mac/tracker.py                 # live 3D window
    python3 mac/tracker.py --no-plot       # text only
Every 3D point is also written to mac/logs/track_<date>_<time>.csv.

THE STEPS FOR EACH BALL POSITION
1. Undistort: pixel (u, v) -> "normalized" coordinates (x, y) = where the
   pixel would be for a perfect pinhole camera with f = 1. This removes the
   wide lens's bending (cv2.undistortPoints with K and dist).
2. Pair by time. The cameras are not triggered together: A's frame might be
   taken at 10.000 s and B's at 10.013 s. In 13 ms a ball moving 5 m/s moves
   6.5 cm, so pairing "A's latest with B's latest" would be wrong. Instead,
   for each A detection at time t we take the two B detections just before
   and just after t and slide between them (linear interpolation) to get
   where B WOULD have seen the ball at exactly time t.
3. Triangulate: each camera's (x, y) is a ray from that camera. With
   P = [R | t] for normalized coordinates, cv2.triangulatePoints finds the 3D
   point that best fits both rays (least squares on 4 equations, 3 unknowns).
4. Check: the two rays never meet exactly; the gap between them tells us if
   the pairing was right. A big gap = wrong match or bad detection -> skip.

TWO RESULTS, SHOWN TOGETHER
- GRAY  "raw": each camera's single best blob, paired as above. Fooled by
  shadows / people whenever the best blob in a picture is not the ball.
- GREEN "ball": the PHYSICS FILTER (ball_filter.py). The Pis send up to 5
  candidates per frame; every A candidate is paired with every B candidate
  (B slid to A's time), impossible 3D points are dropped, and only points
  that line up into a gravity parabola over time are accepted.
The log gets both, column "kind" = raw / ball.
"""
import argparse
import collections
import csv
import datetime
import json
import os
import queue
import socket
import threading
import time

os.environ.setdefault("OPENCV_OPENCL_RUNTIME", "disabled")
import cv2
import numpy as np

import ball_filter as bf
import places  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PORT = 5005
MAX_GAP = 0.08       # s: B detections around A's time must be at most this far apart
MAX_RAY_GAP = 0.03   # m: skip points whose two rays miss each other by more
MAX_PIX = 90         # px: a candidate can move at most this far between two frames of one camera
TRAIL_S = 3.0        # s of trail shown in the plot


class Camera:
    def __init__(self, name, calib_dir):
        with open(os.path.join(calib_dir, f"cam_{name}.json")) as f:
            d = json.load(f)
        if "R" not in d:
            raise SystemExit(f"cam_{name}.json has no extrinsics: run calibration/extrinsics.py first")
        self.name = name
        self.K, self.dist = np.array(d["K"]), np.array(d["dist"])
        self.R, self.t = np.array(d["R"]), np.array(d["t"]).reshape(3, 1)
        self.C = np.array(d["C"])
        self.P = np.hstack([self.R, self.t])      # projection for NORMALIZED coordinates
        self.size = d["image_size"]

    def normalize(self, u, v):
        return cv2.undistortPoints(np.array([[[u, v]]], np.float64), self.K, self.dist).ravel()

    def ray(self, xy):
        """World direction of the ray through normalized point (x, y): R^T (x, y, 1)."""
        d = self.R.T @ np.array([xy[0], xy[1], 1.0])
        return d / np.linalg.norm(d)


def ray_gap(cam_a, xa, cam_b, xb):
    """Shortest distance between the two rays (m), and the angle between them (deg)."""
    da, db = cam_a.ray(xa), cam_b.ray(xb)
    n = np.cross(da, db)
    if np.linalg.norm(n) < 1e-9:
        return 1e9, 0.0
    gap = abs((cam_b.C - cam_a.C) @ n) / np.linalg.norm(n)
    return gap, np.degrees(np.arccos(np.clip(abs(da @ db), 0, 1)))


class Tracker:
    def __init__(self, cams, log_path, court=(1.16, 0.54), preset="home", max_gap=None, place=None):
        self.A, self.B = cams
        self.det = {"A": collections.deque(maxlen=400), "B": collections.deque(maxlen=400)}
        self.pending_a = collections.deque()
        self.points = collections.deque(maxlen=5000)   # (t, x, y, z, gap)
        self.stats = collections.defaultdict(lambda: collections.deque(maxlen=200))
        self.counts = collections.Counter()
        self.lock = threading.Lock()
        # physics filter: every candidate of every frame
        over = {"max_gap": max_gap} if max_gap else {}
        if place:                       # the place's own search space and ball size
            base = bf.PRESETS[preset]
            over.update(margin=max(base["margin"], place["margin"]), z_max=max(base["z_max"], place["height"]),
                        ground_z=place["ball"] / 4)      # half the ball's radius
        self.filter = bf.BallFilter(court, preset, **over)
        self.frames = {"A": collections.deque(maxlen=60), "B": collections.deque(maxlen=60)}
        self.pending_fa = collections.deque()
        self.ball = collections.deque(maxlen=5000)     # (t, x, y, z, gap) accepted by the filter
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        self.log = open(log_path, "w", newline="", buffering=1)   # line-buffered: readable while running
        self.csv = csv.writer(self.log)
        self.csv.writerow(["t", "x", "y", "z", "ray_gap_m", "uA", "vA", "uB", "vB", "kind", "track"])

    def add(self, msg, arrived):
        cam = msg["cam"]
        if cam not in self.det:
            return
        # arrival - capture time = network delay + clock offset. Only meaningful
        # (small, positive) if the Pi clocks are synced to the Mac with chrony.
        self.stats[cam + "_delay"].append(arrived - msg["t"])
        if msg.get("u") is None:          # heartbeat: camera alive, no ball
            self.counts[cam + "_heartbeat"] += 1
            return
        self.counts[cam] += 1
        c = self.A if cam == "A" else self.B
        xy = c.normalize(msg["u"], msg["v"])
        rec = (msg["t"], xy, msg["u"], msg["v"])
        # All candidates of this frame (older Pi code sends only the best one).
        raw = msg.get("c") or [[msg["u"], msg["v"], msg.get("r", 0), msg["t"]]]
        frame = []
        for u, v, _r, tc in raw:
            frame.append((tc, c.normalize(u, v), u, v))
        frame.sort(key=lambda f: f[0])        # time order (rolling shutter: lower rows later)
        with self.lock:
            self.det[cam].append(rec)
            self.frames[cam].append(frame)
            if cam == "A":
                self.pending_a.append(rec)
                self.pending_fa.append(frame)
            self.process()
            self.process_filter()

    def b_at(self, t):
        """B's normalized position interpolated to time t, or a reason why not."""
        before = after = None
        for rec in self.det["B"]:
            if rec[0] <= t and (before is None or rec[0] > before[0]):
                before = rec
            if rec[0] >= t and (after is None or rec[0] < after[0]):
                after = rec
        if after is None:
            return None, "wait"                  # B's later frame not here yet
        if before is None:
            return None, "no B before"
        if after[0] - before[0] > MAX_GAP:
            return None, "B gap"                 # B lost the ball in between
        if after[0] == before[0]:
            return (before[1], before[2], before[3]), "ok"
        f = (t - before[0]) / (after[0] - before[0])
        xy = before[1] + f * (after[1] - before[1])
        uv = (before[2] + f * (after[2] - before[2]), before[3] + f * (after[3] - before[3]))
        return (xy, uv[0], uv[1]), "ok"

    def process(self):
        newest_b = max((r[0] for r in self.det["B"]), default=-1e18)
        while self.pending_a:
            ta, xa, ua, va = self.pending_a[0]
            b, why = self.b_at(ta)
            if why == "wait":
                # Keep waiting for B's later frame, unless A is already 0.5 s further
                # (camera times, not the Mac's clock: messages may be handled in batches).
                newest_a = self.det["A"][-1][0] if self.det["A"] else ta
                if newest_b < ta and newest_a - ta < 0.5:
                    break
                why = "no B after"
            self.pending_a.popleft()
            if b is None:
                self.counts["unpaired: " + why] += 1
                continue
            xb, ub, vb = b
            X = cv2.triangulatePoints(self.A.P, self.B.P, xa.reshape(2, 1), xb.reshape(2, 1))
            X = (X[:3] / X[3]).ravel()
            gap, angle = ray_gap(self.A, xa, self.B, xb)
            if gap > MAX_RAY_GAP:
                self.counts["rejected: rays miss"] += 1
                continue
            self.counts["3D points"] += 1
            self.points.append((ta, *X, gap))
            self.csv.writerow([f"{ta:.6f}", *(f"{v:.4f}" for v in X), f"{gap:.4f}",
                               f"{ua:.2f}", f"{va:.2f}", f"{ub:.2f}", f"{vb:.2f}", "raw", ""])

    def b_options(self, ta):
        """Every way camera B could have seen something at time ta: each B
        candidate is matched with a nearby candidate in B's NEXT frame and slid
        between the two to time ta (like b_at, but for all candidates)."""
        fr = list(self.frames["B"])
        out = []
        for f0, f1 in zip(fr, fr[1:]):
            if not f0 or not f1 or f1[-1][0] < ta - 0.02 or f0[0][0] > ta + 0.02:
                continue
            for c0 in f0:
                for c1 in f1:
                    if not (c0[0] <= ta <= c1[0]) or c1[0] - c0[0] > MAX_GAP:
                        continue
                    if abs(c1[2] - c0[2]) + abs(c1[3] - c0[3]) > MAX_PIX:
                        continue
                    f = (ta - c0[0]) / (c1[0] - c0[0]) if c1[0] > c0[0] else 0.0
                    out.append((c0[1] + f * (c1[1] - c0[1]),
                                c0[2] + f * (c1[2] - c0[2]), c0[3] + f * (c1[3] - c0[3])))
        return out

    def process_filter(self):
        """Turn each A frame's candidates into possible 3D points; the filter decides."""
        newest_b = max((fr[-1][0] for fr in self.frames["B"] if fr), default=-1e18)
        while self.pending_fa:
            frame = self.pending_fa[0]
            t_last = max(c[0] for c in frame)
            newest_a = max(c[0] for c in self.frames["A"][-1]) if self.frames["A"] else t_last
            if newest_b < t_last + 0.005 and newest_a - t_last < 0.3:
                break                          # B's frame after this moment not here yet
            self.pending_fa.popleft()
            hyps = []
            for ta, xa, ua, va in frame:
                da = self.A.ray(xa)
                for xb, ub, vb in self.b_options(ta):
                    X, gap, front = bf.triangulate(self.A.C, da, self.B.C, self.B.ray(xb))
                    if front:
                        hyps.append(bf.Hyp(ta, X, gap, ua, va, ub, vb))
            self.filter.update(t_last, hyps)
            for h, tid in self.filter.take():
                self.ball.append((h.t, *h.X, h.gap))
                self.csv.writerow([f"{h.t:.6f}", *(f"{v:.4f}" for v in h.X), f"{h.gap:.4f}",
                                   f"{h.uA:.2f}", f"{h.vA:.2f}", f"{h.uB:.2f}", f"{h.vB:.2f}", "ball", tid])

    def speed(self, window=0.12):
        """Speed (m/s) from a straight-line fit to the last `window` seconds of
        filtered ball points (raw points if the filter has none yet)."""
        with self.lock:
            src = self.ball if self.ball else self.points
            pts = [p for p in src if p[0] >= (src[-1][0] - window)] if src else []
        if len(pts) < 3:
            return None
        a = np.array(pts)
        t = a[:, 0] - a[-1, 0]
        vel = [np.polyfit(t, a[:, k], 1)[0] for k in (1, 2, 3)]
        return float(np.linalg.norm(vel))

    def summary(self):
        lines = []
        for cam in ("A", "B"):
            d = sorted(self.stats[cam + "_delay"])
            delay = f"delay {1000 * d[len(d) // 2]:.0f} ms" if d else "no messages"
            warn = ""
            if d and (abs(d[len(d) // 2]) > 0.5):
                warn = "  <- CLOCK NOT SYNCED? (start the Mac chrony server, check chronyc on the Pi)"
            lines.append(f"cam {cam}: {self.counts[cam]} detections, {delay}{warn}")
        lines.append("raw: " + "  ".join(f"{k}: {v}" for k, v in sorted(self.counts.items())
                                         if k not in ("A", "B") and not k.endswith("heartbeat")))
        lines.append(self.filter.summary())
        return "\n".join(lines)


def receiver(q):
    sock = socket.socket(socket.AF_INET6, socket.SOCK_DGRAM)
    sock.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)   # IPv4 AND IPv6
    sock.bind(("::", PORT))
    while True:
        data, _ = sock.recvfrom(2048)
        q.put((json.loads(data), time.time()))


def plot_loop(tr, args, cams, q):
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation

    L, W = args.court
    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(projection="3d")
    court = np.array([[0, 0, 0], [L, 0, 0], [L, W, 0], [0, W, 0], [0, 0, 0]])
    ax.plot(*court.T, "k-", lw=2)
    ax.plot([L / 2, L / 2], [0, W], [0, 0], "k--", lw=1)          # center line
    for c, col in zip(cams, ("tab:blue", "tab:orange")):
        ax.scatter(*c.C, color=col, s=50)
        ax.text(*c.C, f"  {c.name}", color=col)
    allp = np.vstack([court, cams[0].C, cams[1].C, [L / 2, W / 2, 0.6]])
    lo, hi = allp.min(0), allp.max(0)
    mid, half = (lo + hi) / 2, (hi - lo).max() / 2
    ax.set_xlim(mid[0] - half, mid[0] + half)
    ax.set_ylim(mid[1] - half, mid[1] + half)
    z_top = 8.0 if L > 5 else 2 * half          # beach: 8 m is plenty for sets and serves
    ax.set_zlim(0, z_top)
    ax.set_box_aspect((2 * half, 2 * half, z_top))   # true proportions (1 m looks the same on every axis)
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)"); ax.set_zlabel("height (m)")
    raw_trail, = ax.plot([], [], [], ".", color="0.6", ms=3, label="raw (best blob per camera)")
    trail, = ax.plot([], [], [], "-", color="tab:green", lw=1.5, label="ball (physics filter)")
    shadow, = ax.plot([], [], [], "-", color="0.6", lw=1)          # trail dropped onto the table
    ball, = ax.plot([], [], [], "o", color="yellowgreen", ms=10, mec="k")
    info = fig.text(0.02, 0.97, "", va="top", family="monospace", fontsize=9)
    ax.legend(loc="lower right", fontsize=8)

    def update(_):
        while not q.empty():
            msg, arrived = q.get()
            tr.add(msg, arrived)
        with tr.lock:
            raw = list(tr.points)
            pts = sorted(tr.ball)
        now_raw = raw[-1][0] if raw else 0
        rr = np.array([p for p in raw if p[0] >= now_raw - TRAIL_S]) if raw else np.zeros((0, 5))
        raw_trail.set_data_3d(rr[:, 1], rr[:, 2], rr[:, 3]) if len(rr) else raw_trail.set_data_3d([], [], [])
        now_t = pts[-1][0] if pts else 0
        recent = np.array([p for p in pts if p[0] >= now_t - TRAIL_S]) if pts else np.zeros((0, 5))
        if len(recent):
            trail.set_data_3d(recent[:, 1], recent[:, 2], recent[:, 3])
            shadow.set_data_3d(recent[:, 1], recent[:, 2], np.zeros(len(recent)))
            x, y, z = recent[-1, 1:4]
            fresh = time.time() - recent[-1, 0] < 0.5
            ball.set_data_3d([x], [y], [z])
            ball.set_alpha(1.0 if fresh else 0.3)
            sp = tr.speed()
            pos = (f"ball x {x:5.2f}  y {y:5.2f}  height {100 * z:5.1f} cm"
                   f"   speed {sp:4.2f} m/s" if sp is not None else
                   f"ball x {x:5.2f}  y {y:5.2f}  height {100 * z:5.1f} cm")
            pos += "" if fresh else "   (no ball right now)"
        else:
            pos = ("waiting for detections from both cameras..." if not raw else
                   "no ball flight found yet (gray = raw detections)")
        info.set_text(pos + "\n" + tr.summary())
        return trail, shadow, ball, info, raw_trail

    anim = FuncAnimation(fig, update, interval=50, cache_frame_data=False)  # noqa: F841
    plt.show()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-plot", action="store_true", help="print only, no 3D window")
    ap.add_argument("--place", help="place name (./go.sh places); default: the one used last")
    ap.add_argument("--court", nargs=2, type=float, metavar=("L", "W"), help="court size in m, instead of the place's")
    ap.add_argument("--max-ray-gap", type=float, default=None,
                    help="skip points whose rays miss by more than this (m; default 0.03, beach: "
                         "0.30 raw / 0.15 physics filter)")
    ap.add_argument("--beach", action="store_true",
                    help="standard beach court (16 x 8 m), ignoring your saved measurements")
    ap.add_argument("--calib", default=os.path.join(ROOT, "calibration"))
    ap.add_argument("--duration", type=float, help="stop after this many seconds (--no-plot)")
    args = ap.parse_args()
    user_gap = args.max_ray_gap                     # set by hand -> used by the filter too
    if args.beach:
        place = dict(places.BUILTIN["beach"], name="beach (standard)")
    else:
        place = places.load(args.place) if args.place else places.active()
    args.court = args.court or place["court"]
    large = place["scale"] == "large"
    if args.max_ray_gap is None:
        args.max_ray_gap = 0.30 if large else MAX_RAY_GAP
    print(f"place: {place['name']}, court {args.court[0]:g} x {args.court[1]:g} m")
    globals()["MAX_RAY_GAP"] = args.max_ray_gap

    cams = Camera("A", args.calib), Camera("B", args.calib)
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = os.path.join(ROOT, "mac", "logs", f"track_{stamp}.csv")
    tr = Tracker(cams, log_path, args.court, "beach" if large else "home", user_gap, place)
    q = queue.Queue()
    threading.Thread(target=receiver, args=(q,), daemon=True).start()
    print(f"listening on UDP port {PORT}; logging 3D points to {os.path.relpath(log_path, ROOT)}")
    print("on each Pi: python3 ball_live.py A --mac MacBook-Pro-5.local  (B on the other; or this Mac's IP)")

    try:
        if args.no_plot:
            t0 = last = time.time()
            while args.duration is None or time.time() - t0 < args.duration:
                try:
                    msg, arrived = q.get(timeout=0.1)
                    tr.add(msg, arrived)
                except queue.Empty:
                    pass
                if time.time() - last >= 1.0:
                    last = time.time()
                    with tr.lock:
                        p = max(tr.ball) if tr.ball else (tr.points[-1] if tr.points else None)
                    if p:
                        sp = tr.speed()
                        print(f"ball ({p[1]:.3f}, {p[2]:.3f}) m, height {100 * p[3]:.1f} cm"
                              + (f", speed {sp:.2f} m/s" if sp is not None else ""))
                    print(tr.summary())
        else:
            plot_loop(tr, args, cams, q)
    finally:
        tr.log.close()
        print("saved", os.path.relpath(log_path, ROOT))


if __name__ == "__main__":
    main()
