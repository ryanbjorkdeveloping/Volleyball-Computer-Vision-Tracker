#!/usr/bin/env python3
"""Court setup app: find the court in each camera, calibrate the camera
positions (extrinsics) and check them in 3D. Runs on the Mac, in the browser.

    python3 mac/court_app.py                      # then open http://localhost:8090
    python3 mac/court_app.py --pi-a ryanbjork02.local --pi-b ryanbjork01.local   # on the hotspot

On each Pi, ball_live.py (or live_view.py) must be running so the app can
grab a picture (http://<pi>:8000/raw.jpg). Works offline (no internet needed).

What it does, per camera:
  1. Grab a picture from the Pi (or upload one).
  2. Detect the court (mac/court_detect.py) -> 4 corners; drag any that are off.
  3. Mark the corner with the cone (the origin, same physical corner in both
     cameras) and Calibrate: solvePnP -> camera position and direction.
  4. Check the overlay: court lines, 1 m grid and the net drawn back into
     the picture from the solved pose must sit on the real ones.
  5. Save: writes R, t into calibration/cam_<cam>.json (old file backed up).
"""
import argparse
import base64
import datetime
import json
import math
import os
import shutil
import sys
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import court_detect as cd  # noqa: E402
import places  # noqa: E402

CALIB = os.path.join(ROOT, "calibration")
PRESETS = {"beach": [16.0, 8.0], "indoor": [18.0, 9.0], "tennis": [23.77, 10.97], "table": [1.16, 0.54]}

state = {
    "court": [16.0, 8.0], "preset": "beach", "net": 2.43, "color": "auto",
    "pi": {"A": "192.168.1.214", "B": "192.168.1.180"},
    "cams": {c: {"corners": None, "marked": None, "solution": None, "detect": None} for c in "AB"},
}
lock = threading.Lock()


def calib(cam):
    with open(os.path.join(CALIB, f"cam_{cam}.json")) as f:
        return json.load(f)


def image_path(cam):
    p = os.path.join(CALIB, f"court_{cam}.jpg")
    return p if os.path.exists(p) else os.path.join(CALIB, f"extrinsic_{cam}.jpg")


def load_image(cam):
    p = image_path(cam)
    return cv2.imread(p) if os.path.exists(p) else None


def order_around(pts):
    """Sort 4 points by angle around their center (consistent 'around' order)."""
    p = np.asarray(pts, float)
    c = p.mean(0)
    return p[np.argsort(np.arctan2(p[:, 1] - c[1], p[:, 0] - c[0]))]


def nice_step(L):
    return 10 ** math.floor(math.log10(L / 8))


def overlay_lines(sol, K, dist, size):
    """Court, grid, net and axes as polylines in the camera picture."""
    L, W = state["court"]
    rv, tv = sol["rvec"], sol["tvec"]
    court = [((0, 0, 0), (L, 0, 0)), ((L, 0, 0), (L, W, 0)), ((L, W, 0), (0, W, 0)), ((0, W, 0), (0, 0, 0))]
    step = nice_step(L)
    grid = [((x, 0, 0), (x, W, 0)) for x in np.arange(step, L - 1e-6, step)]
    grid += [((0, y, 0), (L, y, 0)) for y in np.arange(step, W - 1e-6, step)]
    net = []
    H = state["net"]
    if H and L > 3:
        y0, y1 = -1.0, W + 1.0
        net = [((L / 2, y0, H), (L / 2, y1, H)), ((L / 2, y0, max(H - 1, 0)), (L / 2, y1, max(H - 1, 0))),
               ((L / 2, y0, 0), (L / 2, y0, H + 0.1)), ((L / 2, y1, 0), (L / 2, y1, H + 0.1)),
               ((L / 2, 0, 0), (L / 2, W, 0))]
    a = max(L, W) * 0.18
    proj = lambda segs: cd.polylines_3d(segs, rv, tv, K, dist, size)  # noqa: E731
    return {"court": proj(court), "grid": proj(grid), "net": proj(net),
            "x": proj([((0, 0, 0), (a, 0, 0))]), "y": proj([((0, 0, 0), (0, a, 0))]),
            "z": proj([((0, 0, 0), (0, 0, a * 0.6))])}


def solution_summary(sol):
    R, C = sol["R"], sol["C"]
    L, W = state["court"]
    f = R[2]
    return {"C": [float(x) for x in C], "height": float(C[2]),
            "tilt_down": float(np.degrees(np.arcsin(-f[2]))),
            "heading": float(np.degrees(np.arctan2(f[1], f[0]))),
            "dist_center": float(np.linalg.norm(C - [L / 2, W / 2, 0])),
            "err": [float(e) for e in sol["err"]], "err_mean": float(np.mean(sol["err"])),
            "err_max": float(np.max(sol["err"])), "origin_rule": sol["origin_rule"]}


def saved_pose(cam):
    c = calib(cam)
    if "R" not in c:
        return None
    return {"R": c["R"], "C": c["C"], "K": c["K"], "size": c["image_size"],
            "date": c.get("extrinsics", {}).get("date"), "target": c.get("extrinsics", {}).get("target")}


def scene():
    out = {"court": state["court"], "net": state["net"], "cams": {}}
    for cam in "AB":
        s = state["cams"][cam]["solution"]
        if s is not None:
            c = calib(cam)
            out["cams"][cam] = {"R": s["R"].tolist(), "C": s["C"].tolist(), "K": c["K"],
                                "size": c["image_size"], "source": "this session (not saved)"
                                if not state["cams"][cam].get("saved") else "this session (saved)"}
        else:
            p = saved_pose(cam)
            if p:
                p["source"] = f"saved {p.get('date') or ''} ({p.get('target') or 'unknown target'})"
                out["cams"][cam] = p
    cams = out["cams"]
    if "A" in cams and "B" in cams:
        CA, CB = np.array(cams["A"]["C"]), np.array(cams["B"]["C"])
        fa, fb = np.array(cams["A"]["R"])[2], np.array(cams["B"]["R"])[2]
        out["baseline"] = float(np.linalg.norm(CA - CB))
        out["sight_angle"] = float(np.degrees(np.arccos(np.clip(fa @ fb, -1, 1))))
    return out


def grab(cam):
    ip = state["pi"][cam]
    host = f"[{ip}]" if ":" in ip else ip     # IPv6 address -> [addr] in a URL
    errors = []
    for path in ("/raw.jpg", "/frame.jpg"):
        try:
            with urllib.request.urlopen(f"http://{host}:8000{path}", timeout=4) as r:
                data = r.read()
            img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                raise ValueError("not an image")
            return img, path
        except Exception as e:  # noqa: BLE001
            errors.append(f"{path}: {e}")
    raise RuntimeError(f"could not reach Pi {cam} at {ip}:8000 ({'; '.join(errors)}). "
                       "Is ball_live.py or live_view.py running on it?")


def store_image(cam, img):
    c = calib(cam)
    w, h = c["image_size"]
    if (img.shape[1], img.shape[0]) != (w, h):
        raise RuntimeError(f"picture is {img.shape[1]}x{img.shape[0]} but camera {cam} was calibrated "
                           f"at {w}x{h}: the lens numbers would not fit")
    cv2.imwrite(os.path.join(CALIB, f"court_{cam}.jpg"), img)
    st = state["cams"][cam]
    st.update(corners=None, marked=None, solution=None, detect=None, saved=False, result=None)


def detect(cam):
    img = load_image(cam)
    if img is None:
        raise RuntimeError("no picture yet: grab one from the Pi or upload one")
    c = calib(cam)
    r = cd.detect_court(img, np.array(c["K"]), np.array(c["dist"]), state["court"], state["color"])
    m = cv2.resize(r["raw_mask"], None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    rgba = np.zeros((*m.shape, 4), np.uint8)
    rgba[..., 0], rgba[..., 1], rgba[..., 2], rgba[..., 3] = 255, 80, 200, (m > 0) * 255
    ok, png = cv2.imencode(".png", rgba)
    res = {"found": r["corners"] is not None, "n_lines": r["n_lines"],
           "mask": "data:image/png;base64," + base64.b64encode(png.tobytes()).decode()}
    if r["corners"] is not None:
        res.update(corners=r["corners"], score=r["score"], inferred_side=r["inferred_side"],
                   side_cover=r["side_cover"])
        state["cams"][cam].update(corners=r["corners"], solution=None)
    state["cams"][cam]["detect"] = res
    return res


def solve(cam, corners, marked_xy):
    c = calib(cam)
    K, dist = np.array(c["K"]), np.array(c["dist"])
    pts = order_around(corners)
    pts = np.array(cd.long_side_first(list(pts), K, dist))
    marked = int(np.argmin(np.linalg.norm(pts - np.asarray(marked_xy, float), axis=1)))
    sol = cd.orient_and_solve(list(pts), marked, state["court"], K, dist)
    if sol is None:
        raise RuntimeError("no camera position fits these corners (is one dragged to a wrong spot?)")
    sol["corners_world_order"] = [pts[i].tolist() for i in sol["order"]]
    st = state["cams"][cam]
    st.update(corners=[p.tolist() for p in pts], marked=list(map(float, marked_xy)), solution=sol, saved=False)
    out = solution_summary(sol)
    out["overlay"] = overlay_lines(sol, K, dist, c["image_size"])
    out["origin_px"] = sol["corners_world_order"][0]
    st["result"] = out
    return out


def save(cam):
    st = state["cams"][cam]
    sol = st["solution"]
    if sol is None:
        raise RuntimeError("calibrate first")
    path = os.path.join(CALIB, f"cam_{cam}.json")
    os.makedirs(os.path.join(CALIB, "backups"), exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    shutil.copy(path, os.path.join(CALIB, "backups", f"cam_{cam}_{stamp}.json"))
    c = calib(cam)
    L, W = state["court"]
    c.update({
        "rvec": sol["rvec"].tolist(), "R": sol["R"].tolist(), "t": sol["tvec"].tolist(),
        "C": sol["C"].tolist(),
        "extrinsics": {"target": f"court {L} x {W} m (court_app)", "reproj_mean_px": float(sol["err"].mean()),
                       "reproj_max_px": float(sol["err"].max()),
                       "world": "origin at the marked court corner (or the one across the end line), "
                                "x along the long side, y along the short side, z up, meters",
                       "origin_rule": sol["origin_rule"], "court_m": [L, W],
                       "date": datetime.date.today().isoformat()},
    })
    with open(path, "w") as f:
        json.dump(c, f, indent=2)
    with open(os.path.join(CALIB, f"court_clicks_{cam}.json"), "w") as f:
        json.dump({"corners_world_order": sol["corners_world_order"], "court_m": [L, W],
                   "marked_px": st["marked"], "image": os.path.basename(image_path(cam))}, f, indent=2)
    st["saved"] = True
    if state.get("place"):               # started for a place: its measurements follow what was used here
        places.set_court(state["place"], [L, W], state["net"])
    return {"saved": os.path.relpath(path, ROOT), "backup": f"calibration/backups/cam_{cam}_{stamp}.json"}


def config():
    cams = {}
    for cam in "AB":
        p = image_path(cam)
        c = calib(cam)
        st = state["cams"][cam]
        cams[cam] = {"image": os.path.basename(p) if os.path.exists(p) else None,
                     "image_mtime": os.path.getmtime(p) if os.path.exists(p) else 0,
                     "size": c["image_size"], "pi": state["pi"][cam],
                     "corners": st["corners"], "marked": st["marked"],
                     "result": st.get("result") if st["solution"] is not None else None,
                     "detect": st["detect"], "saved": bool(st.get("saved")),
                     "intrinsics_rms": c.get("rms_px")}
    return {"court": state["court"], "preset": state["preset"], "net": state["net"],
            "color": state["color"], "cams": cams, "presets": PRESETS}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, body, ctype="application/json", code=200):
        if isinstance(body, (dict, list)):
            body = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def body(self):
        n = int(self.headers.get("Content-Length") or 0)
        return self.rfile.read(n) if n else b""

    def do_GET(self):
        path = self.path.split("?")[0]
        try:
            if path == "/":
                with open(os.path.join(HERE, "court_app.html"), "rb") as f:
                    return self.send(f.read(), "text/html; charset=utf-8")
            if path == "/api/config":
                return self.send(config())
            if path == "/api/scene":
                return self.send(scene())
            if path.startswith("/api/live/"):
                return self.live(path[-1])
            if path.startswith("/api/image/"):
                cam = path[-1]
                p = image_path(cam)
                if not os.path.exists(p):
                    return self.send({"error": "no picture"}, code=404)
                with open(p, "rb") as f:
                    return self.send(f.read(), "image/jpeg")
            self.send({"error": "not found"}, code=404)
        except Exception as e:  # noqa: BLE001
            self.send({"error": str(e)}, code=500)

    def live(self, cam):
        """Relay the Pi's live video (/stream.mjpg) to the browser, so the page
        only ever talks to this app (works with names, IPv4 or IPv6)."""
        ip = state["pi"][cam]
        host = f"[{ip}]" if ":" in ip else ip
        try:
            up = urllib.request.urlopen(f"http://{host}:8000/stream.mjpg", timeout=5)
        except Exception as e:  # noqa: BLE001
            return self.send({"error": f"no live video from Pi {cam} at {ip}: {e}"}, code=502)
        try:
            self.send_response(200)
            self.send_header("Content-Type", up.headers.get("Content-Type", "multipart/x-mixed-replace; boundary=frame"))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            while True:
                chunk = up.read1(65536)
                if not chunk:
                    break
                self.wfile.write(chunk)
        except (BrokenPipeError, ConnectionResetError, TimeoutError, OSError):
            pass                     # browser closed the view (or the Pi stopped)
        finally:
            up.close()

    def do_POST(self):
        path = self.path.split("?")[0]
        try:
            with lock:
                if path == "/api/config":
                    d = json.loads(self.body() or b"{}")
                    if "preset" in d:
                        state["preset"] = d["preset"]
                        if d["preset"] in PRESETS:
                            state["court"] = list(PRESETS[d["preset"]])
                    if "court" in d:
                        state["court"] = [float(d["court"][0]), float(d["court"][1])]
                    for k in ("net", "color"):
                        if k in d:
                            state[k] = d[k]
                    for cam in "AB":
                        if d.get("pi", {}).get(cam):
                            state["pi"][cam] = d["pi"][cam].strip()
                    for cam in "AB":                       # court changed: old solutions are stale
                        if "court" in d or "preset" in d:
                            state["cams"][cam]["solution"] = None
                    return self.send(config())
                cam = path.rstrip("/")[-1]
                if cam not in "AB":
                    return self.send({"error": "camera must be A or B"}, code=400)
                if path.startswith("/api/grab/"):
                    img, src = grab(cam)
                    store_image(cam, img)
                    return self.send({"ok": True, "source": src})
                if path.startswith("/api/upload/"):
                    img = cv2.imdecode(np.frombuffer(self.body(), np.uint8), cv2.IMREAD_COLOR)
                    if img is None:
                        raise RuntimeError("that file is not a picture")
                    store_image(cam, img)
                    return self.send({"ok": True})
                if path.startswith("/api/detect/"):
                    return self.send(detect(cam))
                if path.startswith("/api/solve/"):
                    d = json.loads(self.body())
                    return self.send(solve(cam, d["corners"], d["marked"]))
                if path.startswith("/api/save/"):
                    return self.send(save(cam))
            self.send({"error": "not found"}, code=404)
        except Exception as e:  # noqa: BLE001
            self.send({"error": str(e)}, code=400)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--pi-a", default=state["pi"]["A"])
    ap.add_argument("--pi-b", default=state["pi"]["B"])
    ap.add_argument("--preset", choices=list(PRESETS), default="beach")
    ap.add_argument("--place", help="calibrate this place (./go.sh places) with ITS measurements; "
                                    "a size changed in the page is stored back in the place")
    args = ap.parse_args()
    state["pi"] = {"A": args.pi_a, "B": args.pi_b}
    state["preset"], state["court"] = args.preset, list(PRESETS[args.preset])
    if args.preset != "beach":
        state["net"] = 1.07 if args.preset == "tennis" else 0
    if args.place:
        p = places.load(args.place)
        state.update(place=args.place, preset="custom", court=list(p["court"]), net=p["net"])
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"Court setup app: open http://localhost:{args.port}   (Ctrl+C to stop)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
