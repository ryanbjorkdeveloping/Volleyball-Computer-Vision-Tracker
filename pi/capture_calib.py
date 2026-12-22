#!/usr/bin/env python3
"""Capture checkerboard photos for intrinsic calibration (runs on each Pi),
with a LIVE VIEW in your Mac's web browser and AUTO-CAPTURE.

Usage (on the Pi, from a terminal, not Geany's Run button):
    python3 capture_calib.py B --pattern 7x7    # 8x8-tile board (7x7 inner corners)
    python3 capture_calib.py A                  # default: 9x6 inner corners
Inner corners = where 4 squares meet: a board of 10x7 squares has 9x6.
Then on the Mac open the address it prints, e.g.  http://192.168.1.180:8000

Live view shows:
  - the camera image, live, with the detected corners
  - a 3x3 grid over the picture; each zone shows how many shots it has
    (e.g. 1/3). Green = zone done, yellow = some, red = none yet.
  - green patches over every shot already saved

AUTO-CAPTURE (on by default; toggle with the browser button or the A key):
  a shot is saved by itself when
    1. the board is found,
    2. it has been held STILL for ~0.7 s (no motion blur),
    3. it is in a zone that still needs shots, and
    4. its position/tilt is different enough from shots already saved there.
  The status line tells you which of these is missing ("hold still...",
  "zone full", "too similar: change the tilt").
Manual capture still works: Capture button / SPACE in the browser, or Enter
in the terminal.

Saved files:
    calib_B_000.jpg, ...            board found -> used for calibration
    failed_capture_B_000.jpg, ...   manual shots with no board (debug only;
                                    calibrate.py ignores them)
q + Enter in the terminal (or Ctrl+C) quits.

Camera setup = the SAME pipeline we will run the tracker with:
  - sensor mode 2304x1296 (full field of view of the IMX708 Wide)
  - the ISP scales it down to 1152x648 for us
Calibration is only valid for the exact resolution + crop it was made at,
so do not change these numbers without re-calibrating.

Needs: sudo apt install -y python3-opencv   (picamera2 is preinstalled)
"""
import argparse
import glob
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class DualStackServer(ThreadingHTTPServer):
    # Listen on IPv6 AND IPv4 (the iPhone hotspot sometimes gives only IPv6 addresses).
    address_family = socket.AF_INET6

    def server_bind(self):
        self.socket.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)
        super().server_bind()

import cv2
import numpy as np
from picamera2 import Picamera2

PATTERN = (9, 6)            # inner corners (columns, rows); change with --pattern
SENSOR_SIZE = (2304, 1296)  # full-FOV sensor mode
MAIN_SIZE = (1152, 648)     # what we actually get (ISP-scaled)
PORT = 8000

# Auto-capture settings.
STILL_PX = 2.0       # corners may move at most this much (px) between checks
STILL_SECONDS = 0.7  # ...for this long before a shot is taken
COOLDOWN = 1.5       # seconds between auto shots
NOVELTY = 0.10       # how different a pose must be from saved ones (see pose_features)
# Shots wanted per zone of a 3x3 grid (rows top->bottom). Corners and edges
# matter most: that is where the lens distortion is strongest. Total 25.
QUOTA = [[3, 2, 3],
         [3, 3, 3],
         [3, 2, 3]]

# Shared between threads (camera, detector, web server, keyboard).
lock = threading.Lock()
state = {
    "frame": None,       # latest camera frame (BGR)
    "corners": None,     # corners found in a recent frame, or None
    "saved": [],         # one dict per saved shot: hull, zone, features
    "n": 0,              # next shot number
    "n_failed": 0,       # next failed-capture number
    "message": "",       # last capture result
    "status": "",        # what auto-capture is waiting for
    "still": 0.0,        # 0..1 progress of "hold still"
    "auto": True,
    "running": True,
}


def find_corners(gray, thorough=True):
    """Return the corner pixels, or None.
    thorough=False skips the slower classic detector (used for the live view),
    so live view and capture almost always agree."""
    if hasattr(cv2, "findChessboardCornersSB"):
        # "SB" = sector-based detector: robust to blur and lens distortion.
        # EXHAUSTIVE: try harder; needed for steeply tilted boards, still fast.
        found, corners = cv2.findChessboardCornersSB(
            gray, PATTERN,
            flags=cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_EXHAUSTIVE)
        if found:
            return corners
    if not thorough:
        return None
    # Classic detector: thresholds the image to black/white, then looks for
    # the square blobs. Adaptive threshold copes with uneven lighting.
    found, corners = cv2.findChessboardCorners(
        gray, PATTERN,
        flags=cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE)
    return corners if found else None


# ------------------------------------------------------- pose bookkeeping --
def hull(corners):
    """Outline (convex hull) of the corner grid, for the coverage drawing."""
    return cv2.convexHull(corners.reshape(-1, 2).astype(np.int32))


def zone_of(corners):
    """Which cell of the 3x3 grid the board's center falls in: (row, col)."""
    cx, cy = corners.reshape(-1, 2).mean(axis=0)
    w, h = MAIN_SIZE
    return min(int(cy / h * 3), 2), min(int(cx / w * 3), 2)


def pose_features(corners):
    """A few numbers describing how the board looks in the image:
    where it is, how big, how much it is tilted, how much it is turned.
    Two shots with nearly the same numbers teach the calibration almost
    nothing new, so we skip the second one.
    Tilt shows up as perspective: the near edge of the board looks longer
    than the far edge, so log(edge1 / edge2) is ~0 facing the camera and
    grows with tilt. Sorted, so it does not matter which way the
    (possibly symmetric) board was turned."""
    c = corners.reshape(-1, 2)
    cols, rows = PATTERN
    tl, tr, bl, br = c[0], c[cols - 1], c[-cols], c[-1]
    top, bottom = np.linalg.norm(tr - tl), np.linalg.norm(br - bl)
    left, right = np.linalg.norm(bl - tl), np.linalg.norm(br - tr)
    tilts = sorted([abs(np.log(top / bottom)), abs(np.log(left / right))])
    w, h = MAIN_SIZE
    area = cv2.contourArea(hull(corners).astype(np.float32))
    angle = (np.degrees(np.arctan2(*(tr - tl)[::-1])) % 90) / 90  # in-plane turn
    return np.array([c[:, 0].mean() / w, c[:, 1].mean() / h,
                     np.sqrt(area) / w, tilts[1], tilts[0], 0.5 * angle])


def check_new_shot(corners):
    """Return (ok, reason): does this pose add something the saved shots lack?"""
    r, col = zone_of(corners)
    f = pose_features(corners)
    with lock:
        in_zone = [s for s in state["saved"] if s["zone"] == (r, col)]
    if len(in_zone) >= QUOTA[r][col]:
        return False, "this zone is full: move the board to a zone that isn't green"
    if in_zone and min(np.linalg.norm(f - s["features"]) for s in in_zone) < NOVELTY:
        return False, "too similar to a saved shot here: change the tilt"
    return True, ""


def remember(corners):
    with lock:
        state["saved"].append({"hull": hull(corners), "zone": zone_of(corners),
                               "features": pose_features(corners)})


# ---------------------------------------------------------------- threads --
def camera_loop(picam2):
    while state["running"]:
        frame = picam2.capture_array("main")
        with lock:
            state["frame"] = frame


def detector_loop(cam):
    """Look for the board in the newest frame, as often as the CPU allows,
    and auto-capture when the board is held still in a useful new pose."""
    last = None           # corners from the previous check
    still_since = None    # when the board stopped moving
    last_shot = 0.0
    while state["running"]:
        with lock:
            frame = state["frame"]
        if frame is None:
            time.sleep(0.05)
            continue
        corners = find_corners(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), thorough=False)
        now = time.time()

        # Still = every corner moved less than STILL_PX since the last check.
        # (With the symmetric board the corner ORDER can flip between frames;
        # then it just counts as "moved" and the timer restarts.)
        if (corners is not None and last is not None
                and np.abs(corners - last).max() < STILL_PX):
            still_since = still_since or now
        else:
            still_since = None
        last = corners
        held = 0.0 if still_since is None else now - still_since

        status, progress = "", 0.0
        if corners is None:
            status = "no board"
        elif state["auto"]:
            ok, reason = check_new_shot(corners)
            if not ok:
                status = reason
            elif held < STILL_SECONDS:
                status, progress = "hold still...", held / STILL_SECONDS
            elif now - last_shot < COOLDOWN:
                status, progress = "hold still...", 1.0
            else:
                save_shot(cam, frame, corners, auto=True)
                last_shot, still_since = now, None
                status = "saved! move to the next pose"
        with lock:
            state["corners"], state["status"], state["still"] = corners, status, progress


def load_existing(cam):
    """Count shots saved in earlier runs too (runs in the background)."""
    for p in sorted(glob.glob(f"calib_{cam}_*.jpg")):
        gray = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        if gray is None:
            continue
        c = find_corners(gray)
        if c is not None:
            remember(c)


capture_lock = threading.Lock()   # one save at a time (auto + browser + keyboard)


def save_shot(cam, frame, corners, auto=False):
    with capture_lock:
        n = state["n"]
        name = f"calib_{cam}_{n:03d}.jpg"
        # Save the clean frame (no drawings): the Mac redoes the corner
        # detection at full precision.
        cv2.imwrite(name, frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
        remember(corners)
        r, c = zone_of(corners)
        with lock:
            state["n"] = n + 1
            msg = f"saved {n} ({'auto' if auto else 'found'}, zone row {r + 1} col {c + 1})  -> {name}"
            state["message"] = msg
        print(msg)
        return msg


def capture(cam):
    """Manual capture: newest frame, saved only if the board is found in it."""
    with lock:
        frame = None if state["frame"] is None else state["frame"].copy()
    if frame is None:
        return "camera not ready"
    cv2.imwrite("last_frame.jpg", frame)  # always kept, for checking
    corners = find_corners(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
    if corners is not None:
        return save_shot(cam, frame, corners)
    # Keep failures too (separate names, never used for calibration),
    # so we can compare what works and what doesn't when debugging.
    with capture_lock:
        f = state["n_failed"]
        name = f"failed_capture_{cam}_{f:03d}.jpg"
        cv2.imwrite(name, frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
        with lock:
            state["n_failed"] = f + 1
            msg = f"board not found, try again  (kept as {name})"
            state["message"] = msg
    print(msg)
    return msg


# ---------------------------------------------------------------- drawing --
def text(img, s, org, scale, color):
    """Text with a black outline, readable on bright and dark backgrounds."""
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 5)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2)


def draw_overlay(frame):
    """Camera frame + zone grid + saved-shot patches + live corners + status."""
    img = frame.copy()
    with lock:
        saved = list(state["saved"])
        corners = state["corners"]
        n, msg, status = state["n"], state["message"], state["status"]
        still, auto = state["still"], state["auto"]
    h, w = img.shape[:2]

    # Saved shots: see-through green = "this area is already covered".
    if saved:
        layer = img.copy()
        for s in saved:
            cv2.fillPoly(layer, [s["hull"]], (0, 200, 0))
        img = cv2.addWeighted(layer, 0.25, img, 0.75, 0)

    # 3x3 zone grid with a shot counter per zone.
    for i in (1, 2):
        cv2.line(img, (w * i // 3, 0), (w * i // 3, h), (255, 255, 255), 1)
        cv2.line(img, (0, h * i // 3), (w, h * i // 3), (255, 255, 255), 1)
    for r in range(3):
        for c in range(3):
            have = sum(1 for s in saved if s["zone"] == (r, c))
            want = QUOTA[r][c]
            color = (0, 220, 0) if have >= want else (0, 220, 255) if have else (0, 0, 255)
            # Middle of each zone's right side: clear of the text lines.
            text(img, f"{have}/{want}", (w * (c + 1) // 3 - 70, h * (2 * r + 1) // 6 + 10), 0.8, color)

    if corners is not None:
        cv2.drawChessboardCorners(img, PATTERN, corners, True)

    total = sum(min(sum(1 for s in saved if s["zone"] == (r, c)), QUOTA[r][c])
                for r in range(3) for c in range(3))
    goal = sum(map(sum, QUOTA))
    head = f"saved {n}   zones {total}/{goal}   auto {'ON' if auto else 'OFF'}"
    if total >= goal:
        head += "   ALL ZONES DONE"
    text(img, head, (15, 35), 0.9, (0, 220, 0) if total >= goal else (255, 255, 255))

    if status:
        color = (0, 220, 0) if status.startswith("saved") else (0, 220, 255)
        text(img, status, (15, 75), 0.8, color)
    if 0 < still < 1:   # "hold still" progress bar
        cv2.rectangle(img, (15, 90), (15 + int(300 * still), 105), (0, 220, 255), -1)
        cv2.rectangle(img, (15, 90), (315, 105), (255, 255, 255), 1)
    if msg:
        text(img, msg, (15, h - 15), 0.6, (255, 255, 255))
    return img


# ------------------------------------------------------------- web server --
PAGE = """<!doctype html><html><head><title>Camera {cam} live</title>
<style>body{{background:#111;color:#eee;font-family:sans-serif;text-align:center}}
img{{max-width:100%;border:1px solid #444}}
button{{font-size:22px;padding:10px 30px;margin:12px}}</style></head><body>
<img src="/stream"><br>
<button onclick="cap()">Capture (space)</button>
<button onclick="auto()">Auto on/off (A)</button>
<div id="msg"></div>
<script>
function cap(){{fetch('/capture').then(r=>r.text()).then(t=>msg.textContent=t)}}
function auto(){{fetch('/auto').then(r=>r.text()).then(t=>msg.textContent=t)}}
document.onkeydown=e=>{{
  if(e.code==='Space'){{e.preventDefault();cap()}}
  if(e.code==='KeyA'){{auto()}}
}}
</script></body></html>"""


def make_handler(cam):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):   # keep the terminal quiet
            pass

        def send_text(self, body, ctype="text/plain"):
            data = body.encode()
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/":
                self.send_text(PAGE.format(cam=cam), "text/html")
            elif self.path == "/capture":
                self.send_text(capture(cam))
            elif self.path == "/auto":
                with lock:
                    state["auto"] = not state["auto"]
                    on = state["auto"]
                self.send_text(f"auto-capture {'ON' if on else 'OFF'}")
            elif self.path == "/stream":
                # MJPEG: an endless series of JPEG pictures; the browser
                # shows each one as it arrives = live video.
                self.send_response(200)
                self.send_header("Content-Type",
                                 "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                try:
                    while state["running"]:
                        with lock:
                            frame = state["frame"]
                        if frame is None:
                            time.sleep(0.05)
                            continue
                        ok, jpg = cv2.imencode(".jpg", draw_overlay(frame),
                                               [cv2.IMWRITE_JPEG_QUALITY, 70])
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n"
                                         b"Content-Length: " + str(len(jpg)).encode()
                                         + b"\r\n\r\n" + jpg.tobytes() + b"\r\n")
                        time.sleep(0.08)   # ~12 fps is plenty for aiming
                except (BrokenPipeError, ConnectionResetError):
                    pass                   # browser tab closed
            else:
                self.send_error(404)
    return Handler


def my_ip():
    """This Pi's address on the Wi-Fi (connect() on UDP sends nothing)."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 80))
        return s.getsockname()[0]
    except OSError:
        return "<pi-ip>"
    finally:
        s.close()


def main():
    global PATTERN
    ap = argparse.ArgumentParser()
    ap.add_argument("cam", choices=["A", "B"], help="camera name")
    ap.add_argument("--pattern", default="9x6",
                    help="inner corners, columns x rows (default 9x6)")
    ap.add_argument("--no-auto", action="store_true",
                    help="start with auto-capture off")
    args = ap.parse_args()
    cam = args.cam
    PATTERN = tuple(int(x) for x in args.pattern.lower().split("x"))
    state["auto"] = not args.no_auto
    print("looking for a board with", PATTERN, "inner corners")

    picam2 = Picamera2()
    config = picam2.create_video_configuration(
        # "RGB888" in Picamera2 is stored as B,G,R bytes = OpenCV's order,
        # so frames go straight into cv2 without converting.
        main={"size": MAIN_SIZE, "format": "RGB888"},
        sensor={"output_size": SENSOR_SIZE, "bit_depth": 10},
    )
    picam2.configure(config)
    picam2.start()
    time.sleep(2)  # let auto exposure / white balance settle
    print("sensor mode:", picam2.camera_configuration()["sensor"])
    print("main stream:", picam2.camera_configuration()["main"]["size"])

    # Continue numbering after any shots already in this folder,
    # so restarting the script never overwrites earlier photos.
    state["n"] = len(glob.glob(f"calib_{cam}_*.jpg"))
    state["n_failed"] = len(glob.glob(f"failed_capture_{cam}_*.jpg"))

    for target in (lambda: camera_loop(picam2), lambda: detector_loop(cam),
                   lambda: load_existing(cam)):
        threading.Thread(target=target, daemon=True).start()
    server = DualStackServer(("::", PORT), make_handler(cam))
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()

    print(f"\nCamera {cam}. {state['n']} shots already here. "
          f"Auto-capture {'ON' if state['auto'] else 'OFF'}.")
    print(f"LIVE VIEW: open  http://{my_ip()}:{PORT}  in the Mac's browser")
    print("Manual capture: button / SPACE in the browser, or Enter here. q + Enter = quit.")

    try:
        while True:
            if input("> ").strip().lower() == "q":
                break
            capture(cam)
    except (KeyboardInterrupt, EOFError):
        pass
    finally:
        state["running"] = False
        server.shutdown()
        picam2.stop()
        print(f"done, {state['n']} shots total")


if __name__ == "__main__":
    main()
