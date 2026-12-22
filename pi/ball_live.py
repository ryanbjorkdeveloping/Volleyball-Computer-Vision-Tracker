#!/usr/bin/env python3
"""Tennis-ball detector with a LIVE VIEW in the Mac's browser (runs on each Pi).

Usage (on the Pi, from a terminal; copy ball_detect.py next to it):
    python3 ball_live.py A        # on ryanbjork02
    python3 ball_live.py B        # on ryanbjork01
    python3 ball_live.py A --exposure 3000 --fps 50
    python3 ball_live.py A --no-roi      # search the whole picture
    python3 ball_live.py A --mac MacBook-Pro-5.local   # ALSO send detections to the Mac tracker (name or IP)

SENDING (--mac): every frame with a ball sends one UDP message to the Mac,
port 5005:  {"cam", "frame_id", "t", "u", "v", "r"}  (t in seconds, wall clock).
Once a second a heartbeat with "u": null is sent too, so the Mac knows the
camera is alive even when there is no ball. The Pi's clock must be synced to
the Mac with chrony, or the two cameras' times can't be compared.

WHEN WAS THE BALL SEEN? (t)
  Picamera2 gives each frame a SensorTimestamp: when the sensor started
  reading out the frame's first row (ns since the Pi booted). We turn it into
  wall-clock time by adding (wall clock now - boot clock now).
  Rolling shutter: rows are read one after another, top to bottom, over the
  "readout time" (~18 ms in this mode), so row v is read  (v / height) * readout
  later than row 0. Each row was exposed during the exposure time BEFORE it
  was read, so its middle moment is half an exposure earlier:
      t = frame_start + (v / 648) * readout - exposure / 2
  A ball moving 5 m/s moves 9 cm in 18 ms, so this correction matters.
Copy the camera's calibration next to it (cam_A.json / cam_B.json from the
Mac's calibration/ folder): then it only searches the space above the court
(cyan outline) and checks the blob is the right SIZE for a tennis ball at
that distance. Without it, it searches everywhere.
Then on the Mac open  http://<pi-ip>:8000   (or mac/both_views.html for both).

In the browser:
  - CLICK ON THE BALL: sets the color ranges from the ball's own color.
  - sliders: hue range, min saturation, min brightness, exposure, gain.
  - "mask" view: white = pixels that pass the color test. Ideally only the ball.
  - Save: writes ball_settings_<cam>.json; loaded automatically next time
    (and later by the tracker, so the detector stays the same).
Green circle = the ball; gray circles = blobs rejected (reason written next to them):
  "not round", "too big", "size Npx, ball here a-b" (wrong size for a ball at
  that spot), "not moving (part of the room)" (matches the empty-room picture,
  e.g. a pumpkin or the fridge; a ball lying still for a few seconds also
  fades into it).

CAMERA SETTINGS (why they are fixed):
  - Same sensor mode / size as the calibration (2304x1296 -> 1152x648): K and
    dist are only valid for that.
  - Short MANUAL exposure (default 4 ms): a ball moving 4 m/s moves 1.6 cm
    while the shutter is open; with auto exposure indoors (~20-30 ms) it would
    be a long smear. Brightness is kept by raising the analogue gain instead
    (gain = amplifying the signal: brighter, but a bit noisier).
  - Fixed white balance: auto white balance shifts colors when the scene
    changes (e.g. someone in a yellow shirt walks by), which would move the
    ball's hue out of the range. We let it settle once, then freeze it.
"""
import argparse
import json
import os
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
from urllib.parse import parse_qs, urlparse

import cv2
from picamera2 import Picamera2

import ball_detect as bd

SENSOR_SIZE = (2304, 1296)
MAIN_SIZE = (1152, 648)
PORT = 8000

lock = threading.Lock()
st = {"frame": None, "mask": None, "ball": None, "cands": [], "view": "camera", "roi": None,
      "sent": 0, "age_ms": 0.0,
      "fps": 0.0, "hit_rate": 0.0, "frame_id": 0, "settings": dict(bd.DEFAULTS),
      "msg": "click on the ball to set its color"}
picam2 = None
sender = None      # (socket, (mac_ip, port), cam) when --mac is given
READOUT_S = 1 / 56.0   # time to read all rows; replaced from the sensor mode at start
MAC_PORT = 5005


def boot_to_wall():
    """Seconds to add to a boot-clock time to get wall-clock (time.time()) time."""
    return time.time() - time.clock_gettime(time.CLOCK_BOOTTIME)


def settings_path(cam):
    return f"ball_settings_{cam}.json"


def apply_camera(s):
    """Send exposure / gain / white balance to the camera."""
    picam2.set_controls({"AeEnable": False, "ExposureTime": int(s["exposure_us"]),
                         "AnalogueGain": float(s["gain"]),
                         "AwbEnable": False, "ColourGains": tuple(s["colour_gains"])})


def camera_loop():
    t0, n, hits = time.time(), 0, 0
    background = bd.Background(alpha=0.02)       # updated every 2nd frame
    while True:
        req = picam2.capture_request()
        frame = req.make_array("main")          # BGR (Picamera2 "RGB888" = B,G,R bytes)
        md = req.get_metadata()
        req.release()
        # Frame start (first row read out) in wall-clock seconds.
        frame_start = md["SensorTimestamp"] / 1e9 + boot_to_wall()
        exposure_s = md.get("ExposureTime", 0) / 1e6
        with lock:
            s, roi = st["settings"], st["roi"]
        background.prepare(frame)
        ball, mask, cands = bd.find_ball(frame, s, roi, background)
        if n % 2 == 0:
            background.update()
        if sender is not None:
            sock, addr, cam = sender
            with lock:
                fid = st["frame_id"]
            if ball is not None:
                # Rolling-shutter time of the ball's row (see the top of this file).
                t = frame_start + (ball["v"] / MAIN_SIZE[1]) * READOUT_S - exposure_s / 2
                msg = {"cam": cam, "frame_id": fid, "t": round(t, 6),
                       "u": round(ball["u"], 2), "v": round(ball["v"], 2), "r": round(ball["r"], 1)}
                sock.sendto(json.dumps(msg).encode(), addr)
                st["sent"] += 1
            elif n % 25 == 0:                    # heartbeat, about twice a second
                msg = {"cam": cam, "frame_id": fid, "t": round(frame_start, 6), "u": None, "v": None}
                sock.sendto(json.dumps(msg).encode(), addr)
            st["age_ms"] = 1000 * (time.time() - frame_start)   # should be small and positive
        n += 1
        hits += ball is not None
        with lock:
            st.update(frame=frame, mask=mask, ball=ball, cands=cands)
            st["frame_id"] += 1
        if time.time() - t0 >= 1.0:              # stats once a second
            with lock:
                st["fps"], st["hit_rate"] = n / (time.time() - t0), hits / n
            t0, n, hits = time.time(), 0, 0


def render():
    with lock:
        frame, mask, ball, cands = st["frame"], st["mask"], st["ball"], st["cands"]
        view, s = st["view"], st["settings"]
        send = (f"   sending to Mac ({st['sent']} sent, frame age {st['age_ms']:.0f} ms)"
                if sender else "")
        info = (f"{st['fps']:.0f} fps   ball found in {100 * st['hit_rate']:.0f}% of frames{send}\n"
                f"H {s['h_min']}-{s['h_max']}  S>={s['s_min']}  V>={s['v_min']}   "
                f"exp {s['exposure_us'] / 1000:.1f} ms  gain {s['gain']:.1f}")
    if frame is None:
        return None
    img = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR) if view == "mask" else frame
    outline = st["roi"]["outline"] if st["roi"] else None
    ok, jpg = cv2.imencode(".jpg", bd.draw(img, ball, cands, s, info, outline), [cv2.IMWRITE_JPEG_QUALITY, 75])
    return jpg.tobytes()


PAGE = """<!DOCTYPE html><html><head><meta charset="utf-8"><title>ball %(cam)s</title>
<style>body{margin:0;background:#222;color:#ddd;font-family:sans-serif;font-size:14px}
img{width:100%%;max-width:1152px;cursor:crosshair;display:block}
.c{padding:6px 10px}label{display:inline-block;width:150px}input[type=range]{width:300px}
button{margin-right:6px}</style></head><body>
<img id="im" src="/stream.mjpg">
<div class="c"><b>Camera %(cam)s</b> &nbsp; <span id="msg"></span><br>
<button onclick="go('/view?mode=camera')">camera view</button>
<button onclick="go('/view?mode=mask')">mask view</button>
<button onclick="go('/save')">Save settings</button><br>
<div id="sl"></div></div>
<script>
const S=[["h_min","hue min",0,179],["h_max","hue max",0,179],["s_min","saturation min",0,255],
 ["v_min","brightness min",0,255],["min_fill","roundness min",0,1,0.05],
 ["exposure_us","exposure (us)",500,20000,100],["gain","gain",1,16,0.1],
 ["still_diff","'not moving' below",0,80],["ignore_still","ignore still things (1=on)",0,1]];
function go(u){fetch(u).then(r=>r.json()).then(show)}
function show(j){document.getElementById('msg').textContent=j.msg;
 for(const [k]of S){const e=document.getElementById(k);if(e&&document.activeElement!==e){e.value=j.settings[k];
 document.getElementById(k+'_v').textContent=j.settings[k]}}}
let h='';for(const [k,n,a,b,st]of S)h+=`<label>${n}</label><input type=range id=${k} min=${a} max=${b} step=${st||1}
 oninput="document.getElementById('${k}_v').textContent=this.value"
 onchange="go('/set?${k}='+this.value)"> <span id=${k}_v></span><br>`;
document.getElementById('sl').innerHTML=h;
document.getElementById('im').onclick=e=>{const im=e.target;
 go('/sample?x='+Math.round(e.offsetX*1152/im.clientWidth)+'&y='+Math.round(e.offsetY*648/im.clientHeight))};
go('/state');setInterval(()=>go('/state'),2000);
</script></body></html>"""


def make_handler(cam):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def reply(self, body, ctype):
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(body)

        def state(self):
            with lock:
                ball = st["ball"]
                body = {"settings": st["settings"], "msg": st["msg"], "fps": st["fps"],
                        "ball": None if ball is None else {k: ball[k] for k in ("u", "v", "r", "fill")}}
            self.reply(json.dumps(body).encode(), "application/json")

        def do_GET(self):
            url = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(url.query).items()}
            if url.path == "/stream.mjpg":
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                try:
                    while True:
                        jpg = render()
                        if jpg:
                            self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n")
                        time.sleep(0.1)          # ~10 fps to the browser; detection runs at full speed
                except (BrokenPipeError, ConnectionResetError):
                    return
            elif url.path == "/frame.jpg":
                self.reply(render() or b"", "image/jpeg")
            elif url.path == "/raw.jpg":         # camera image without overlay (for testing on the Mac)
                with lock:
                    f = st["frame"]
                self.reply(cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes(), "image/jpeg")
            elif url.path == "/sample":
                with lock:
                    f = st["frame"]
                hsv = bd.sample_hsv(f, float(q["x"]), float(q["y"]))
                with lock:
                    if hsv[1] < 60:
                        # Gray/white/black spot: its hue means nothing. Refuse,
                        # or the detector would start tracking the paper/walls.
                        st["msg"] = (f"clicked color H{hsv[0]} S{hsv[1]} V{hsv[2]} is not colorful "
                                     "(S < 60): not the ball? Hold the ball still and click its middle.")
                    else:
                        st["settings"] = bd.settings_from_sample(st["settings"], hsv)
                        st["msg"] = (f"clicked color H{hsv[0]} S{hsv[1]} V{hsv[2]} -> ranges set. "
                                     "Check the mask view; Save when happy.")
                self.state()
            elif url.path == "/set":
                with lock:
                    for k, v in q.items():
                        if k in st["settings"]:
                            st["settings"][k] = float(v) if k in ("min_fill", "gain") else int(float(v))
                        elif k in bd.DEFAULTS:
                            st["settings"][k] = float(v) if k == "min_fill" else int(float(v))
                    s = dict(st["settings"])
                if "exposure_us" in q or "gain" in q:
                    apply_camera(s)
                self.state()
            elif url.path == "/view":
                with lock:
                    st["view"] = q.get("mode", "camera")
                self.state()
            elif url.path == "/save":
                with lock:
                    s = dict(st["settings"])
                with open(settings_path(cam), "w") as f:
                    json.dump(s, f, indent=2)
                with lock:
                    st["msg"] = f"saved {settings_path(cam)}"
                self.state()
            elif url.path == "/state":
                self.state()
            else:
                self.reply((PAGE % {"cam": cam}).encode(), "text/html")
    return H


def my_ip():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 80))   # any address: just picks the outgoing interface
        return s.getsockname()[0]
    except OSError:
        return socket.gethostname() + ".local"   # no IPv4 address (e.g. IPv6-only hotspot)
    finally:
        s.close()


def main():
    global picam2, sender, READOUT_S
    ap = argparse.ArgumentParser()
    ap.add_argument("cam", choices=["A", "B"])
    ap.add_argument("--exposure", type=int, help="exposure in microseconds (default 4000, or saved)")
    ap.add_argument("--gain", type=float, help="analogue gain (default: keep auto brightness)")
    ap.add_argument("--relight", action="store_true",
                    help="ignore the SAVED exposure / gain / white balance and measure the light fresh "
                         "(use when the light changed, e.g. home -> beach; --beach does this too)")
    ap.add_argument("--fps", type=float, default=50, help="frame rate (max ~56 in this mode)")
    ap.add_argument("--court", nargs=2, type=float, default=[1.16, 0.54], metavar=("L", "W"),
                    help="court dot-to-dot size in meters (default 1.16 0.54)")
    ap.add_argument("--roi-height", type=float, default=0.5, help="search up to this height above the table (m)")
    ap.add_argument("--no-roi", action="store_true", help="search the whole picture")
    ap.add_argument("--mac", help="Mac name (MacBook-Pro-5.local) or IP: send detections there (UDP port 5005)")
    ap.add_argument("--ball-diameter", type=float, default=0.067, help="ball diameter in m (tennis 0.067)")
    ap.add_argument("--roi-margin", type=float, default=0.25, help="search this far outside the court lines (m)")
    ap.add_argument("--min-area", type=int, help="smallest blob area in px (default 60, or saved)")
    ap.add_argument("--beach", action="store_true",
                    help="beach preset: volleyball (0.21 m), 16 x 8 m court, search up to 12 m high "
                         "and 4 m outside the lines, small blobs allowed (far ball)")
    args = ap.parse_args()
    if args.beach:
        args.ball_diameter, args.court = 0.21, [16.0, 8.0]
        args.roi_height = max(args.roi_height, 12.0)
        args.roi_margin = max(args.roi_margin, 4.0)
        if args.min_area is None:
            args.min_area = 12
    bd.BALL_RADIUS = args.ball_diameter / 2
    if args.beach:
        bd.REST_MARGIN = args.roi_margin    # a ball lying in the sand outside the lines still counts
    cam = args.cam

    calib_file = f"cam_{cam}.json"
    if args.no_roi:
        print("searching the whole picture (--no-roi)")
    elif os.path.exists(calib_file):
        with open(calib_file) as f:
            calib = json.load(f)
        roi = bd.court_roi(calib, args.court, (MAIN_SIZE[1], MAIN_SIZE[0]),
                           height=args.roi_height, margin=args.roi_margin)
        if roi is None:
            print(f"{calib_file} has no extrinsics (R, t): searching the whole picture")
        else:
            st["roi"] = roi
            print(f"{calib_file}: searching only above the {args.court[0]} x {args.court[1]} m court "
                  f"(up to {args.roi_height} m), {100 * roi['mask'].mean() / 255:.0f}% of the picture")
    else:
        print(f"no {calib_file} here: searching the whole picture. Copy it from the Mac's calibration/ folder.")

    s = dict(bd.DEFAULTS)
    if os.path.exists(settings_path(cam)):
        with open(settings_path(cam)) as f:
            s.update(json.load(f))
        print("loaded", settings_path(cam))
    if args.min_area is not None:
        s["min_area"] = args.min_area

    frame_us = int(1e6 / args.fps)
    picam2 = Picamera2()
    # Readout time ~ the shortest possible frame time of this sensor mode.
    for mode in picam2.sensor_modes:
        if tuple(mode["size"]) == SENSOR_SIZE and mode.get("fps"):
            READOUT_S = 1 / mode["fps"]
    print(f"rolling-shutter readout time {READOUT_S * 1000:.1f} ms")
    if args.mac:
        # --mac can be a name (MacBook-Pro-5.local) or an IPv4 / IPv6 address:
        # ask the system what it means and open a socket of that kind.
        try:
            fam, _, _, _, addr = socket.getaddrinfo(args.mac, MAC_PORT, type=socket.SOCK_DGRAM)[0]
        except socket.gaierror:
            raise SystemExit(f"can't find the Mac '{args.mac}': check the name/address and that both are on the same network")
        sender = (socket.socket(fam, socket.SOCK_DGRAM), addr, cam)
        print(f"sending detections to {args.mac} ({addr[0]}) port {MAC_PORT}")
    picam2.configure(picam2.create_video_configuration(
        main={"size": MAIN_SIZE, "format": "RGB888"},
        sensor={"output_size": SENSOR_SIZE, "bit_depth": 10},
        controls={"FrameDurationLimits": (frame_us, frame_us)}))
    picam2.start()

    # Let auto exposure / white balance settle once, then freeze them.
    time.sleep(2)
    md = picam2.capture_metadata()
    auto_exp, auto_gain = md["ExposureTime"], md["AnalogueGain"]
    print(f"auto settled: exposure {auto_exp} us, gain {auto_gain:.2f}, colour gains {md['ColourGains']}")
    if args.relight or args.beach:
        # Saved light settings were made somewhere else (e.g. a dark room): start fresh.
        for k in ("exposure_us", "gain", "colour_gains"):
            s.pop(k, None)
        if args.beach and not args.exposure:
            args.exposure = 1500      # bright sun: short exposure stops a fast ball (raise at dusk)
    s.setdefault("colour_gains", list(md["ColourGains"]))
    exposure = args.exposure or s.get("exposure_us", 4000)
    exposure = min(exposure, frame_us - 500)      # can't be longer than one frame
    if args.gain:
        gain = args.gain
    elif "gain" in s and not args.exposure:
        gain = s["gain"]
    else:
        # Same brightness as auto: brightness ~ exposure x gain.
        gain = min(max(auto_gain * auto_exp / exposure, 1.0), 16.0)
    s["exposure_us"], s["gain"] = int(exposure), round(float(gain), 2)
    st["settings"] = s
    apply_camera(s)
    print(f"locked: exposure {s['exposure_us']} us, gain {s['gain']}, white balance fixed")
    if gain >= 16:
        print("  (gain at its max: the room is dark for this exposure; more light helps)")

    threading.Thread(target=camera_loop, daemon=True).start()
    server = DualStackServer(("::", PORT), make_handler(cam))
    server.daemon_threads = True
    print(f"camera {cam} BALL LIVE VIEW: http://{my_ip()}:{PORT}   (Ctrl+C to quit)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        picam2.stop()


if __name__ == "__main__":
    main()
