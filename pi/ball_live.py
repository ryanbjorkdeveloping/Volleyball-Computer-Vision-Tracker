#!/usr/bin/env python3
"""Tennis-ball detector with a LIVE VIEW in the Mac's browser (runs on each Pi).

Usage (on the Pi, from a terminal; copy ball_detect.py next to it):
    python3 ball_live.py A        # on ryanbjork02
    python3 ball_live.py B        # on ryanbjork01
    python3 ball_live.py A --exposure 3000 --fps 50
    python3 ball_live.py A --no-roi      # search the whole picture
    python3 ball_live.py A --mac MacBook-Pro-5.local   # ALSO send detections to the Mac tracker (name or IP)
    python3 ball_live.py B --peer ryanbjork02.local    # LINK to the other camera (same settings)

LIGHT PROFILES (buttons in the page; --profile at start): indoor, sun, shade,
dusk. Each one starts from an exposure that suits that light (short in sun to
stop motion blur), measures the brightness (gain) and white balance fresh, and
uses the default ball colors. Click the ball / move sliders, then Save: the
values are stored under that profile (light_profiles.json) and used the next
time you pick it. "Re-measure brightness" redoes the gain when the light
changes (clouds, sunset) without touching the rest. Linked cameras switch
profile together.

LINKED CAMERAS (--peer <other Pi>): both cameras use the SAME exposure, gain,
white balance and ball color ranges, so the ball looks the same to both.
The camera that starts second copies the first one's settings; after that any
slider change, ball click or Save on either camera is sent to the other one
too. Lens calibration, camera position, search region and minimum blob size
stay per camera.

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
import urllib.request
from urllib.parse import parse_qs, urlencode, urlparse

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
      "msg": "click on the ball to set its color", "link": "not linked (no --peer)", "md": None}
picam2 = None
sender = None      # (socket, (mac_ip, port), cam) when --mac is given
READOUT_S = 1 / 56.0   # time to read all rows; replaced from the sensor mode at start
MAC_PORT = 5005
peer = None            # "http://<other pi>:8000" when --peer is given
# Settings the two cameras share (light + ball color). Everything else stays per camera.
SHARED = ("exposure_us", "gain", "colour_gains", "h_min", "h_max", "s_min", "v_min",
          "min_fill", "still_diff", "ignore_still", "close_px", "open", "profile")

# Light profiles: starting exposure for each kind of light. The gain (brightness)
# and white balance are measured on the spot; anything you Save under a profile
# (ball color, exposure, white balance) replaces these starters next time.
PROFILES = {
    "indoor": {"label": "Indoor (room lights)", "exposure_us": 6000},
    "sun":    {"label": "Outdoor sun",          "exposure_us": 1000},
    "shade":  {"label": "Outdoor cloudy/shade", "exposure_us": 2000},
    "dusk":   {"label": "Dusk / floodlights",   "exposure_us": 4000},
}
PROFILES_FILE = "light_profiles.json"       # home; other places: light_profiles_<place>.json
PLACE_SUFFIX = ""                           # "" = home, "_beach", ...: each place keeps its own ball settings
COLOR_KEYS = ("h_min", "h_max", "s_min", "v_min", "min_fill", "still_diff", "ignore_still", "close_px", "open")
BALL_STARTER = dict(bd.DEFAULTS, open=1)     # starting colors; replaced by bd.BALLS["avp"] with --beach
N_CANDIDATES = 5                     # blobs sent to the Mac per frame


def boot_to_wall():
    """Seconds to add to a boot-clock time to get wall-clock (time.time()) time."""
    return time.time() - time.clock_gettime(time.CLOCK_BOOTTIME)


def settings_path(cam):
    return f"ball_settings_{cam}{PLACE_SUFFIX}.json"


def apply_camera(s):
    """Send exposure / gain / white balance to the camera."""
    picam2.set_controls({"AeEnable": False, "ExposureTime": int(s["exposure_us"]),
                         "AnalogueGain": float(s["gain"]),
                         "AwbEnable": False, "ColourGains": tuple(s["colour_gains"])})


def load_profiles():
    try:
        with open(PROFILES_FILE) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def profile_values(name):
    """Starter values for a profile, replaced by whatever was saved under it."""
    v = {k: BALL_STARTER[k] for k in COLOR_KEYS}
    v["exposure_us"] = PROFILES[name]["exposure_us"]
    v.update(load_profiles().get(name, {}))
    return v


def gain_for(auto_exp, auto_gain, exposure):
    """Same brightness as auto exposure: brightness ~ exposure x gain."""
    return round(min(max(auto_gain * auto_exp / exposure, 1.0), 16.0), 2)


def measure_light(s, wb=True):
    """Let auto exposure (and white balance) run 2 s, then lock: gain chosen so the
    picture is as bright as auto made it, at OUR (short) exposure."""
    picam2.set_controls({"AeEnable": True, "AwbEnable": wb})
    time.sleep(2.0)
    with lock:
        md = dict(st["md"] or {})
    if md:
        s["gain"] = gain_for(md["ExposureTime"], md["AnalogueGain"], s["exposure_us"])
        if wb:
            s["colour_gains"] = [float(x) for x in md["ColourGains"]]
    apply_camera(s)


def peer_url(host, port):
    if ":" in host and not host.startswith("["):        # IPv6 address -> [addr] in a URL
        host = "[" + host.replace("%", "%25") + "]"
    return f"http://{host}:{port}"


def shared_of(s):
    return {k: s[k] for k in SHARED if k in s}


def fetch_from_peer():
    """The other camera's shared settings, or None if it isn't running."""
    try:
        with urllib.request.urlopen(f"{peer}/state", timeout=2) as r:
            return shared_of(json.loads(r.read())["settings"])
    except Exception:
        return None


def push_to_peer(save=False):
    """Send our shared settings to the other camera (in the background)."""
    if not peer:
        return
    with lock:
        data = shared_of(st["settings"])

    def go():
        q = urlencode({"s": json.dumps(data), "save": int(save)})
        try:
            urllib.request.urlopen(f"{peer}/link?{q}", timeout=2).read()
            text = "LINKED: other camera updated" + (" and saved" if save else "")
        except Exception:
            text = f"other camera NOT reachable ({peer}): settings only changed here"
        with lock:
            st["link"] = text
    threading.Thread(target=go, daemon=True).start()


def take_shared(s, data):
    """Copy shared settings into s with the right types."""
    for k, v in data.items():
        if k not in SHARED:
            continue
        if k == "colour_gains":
            s[k] = [float(x) for x in v]
        elif k == "profile":
            if v in PROFILES:
                s[k] = v
        elif k in ("gain", "min_fill"):
            s[k] = float(v)
        else:
            s[k] = int(float(v))


def save_settings(cam):
    """Save the current settings, and store them under the current light profile."""
    with lock:
        s = dict(st["settings"])
    with open(settings_path(cam), "w") as f:
        json.dump(s, f, indent=2)
    name = s.get("profile")
    if name in PROFILES:
        profs = load_profiles()
        profs[name] = {k: v for k, v in shared_of(s).items() if k not in ("profile", "gain")}
        with open(PROFILES_FILE, "w") as f:
            json.dump(profs, f, indent=2)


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
                def row_time(v):
                    return round(frame_start + (v / MAIN_SIZE[1]) * READOUT_S - exposure_s / 2, 6)
                t = row_time(ball["v"])
                # "c" = ALL candidates that passed (best first), each with its own row time,
                # for the Mac's physics filter. u/v/r = the best one (older Mac code uses only that).
                top = bd.top_candidates(cands, N_CANDIDATES)
                msg = {"cam": cam, "frame_id": fid, "t": t,
                       "u": round(ball["u"], 2), "v": round(ball["v"], 2), "r": round(ball["r"], 1),
                       "c": [[round(c["u"], 2), round(c["v"], 2), round(c["r"], 1), row_time(c["v"])]
                             for c in top]}
                sock.sendto(json.dumps(msg).encode(), addr)
                st["sent"] += 1
            elif n % 25 == 0:                    # heartbeat, about twice a second
                msg = {"cam": cam, "frame_id": fid, "t": round(frame_start, 6), "u": None, "v": None}
                sock.sendto(json.dumps(msg).encode(), addr)
            st["age_ms"] = 1000 * (time.time() - frame_start)   # should be small and positive
        n += 1
        hits += ball is not None
        with lock:
            st.update(frame=frame, mask=mask, ball=ball, cands=cands, md=md)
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
                f"exp {s['exposure_us'] / 1000:.1f} ms  gain {s['gain']:.1f}   light: {s.get('profile', '?')}")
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
<div class="c"><b>Camera %(cam)s</b> &nbsp; <span id="msg"></span><br><span id="link" style="color:#8cf"></span><br>
<button onclick="go('/view?mode=camera')">camera view</button>
<button onclick="go('/view?mode=mask')">mask view</button>
<button onclick="go('/save')">Save settings</button><br>
light: <span id="prof"></span> <button onclick="go('/remeasure')">Re-measure brightness</button><br>
<div id="sl"></div></div>
<script>
const S=[["h_min","hue min",0,179],["h_max","hue max",0,179],["s_min","saturation min",0,255],
 ["v_min","brightness min",0,255],["min_fill","roundness min",0,1,0.05],
 ["exposure_us","exposure (us)",500,20000,100],["gain","gain",1,16,0.1],
 ["still_diff","'not moving' below",0,80],["close_px","fill gaps (px)",3,25,2],["ignore_still","ignore still things (1=on)",0,1]];
function go(u){fetch(u).then(r=>r.json()).then(show)}
function show(j){document.getElementById('msg').textContent=j.msg;document.getElementById('link').textContent=j.link||'';
 if(j.profiles)document.getElementById('prof').innerHTML=j.profiles.map(([k,l,sv])=>
  `<button onclick="go('/profile?name=${k}')" style="${j.settings.profile===k?'background:#4c4;font-weight:bold':''}">${l}${sv?' *':''}</button>`).join('')+' <small>(* = has saved values)</small>';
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
                body = {"settings": st["settings"], "msg": st["msg"], "fps": st["fps"], "link": st["link"],
                        "ball": None if ball is None else {k: ball[k] for k in ("u", "v", "r", "fill")}}
            saved = load_profiles()
            body["profiles"] = [[k, p["label"], k in saved] for k, p in PROFILES.items()]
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
                if hsv[1] >= 60:
                    push_to_peer()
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
                if any(k in SHARED for k in q):
                    push_to_peer()
                self.state()
            elif url.path == "/view":
                with lock:
                    st["view"] = q.get("mode", "camera")
                self.state()
            elif url.path == "/save":
                save_settings(cam)
                with lock:
                    st["msg"] = f"saved {settings_path(cam)}" + (" (other camera saves too)" if peer else "")
                push_to_peer(save=True)
                self.state()
            elif url.path == "/profile":         # switch light profile (both cameras)
                name = q.get("name")
                if name in PROFILES:
                    with lock:
                        s = dict(st["settings"])
                        st["msg"] = f"switching to '{PROFILES[name]['label']}': measuring the light (2 s)..."
                    vals = profile_values(name)
                    take_shared(s, vals)
                    s["profile"] = name
                    s["exposure_us"] = min(s["exposure_us"], st["frame_us"] - 500)
                    measure_light(s, wb="colour_gains" not in vals)   # saved white balance is kept
                    with lock:
                        st["settings"] = s
                        st["msg"] = (f"light: {PROFILES[name]['label']}"
                                     + (" (your saved values)" if name in load_profiles() else
                                        " (starter values: click the ball, then Save)"))
                    push_to_peer()
                self.state()
            elif url.path == "/remeasure":       # light changed: new gain, keep everything else
                with lock:
                    s = dict(st["settings"])
                measure_light(s, wb=False)
                with lock:
                    st["settings"] = s
                    st["msg"] = f"brightness re-measured: gain {s['gain']}"
                push_to_peer()
                self.state()
            elif url.path == "/link":            # settings sent by the other camera (not sent back)
                data = json.loads(q.get("s", "{}"))
                with lock:
                    take_shared(st["settings"], data)
                    s = dict(st["settings"])
                    st["link"] = "LINKED: settings received from the other camera"
                    prof = PROFILES.get(st["settings"].get("profile"), {}).get("label", "?")
                    st["msg"] = f"light: {prof} (set from the other camera)"
                apply_camera(s)
                if q.get("save") == "1":
                    save_settings(cam)
                    with lock:
                        st["link"] += " and saved"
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
    global picam2, sender, READOUT_S, peer, PLACE_SUFFIX, PROFILES_FILE
    ap = argparse.ArgumentParser()
    ap.add_argument("cam", choices=["A", "B"])
    ap.add_argument("--exposure", type=int, help="exposure in microseconds (default 4000, or saved)")
    ap.add_argument("--gain", type=float, help="analogue gain (default: keep auto brightness)")
    ap.add_argument("--relight", action="store_true",
                    help="ignore the values SAVED under the light profile: starter exposure, "
                         "default ball colors, fresh white balance")
    ap.add_argument("--fps", type=float, default=50, help="frame rate (max ~56 in this mode)")
    ap.add_argument("--court", nargs=2, type=float, metavar=("L", "W"),
                    help="court size in meters (default: the place's, else 1.16 0.54)")
    ap.add_argument("--place", metavar="FILE", help="court.json written on the Mac (./go.sh): court size, ball size, "
                                                    "search space and starting ball colors of the place")
    ap.add_argument("--roi-height", type=float, help="search up to this height above the table (m)")
    ap.add_argument("--no-roi", action="store_true", help="search the whole picture")
    ap.add_argument("--mac", help="Mac name (MacBook-Pro-5.local) or IP: send detections there (UDP port 5005)")
    ap.add_argument("--ball-diameter", type=float, help="ball diameter in m (tennis 0.067)")
    ap.add_argument("--roi-margin", type=float, help="search this far outside the court lines (m)")
    ap.add_argument("--min-area", type=int, help="smallest blob area in px (default 60, or saved)")
    ap.add_argument("--peer", help="the OTHER camera's Pi (name or IP): share exposure, gain, white balance "
                                   "and ball color with it")
    ap.add_argument("--profile", choices=list(PROFILES),
                    help="light profile at start (default: indoor, or sun with --beach)")
    ap.add_argument("--port", type=int, default=PORT, help="web page port (default 8000)")
    ap.add_argument("--peer-port", type=int, default=PORT, help="the other camera's web port (default 8000)")
    ap.add_argument("--beach", action="store_true",
                    help="beach preset: volleyball (0.21 m), 16 x 8 m court, search up to 12 m high "
                         "and 4 m outside the lines, small blobs allowed (far ball)")
    args = ap.parse_args()
    # What depends on the place. (The lens values K, dist come from cam_<cam>.json: same everywhere.)
    if args.place:
        with open(args.place) as f:
            place = json.load(f)
    elif args.beach:
        place = dict(name="beach", court=[16.0, 8.0], ball=0.21, height=12.0, margin=4.0, scale="large", colors="avp")
    else:
        place = dict(name="home", court=[1.16, 0.54], ball=0.067, height=0.5, margin=0.25, scale="small", colors="tennis")
    large = place["scale"] == "large"
    args.court = args.court or place["court"]                      # typed options win over the place
    args.ball_diameter = args.ball_diameter or place["ball"]
    args.roi_height = args.roi_height if args.roi_height is not None else place["height"]
    args.roi_margin = args.roi_margin if args.roi_margin is not None else place["margin"]
    if place["name"] != "home":
        PLACE_SUFFIX = "_" + place["name"]
        PROFILES_FILE = f"light_profiles{PLACE_SUFFIX}.json"
    bd.BALL_RADIUS = args.ball_diameter / 2
    BALL_STARTER.update(bd.BALLS[place["colors"]])
    if large:
        BALL_STARTER["open"] = 0            # a far ball is a few px: speck removal would erase it
        bd.REST_MARGIN = args.roi_margin    # a ball lying outside the lines still counts
    print(f"place: {place['name']}, court {args.court[0]:g} x {args.court[1]:g} m, "
          f"ball {100 * args.ball_diameter:g} cm")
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
    if large:
        s["min_area"] = 8        # far ball: few colored pixels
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
    profile = args.profile or ("sun" if args.beach or place.get("light") == "ask" else "indoor")
    vals = {k: BALL_STARTER[k] for k in COLOR_KEYS}
    vals["exposure_us"] = PROFILES[profile]["exposure_us"]
    if not args.relight:
        vals = profile_values(profile)
    take_shared(s, vals)
    s["profile"] = profile
    if "colour_gains" not in vals:
        s["colour_gains"] = [float(x) for x in md["ColourGains"]]   # measured just now
    exposure = min(args.exposure or s["exposure_us"], frame_us - 500)   # can't be longer than one frame
    gain = args.gain or gain_for(auto_exp, auto_gain, exposure)          # brightness measured just now
    s["exposure_us"], s["gain"] = int(exposure), float(gain)
    st["frame_us"] = frame_us
    print(f"light profile: {PROFILES[profile]['label']}"
          + (" (saved values)" if profile in load_profiles() and not args.relight else " (starter values)"))
    if args.peer:
        peer = peer_url(args.peer, args.peer_port)
        got = fetch_from_peer()
        if got:
            take_shared(s, got)
            s["exposure_us"] = min(s["exposure_us"], frame_us - 500)
            st["link"] = f"LINKED: copied the other camera's settings at start ({args.peer})"
        else:
            st["link"] = (f"other camera ({args.peer}) not running yet: using this camera's own "
                          "measurement; it copies these when it starts")
        print(st["link"])
    st["settings"] = s
    apply_camera(s)
    print(f"locked: exposure {s['exposure_us']} us, gain {s['gain']}, white balance fixed")
    if gain >= 16:
        print("  (gain at its max: the room is dark for this exposure; more light helps)")

    threading.Thread(target=camera_loop, daemon=True).start()
    server = DualStackServer(("::", args.port), make_handler(cam))
    server.daemon_threads = True
    print(f"camera {cam} BALL LIVE VIEW: http://{my_ip()}:{args.port}   (Ctrl+C to quit)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        picam2.stop()


if __name__ == "__main__":
    main()
