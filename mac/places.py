#!/usr/bin/env python3
"""Places: everything that depends on WHERE you play (runs on the Mac).

Two kinds of numbers, kept strictly apart:

  LENS (K, dist)      belongs to the CAMERA. The same everywhere. Lives only in
                      calibration/cam_A.json / cam_B.json, changed only by
                      calibration/calibrate.py.
  PLACE               court size, net, ball, search space (calibration/places/<name>.json)
                      + where the cameras stood there (calibration/sets/<name>/).
                      Different for every place.

"use" puts a place's camera POSITIONS into cam_A/B.json and never touches the
lens values there.

    python3 mac/places.py list
    python3 mac/places.py measure beach --size 15.8 7.9 --diagonals 17.66 17.67
    python3 mac/places.py measure driveway --size 10 5 --ball 0.21 --net 2.24
    python3 mac/places.py use beach      # exit code 3 = this place needs (re)calibrating
    python3 mac/places.py save beach     # keep the current camera positions for this place
(./go.sh does all of this: ./go.sh places, measure, court, save.)
"""
import argparse
import json
import math
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CALIB = os.path.join(ROOT, "calibration")
POSE_KEYS = ("rvec", "R", "t", "C", "extrinsics")

# court = length, width (m). net = height (m), 0 = none. ball = diameter (m).
# height / margin = the ball is searched up to this high / this far outside the lines (m).
# scale: "small" = table-top tuning, "large" = real-court tuning (far, tiny, fast ball).
# colors = starting ball colors (ball_detect.BALLS). light = "ask" or a light profile.
BUILTIN = {
    "home":   dict(court=[1.16, 0.54], net=0, ball=0.067, height=0.5, margin=0.25,
                   scale="small", colors="tennis", light="indoor"),
    "beach":  dict(court=[16.0, 8.0], net=2.43, ball=0.21, height=12.0, margin=4.0,
                   scale="large", colors="avp", light="ask"),
    "indoor": dict(court=[18.0, 9.0], net=2.43, ball=0.21, height=12.0, margin=4.0,
                   scale="large", colors="avp", light="indoor"),
    "tennis": dict(court=[23.77, 10.97], net=1.07, ball=0.067, height=8.0, margin=4.0,
                   scale="large", colors="tennis", light="ask"),
}


def check_name(name):
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", name):
        raise SystemExit(f"'{name}': use small letters, digits, - and _ in a place name")
    return name


def place_path(name):
    return os.path.join(CALIB, "places", f"{name}.json")


def set_path(name, cam):
    return os.path.join(CALIB, "sets", name, f"cam_{cam}.json")


def cam_path(cam):
    return os.path.join(CALIB, f"cam_{cam}.json")


def read(path):
    with open(path) as f:
        return json.load(f)


def write(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, path)


def names():
    d = os.path.join(CALIB, "places")
    own = [f[:-5] for f in sorted(os.listdir(d)) if f.endswith(".json")] if os.path.isdir(d) else []
    return list(BUILTIN) + [n for n in own if n not in BUILTIN]


def load(name):
    check_name(name)
    if os.path.exists(place_path(name)):
        p = read(place_path(name))
    elif name in BUILTIN:
        p = json.loads(json.dumps(BUILTIN[name]))
    else:
        raise SystemExit(f"no place called '{name}' yet. Make it with your measurements:\n"
                         f"    ./go.sh measure {name} --size LENGTH WIDTH      (meters)")
    p["name"] = name
    return p


def active():
    """The place used last (calibration/court.json), or home."""
    try:
        return read(os.path.join(CALIB, "court.json"))
    except (OSError, ValueError):
        return load("home")


def set_court(name, court, net=None):
    """Store a court size typed in the court app."""
    p = load(name)
    if p["court"] != list(court):
        p.pop("diagonals", None)
    p["court"] = [float(x) for x in court]
    if net is not None:
        p["net"] = float(net)
    write(place_path(name), p)
    write(os.path.join(CALIB, "court.json"), p)


def same_size(a, b):
    return a is not None and all(abs(x - y) < 0.0005 for x, y in zip(a, b))


def square_check(p):
    """Do the measured diagonals fit a true rectangle? Returns (ok, text) or None."""
    if not p.get("diagonals"):
        return None
    (L, W), (d1, d2) = p["court"], p["diagonals"]
    want = math.hypot(L, W)
    skew = abs(d1 ** 2 - d2 ** 2) / (4 * L)        # how far one long side is slid along the other
    off = (d1 + d2) / 2 - want
    ok = skew <= 0.005 * W and abs(off) <= 0.005 * want
    return ok, (f"diagonals {d1:g} / {d2:g} m, a perfect {L:g} x {W:g} m rectangle has {want:.3f} m: "
                f"sides slid by {100 * skew:.1f} cm, average off by {100 * off:+.1f} cm")


def pose_problem(p):
    """Why this place's saved camera positions can't be trusted (None = they are fine)."""
    for cam in "AB":
        if not os.path.exists(set_path(p["name"], cam)):
            return "no camera positions saved for this place yet"
        s, lens = read(set_path(p["name"], cam)), read(cam_path(cam))
        size = s.get("extrinsics", {}).get("court_m")
        if not same_size(size, p["court"]):
            return (f"camera {cam} was calibrated on a court of {size} m, "
                    f"but this place now measures {p['court']} m")
        if s.get("K") != lens["K"] or s.get("dist") != lens["dist"]:
            return f"camera {cam}'s lens was recalibrated after these positions were saved"
    return None


def describe(p):
    return (f"{p['court'][0]:g} x {p['court'][1]:g} m, "
            + (f"net {p['net']:g} m" if p["net"] else "no net")
            + f", ball {100 * p['ball']:g} cm, search {p['height']:g} m high / {p['margin']:g} m outside")


def cmd_list(_):
    for n in names():
        p = load(n)
        why = pose_problem(p)
        print(f"   {n:<10} {describe(p)}\n   {'':<10} cameras: {'calibrated' if not why else why}")


def cmd_measure(a):
    name = check_name(a.name)
    new = name not in names()
    if new:
        if not a.size:
            raise SystemExit(f"'{name}' is a new place: give its size, e.g. --size 10 5 (length width, meters)")
        like = a.like or ("home" if a.size[0] <= 3 else "beach")
        p = dict(load(like), name=name)
        p.pop("diagonals", None)
    else:
        p = load(name)
        if a.like:
            raise SystemExit("--like is only for a new place")
    if a.size:
        if min(a.size) <= 0 or a.size[0] < a.size[1]:
            raise SystemExit("--size is LENGTH WIDTH in meters, the long side first")
        if not same_size(a.size, p["court"]):
            p.pop("diagonals", None)
        p["court"] = list(a.size)
    for k in ("net", "ball", "height", "margin"):
        v = getattr(a, k)
        if v is not None:
            if v < 0 or (k in ("ball", "height") and v == 0):
                raise SystemExit(f"--{k} must be a positive number of meters")
            p[k] = v
    if a.ball is not None and a.ball > 1:
        raise SystemExit("--ball is the diameter in METERS (volleyball 0.21, tennis ball 0.067)")
    if a.colors:
        p["colors"] = a.colors
    if a.diagonals:
        p["diagonals"] = list(a.diagonals)
    write(place_path(name), p)
    print(f"{name}: {describe(p)}   (saved in calibration/places/{name}.json)")
    sq = square_check(p)
    if sq:
        print(("OK: " if sq[0] else "WARNING, not a true rectangle (or a wrong measurement): ") + sq[1])
    why = pose_problem(p)
    if why:
        print(f"needs a court calibration: {why}")


def cmd_use(a):
    p = load(a.name)
    write(os.path.join(CALIB, "court.json"), p)
    why = pose_problem(p)
    if all(os.path.exists(set_path(a.name, c)) for c in "AB"):
        for cam in "AB":
            cur, s = read(cam_path(cam)), read(set_path(a.name, cam))
            for k in POSE_KEYS:                      # positions only: K and dist stay the camera's own
                if k in s:
                    cur[k] = s[k]
            write(cam_path(cam), cur)
    print(f"{a.name}: {describe(p)}")
    sq = square_check(p)
    if sq and not sq[0]:
        print("WARNING, not a true rectangle: " + sq[1])
    if why:
        print(f"needs a court calibration: {why}")
        sys.exit(3)


def cmd_save(a):
    p = load(a.name)
    cams = {c: read(cam_path(c)) for c in "AB"}
    for c, d in cams.items():
        size = d.get("extrinsics", {}).get("court_m")
        if not same_size(size, p["court"]):
            raise SystemExit(f"NOT saved: camera {c} is calibrated on {size} m, but {a.name} measures {p['court']} m. "
                             "Calibrate both cameras with this place's size first.")
    for c, d in cams.items():
        write(set_path(a.name, c), d)      # K/dist are kept only to notice a later lens recalibration
    print(f"camera positions saved for {a.name}")


def main():
    ap = argparse.ArgumentParser(description="court measurements and camera positions per place")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list").set_defaults(fn=cmd_list)
    m = sub.add_parser("measure", help="enter or change a place's measurements")
    m.add_argument("name")
    m.add_argument("--size", nargs=2, type=float, metavar=("LENGTH", "WIDTH"), help="court, meters")
    m.add_argument("--diagonals", nargs=2, type=float, metavar=("D1", "D2"),
                   help="both corner-to-corner distances (m): checks that the court is a true rectangle")
    m.add_argument("--net", type=float, help="net height (m), 0 = none")
    m.add_argument("--ball", type=float, help="ball diameter (m): volleyball 0.21, tennis 0.067")
    m.add_argument("--height", type=float, help="search for the ball up to this height (m)")
    m.add_argument("--margin", type=float, help="search this far outside the lines (m)")
    m.add_argument("--colors", choices=["tennis", "avp"], help="starting ball colors")
    m.add_argument("--like", choices=list(BUILTIN), help="new place: copy the other settings from this one")
    m.set_defaults(fn=cmd_measure)
    for n, fn in (("use", cmd_use), ("save", cmd_save)):
        s = sub.add_parser(n)
        s.add_argument("name")
        s.set_defaults(fn=fn)
    g = sub.add_parser("get", help="print one value (used by go.sh)")
    g.add_argument("name")
    g.add_argument("key")
    g.set_defaults(fn=lambda a: print(load(a.name)[a.key]))
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
