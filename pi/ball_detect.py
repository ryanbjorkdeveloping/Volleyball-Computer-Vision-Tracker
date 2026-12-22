"""Find a tennis ball in one camera frame by its color. (Used by ball_live.py.)

No camera code in here, so it can be tested on the Mac with saved photos.

HOW IT WORKS
1. HSV instead of BGR. A pixel's B, G, R numbers all change when the light
   gets brighter or darker, so "yellow" is hard to describe in BGR. HSV splits
   a color into
     H = hue        which color (OpenCV: 0..179, half of the usual 0..360 deg;
                    red ~0, yellow ~30, green ~60, blue ~120)
     S = saturation how strong the color is (0 = gray/white, 255 = vivid)
     V = value      how bright (0 = black, 255 = bright)
   A tennis ball is "H about 25-45, S high", in sun or shade; only V changes.
   White paper has S ~0, so it is ignored even though it is bright.
2. Threshold: keep pixels inside the H/S/V ranges -> a black/white "mask".
3. Clean the mask: OPEN (shrink, then grow back) removes specks of noise,
   CLOSE (grow, then shrink back) fills small holes, e.g. the ball's seam.
4. Blobs: each connected white region is a candidate. The ball is the one
   that is ROUND (fills most of its enclosing circle) and of a plausible size.
5. Its center = the blob's center of mass ("moments"): an average over all
   its pixels, so it is more precise than one pixel.
"""
import cv2
import numpy as np

DEFAULTS = {
    "h_min": 22, "h_max": 45,   # hue range (tennis ball optic yellow ~ 28-40)
    "s_min": 90,                # minimum saturation: excludes white/gray/beige
    "v_min": 70,                # minimum brightness: excludes dark shadows
    "min_area": 60,             # px; a 6.7 cm ball 2 m away is ~16 px wide (~200 px area)
    "max_area": 20000,
    "min_fill": 0.55,           # outline area / enclosing circle area (1 = perfect disc)
    "ignore_still": 1,          # 1 = ignore blobs that match the empty-room picture
    "still_diff": 20,           # color levels: below this a blob counts as "not moving"
    "close_px": 7,              # CLOSE size: fills holes/gaps in the ball's mask up to about this size
}

# Starting color settings per ball (until you click the ball and Save under a light profile).
BALLS = {
    "tennis": {**{k: DEFAULTS[k] for k in ("h_min", "h_max", "s_min", "v_min", "min_fill", "close_px")}, "open": 1},
    # Beach: Wilson AVP OPTX (official AVP ball): optic-yellow + BLACK panels, orange/red accents.
    # Hue range covers orange (~10) to yellow (~35); saturation >= 130 because optic yellow is
    # ~230 and beige sand only ~80 (keeps sand grain out of the mask). The black panels have no color, so the
    # mask sees only the yellow/orange parts: a bigger CLOSE bridges the black gaps, and the
    # roundness check is looser (the blob is dented and changes as the ball spins).
    # Still a starting point: click the ball in the live view at the court and Save.
    # No OPEN (speck removal): the far ball is only ~3-5 px across and OPEN would erase it;
    # specks that get through are junk the Mac's physics filter throws away.
    "avp": {"h_min": 8, "h_max": 38, "s_min": 130, "v_min": 80, "min_fill": 0.45, "close_px": 11, "open": 0},
}

BALL_RADIUS = 0.0335   # m, tennis ball (6.7 cm across)
SIZE_TOLERANCE = (0.5, 1.6)  # moving ball: radius from 0.5 x smallest to 1.6 x biggest expected
REST_MARGIN = 0.08           # m: a still ball must lie within 8 cm of the court lines
REST_TOLERANCE = (0.7, 1.3)  # still ball: radius within -30%/+30% of a ball resting on the court

_OPEN = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
_CLOSE = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))


_CLOSE_CACHE = {7: _CLOSE}


def make_mask(bgr, s):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (s["h_min"], s["s_min"], s["v_min"]), (s["h_max"], 255, 255))
    if s.get("open", 1):
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, _OPEN)   # off for a far, tiny ball: it would erase it
    k = int(s.get("close_px", 7)) | 1                  # odd size
    if k not in _CLOSE_CACHE:
        _CLOSE_CACHE[k] = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, _CLOSE_CACHE[k])


def top_candidates(cands, n=5):
    """The blobs that passed every check, best first (score = area * roundness^2).
    These all go to the Mac, whose physics filter picks the real ball."""
    ok = [c for c in cands if not c["why"]]
    return sorted(ok, key=lambda c: c["area"] * c["fill"] ** 2, reverse=True)[:n]


class Background:
    """A slowly-updated picture of the EMPTY room (a running average:
    bg = (1 - a) * bg + a * frame, so each new frame counts a little; with
    a = 0.02 every 2nd frame at 50 fps it forgets in ~2 s). Things that never
    move (a pumpkin, the fridge) match it; a moving ball does not.
    It compares COLOR, not brightness: a yellow ball on white paper has about
    the same brightness, but very different blue. Kept at half size (fast).
    Side effect: a ball lying still for a few seconds fades into it too."""
    def __init__(self, alpha=0.02, scale=0.5):
        self.alpha, self.scale, self.bg, self.cur = alpha, scale, None, None

    def prepare(self, bgr):
        """Call once per frame, before find_ball."""
        self.cur = cv2.resize(bgr, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA)

    def update(self):
        if self.bg is None:
            self.bg = self.cur.astype(np.float32)
        else:
            cv2.accumulateWeighted(self.cur, self.bg, self.alpha)

    def change(self, contour):
        """How different the blob is from the empty room: mean over its
        pixels of the largest B/G/R difference, in levels (0-255)."""
        if self.bg is None or self.cur is None:
            return 255.0
        c = (contour * self.scale).astype(np.int32)
        x, y, w, h = cv2.boundingRect(c)
        w, h = max(w, 1), max(h, 1)
        m = np.zeros((h, w), np.uint8)
        cv2.drawContours(m, [c - [x, y]], -1, 255, -1)
        diff = cv2.absdiff(self.cur[y:y + h, x:x + w], cv2.convertScaleAbs(self.bg[y:y + h, x:x + w]))
        return float(cv2.mean(diff.max(axis=2), mask=m)[0])


def find_ball(bgr, s, roi=None, background=None):
    """Return (ball, mask, candidates).
    ball = dict(u, v, r, area, fill) for the best blob, or None.
    candidates = every blob considered, with the reason it was rejected.
    roi = optional result of court_roi(): only look inside it.
    Cropping to the ROI rectangle first also makes it much faster."""
    if roi is not None:
        roi_mask, (x0, y0, w, h) = roi["mask"], roi["rect"]
        mask = np.zeros(bgr.shape[:2], np.uint8)
        crop = make_mask(bgr[y0:y0 + h, x0:x0 + w], s)
        mask[y0:y0 + h, x0:x0 + w] = cv2.bitwise_and(crop, roi_mask[y0:y0 + h, x0:x0 + w])
    else:
        mask = make_mask(bgr, s)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best, cands = None, []
    for c in contours:
        area = cv2.contourArea(c)
        if area < s["min_area"]:
            continue                          # specks: not even worth listing
        # Roundness from the blob's OUTLINE (convex hull): a dull ball's shaded
        # half or its seam can drop out of the mask, leaving a dented blob,
        # but its outline is still round. fill = hull area / enclosing circle area.
        hull = cv2.convexHull(c)
        (cx, cy), r = cv2.minEnclosingCircle(hull)
        fill = cv2.contourArea(hull) / (np.pi * r * r + 1e-9)
        cand = {"u": cx, "v": cy, "r": r, "area": area, "fill": fill, "why": ""}
        size_ok, iy, ix = True, 0, 0
        if roi is not None:
            # Compare with how big a real ball can look at this spot (see court_roi).
            k = roi["step"]
            iy = int(np.clip(cy // k, 0, roi["r_max"].shape[0] - 1))
            ix = int(np.clip(cx // k, 0, roi["r_max"].shape[1] - 1))
            lo_r = SIZE_TOLERANCE[0] * roi["r_min"][iy, ix]
            hi_r = SIZE_TOLERANCE[1] * roi["r_max"][iy, ix]
            size_ok = lo_r <= r <= hi_r
        still = False
        if background is not None and s.get("ignore_still", 1):
            still = background.change(c) < s.get("still_diff", 20)
        resting_ok, r_rest = True, 0.0
        if still and roi is not None:
            # Something that is not moving can only be the ball if it is
            # RESTING ON THE COURT: then we know exactly how big it must look.
            r_rest = roi["r_table"][iy, ix]
            resting_ok = r_rest > 0 and REST_TOLERANCE[0] * r_rest <= r <= REST_TOLERANCE[1] * r_rest
        if area > s["max_area"]:
            cand["why"] = "too big"
        elif still and (roi is None or not resting_ok):
            cand["why"] = ("not moving, not a ball resting on the court" if roi is not None
                           else "not moving (part of the room)")
        elif not size_ok and not still:
            cand["why"] = f"size {r:.0f}px, ball here {lo_r:.0f}-{hi_r:.0f}"
        elif fill < s["min_fill"]:
            cand["why"] = "not round"
        else:
            # Center = center of mass of the hull (an average over its whole area).
            m = cv2.moments(hull)
            cand["u"], cand["v"] = m["m10"] / m["m00"], m["m01"] / m["m00"]
            # Prefer big AND round: score = area * fill^2.
            if best is None or area * fill ** 2 > best["area"] * best["fill"] ** 2:
                best = cand
        cands.append(cand)
    return best, mask, cands


def court_roi(calib, size, shape, height=0.5, margin=0.25, step=4):
    """Where can the ball be in this camera's picture? Everything whose line
    of sight passes through the 3D box over the court (court + margin, from
    the table up to `height` meters). Walls, couch, TV etc. are ignored.

    For each pixel (every `step` px, then scaled up): undistort it -> ray
    direction in camera coords (x, y, 1) -> world coords (R^T) -> does the
    ray from the camera center C hit the box? ("slab test": along each axis
    the ray is inside the box's slab between two distances; it hits the box
    if the three intervals overlap.)
    Returns a dict (mask, rect, outline, r_min, r_max) or None if there is no
    extrinsic calibration."""
    if "rvec" not in calib:
        return None
    K, dist = np.array(calib["K"]), np.array(calib["dist"])
    R, C = np.array(calib["R"]), np.array(calib["C"])
    L, W = size
    lo = np.array([-margin, -margin, 0.0])
    hi = np.array([L + margin, W + margin, height])
    h, w = shape
    us, vs = np.meshgrid(np.arange(0, w, step), np.arange(0, h, step))
    pix = np.stack([us, vs], -1).reshape(-1, 1, 2).astype(np.float64)
    n = cv2.undistortPoints(pix, K, dist).reshape(-1, 2)
    d = np.column_stack([n, np.ones(len(n))]) @ R          # each row = R^T (x, y, 1)
    d = np.where(np.abs(d) < 1e-12, 1e-12, d)
    t1, t2 = (lo - C) / d, (hi - C) / d
    t_in = np.minimum(t1, t2).max(axis=1)
    t_out = np.maximum(t1, t2).min(axis=1)
    hit = (t_out >= np.maximum(t_in, 0)).reshape(us.shape).astype(np.uint8) * 255
    mask = cv2.resize(hit, (w, h), interpolation=cv2.INTER_NEAREST)
    mask = cv2.dilate(mask, np.ones((2 * step + 1, 2 * step + 1), np.uint8))  # a little slack
    x, y, bw, bh = cv2.boundingRect(mask)
    outline, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    # How big can a ball look at each pixel? Because d has forward part 1,
    # t is the DEPTH. The ball is nearest where the ray enters the box (t_in)
    # -> biggest it can look there; farthest where it leaves (t_out). To get
    # its size in pixels INCLUDING the lens distortion (the wide lens squeezes
    # things near the picture edges), put a point at that depth on the ray and
    # a second one 3.35 cm (one ball radius) to the camera's right, project
    # both through the full camera model and measure the pixel distance.
    rvec, tvec = np.array(calib["rvec"]), np.array(calib["t"])

    def radius_at(depth):
        P = C + np.clip(depth, 0.05, None)[:, None] * d
        Q = P + BALL_RADIUS * R[0]                     # R[0] = camera's right axis in world
        p, _ = cv2.projectPoints(P, rvec, tvec, K, dist)
        q, _ = cv2.projectPoints(Q, rvec, tvec, K, dist)
        return np.linalg.norm(p - q, axis=2).reshape(us.shape).astype(np.float32)

    r_max = radius_at(t_in)
    r_min = radius_at(t_out)
    # A ball RESTING on the court has its center one radius above the table.
    # Where does each pixel's ray reach that height, is it on the court
    # (+ margin), and how big would the ball look there? 0 = not possible.
    t_rest = (BALL_RADIUS - C[2]) / d[:, 2]               # only rays going down reach it
    P = C + t_rest[:, None] * d
    m2 = REST_MARGIN                                       # resting = on the table itself
    on_court = ((t_rest > 0) & (P[:, 0] >= -m2) & (P[:, 0] <= L + m2)
                & (P[:, 1] >= -m2) & (P[:, 1] <= W + m2)).reshape(us.shape)
    r_table = np.where(on_court, radius_at(np.where(t_rest > 0, t_rest, 1.0)), 0).astype(np.float32)
    return {"mask": mask, "rect": (x, y, bw, bh), "outline": outline,
            "r_min": r_min, "r_max": r_max, "r_table": r_table, "step": step}


def sample_hsv(bgr, u, v, half=4):
    """Median H, S, V in a small square around pixel (u, v): used when you
    click on the ball in the live view, to set the color ranges from it."""
    h, w = bgr.shape[:2]
    u, v = int(np.clip(u, 0, w - 1)), int(np.clip(v, 0, h - 1))
    patch = bgr[max(v - half, 0):v + half + 1, max(u - half, 0):u + half + 1]
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV).reshape(-1, 3)
    return [int(x) for x in np.median(hsv, axis=0)]


def settings_from_sample(s, hsv, h_margin=8):
    """Center the hue range on the sampled color; set S/V floors below it."""
    h, sat, val = hsv
    s = dict(s)
    s["h_min"], s["h_max"] = max(h - h_margin, 0), min(h + h_margin, 179)
    s["s_min"] = int(max(40, sat * 0.5))
    s["v_min"] = int(max(40, val * 0.4))
    return s


def draw(bgr, ball, cands, s, info="", roi_poly=None):
    """Overlay for the live view: green circle = the ball, gray = rejected blobs,
    cyan outline = where the detector looks (the region above the court)."""
    out = bgr.copy()
    if roi_poly is not None:
        cv2.polylines(out, roi_poly, True, (255, 255, 0), 1)
    for c in cands:
        if c is ball or c["why"].startswith("not moving"):
            continue                      # still room objects: not drawn (too many)
        cv2.circle(out, (int(c["u"]), int(c["v"])), int(c["r"]), (160, 160, 160), 1)
        cv2.putText(out, c["why"], (int(c["u"] + c["r"] + 3), int(c["v"])),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (160, 160, 160), 1)
    if ball:
        u, v, r = int(round(ball["u"])), int(round(ball["v"])), int(round(ball["r"]))
        cv2.circle(out, (u, v), r + 3, (0, 255, 0), 2)
        cv2.drawMarker(out, (u, v), (0, 0, 255), cv2.MARKER_CROSS, 10, 1)
        label = f"ball ({ball['u']:.1f}, {ball['v']:.1f}) r={ball['r']:.0f} round={ball['fill']:.2f}"
        cv2.putText(out, label, (u + r + 6, v - r), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
        cv2.putText(out, label, (u + r + 6, v - r), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    for i, line in enumerate(info.split("\n")):
        cv2.putText(out, line, (10, 25 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
        cv2.putText(out, line, (10, 25 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    return out
