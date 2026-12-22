"""Pick the REAL ball out of many candidates, using 3D + physics. (Used by tracker.py.)

Each Pi sends up to 5 "ball-like" blobs per frame (moving, roughly ball-sized,
roughly ball-colored). Most are junk: shadows, heads, hands, a yellow shirt.
No single picture can tell them apart reliably, but two facts can:

1. TWO CAMERAS. A real object is seen by both cameras, so its two sight lines
   (rays) meet at one point in 3D. A blob in camera A paired with the wrong
   blob in camera B gives rays that miss each other, or meet somewhere
   impossible (under the sand, far outside the court). -> thrown away.

2. GRAVITY. Between two touches, only gravity acts on the ball (air drag is
   small over short pieces), so its path is a PARABOLA:
       X(t) = p + v t + 1/2 g t^2      with g = (0, 0, -9.81) m/s^2
   x and y move at a steady speed, z curves down. A shadow stays on the sand
   (z = 0, no curve), a head moves at a steady height, a hand swings: none of
   them fits a parabola for long. So we link 3D points over time into
   "tracks", fit a parabola to each, and only a track that FITS (small
   leftover error, really falling at about 9.81 m/s^2) counts as the ball.

Bounces and hits break the parabola. Then the old track stops matching and a
new one starts. If its parabola, traced BACK in time, passes through the
spot where the ball was last seen (the contact point), it is the same ball
after a hit/bounce and is accepted after just 4 points. (Being merely
"near" the ball is not enough: a shadow or a head can be near it too.)

A shadow on the sand also fails a simple test: the ball's CENTER can never be
lower than its radius (10.5 cm volleyball, 3.35 cm tennis ball), a shadow is
at 0.

HOW A PARABOLA IS FITTED (least squares, the same idea as triangulation):
subtract the known gravity part, then each axis is a straight line
    X(t) - 1/2 g t^2 = p + v t
so p and v come from a simple straight-line fit. "rms" = the typical distance
(m) between the points and the fitted curve: small for a ball in flight.
"""
from collections import namedtuple

import numpy as np

G = np.array([0.0, 0.0, -9.81])
V_MAX = 35.0      # m/s: faster than any spike (~30 m/s)
MISS_S = 0.15     # s: a track with no new point for this long has ended
WINDOW = 15       # points used to predict where a track goes next

# home = tennis ball over the table (accurate, small); beach = 16 x 8 m court
PRESETS = {
    "home":  dict(max_gap=0.03, margin=0.3, z_max=1.5, gate=0.05, fit_tol=0.015,
                  min_height=0.0, n_confirm=6, min_span=0.20, min_speed=0.3,
                  ground_z=0.017, back_tol=0.05),
    "beach": dict(max_gap=0.15, margin=4.0, z_max=15.0, gate=0.30, fit_tol=0.10,
                  min_height=0.3, n_confirm=8, min_span=0.30, min_speed=2.0,
                  ground_z=0.05, back_tol=0.40),
    # min_span: a NEW flight (not right after a hit) is watched this long (s) before it counts,
    #           long enough to measure that it really falls at ~9.81 m/s^2
    # min_speed: ... and must move at least this fast on average (m/s): heads/hands are slower
    # ground_z: a track whose typical height is below this is lying ON the ground = a shadow
    #           (half the ball's radius: its center is never lower than one radius)
    # back_tol: a new flight must start within this distance of where the ball was last seen
}

Hyp = namedtuple("Hyp", "t X gap uA vA uB vB")   # one possible 3D ball position


def triangulate(Ca, da, Cb, db):
    """Closest points of two rays (camera center C + s * direction d).
    Returns (midpoint, gap between the rays, both in front of the cameras?)."""
    w0 = Ca - Cb
    b, d, e = da @ db, da @ w0, db @ w0
    den = 1.0 - b * b                 # directions are unit length
    if den < 1e-9:
        return None, 1e9, False
    s = (b * e - d) / den             # distance along A's ray
    u = (e - b * d) / den             # distance along B's ray
    Pa, Pb = Ca + s * da, Cb + u * db
    return (Pa + Pb) / 2, float(np.linalg.norm(Pa - Pb)), (s > 0 and u > 0)


def fit(ts, Xs):
    """Parabola with gravity through the points. Returns (t0, p, v, rms):
    position p and velocity v at time t0 (the last point)."""
    t0 = ts[-1]
    tt = ts - t0
    Y = Xs - 0.5 * G * (tt ** 2)[:, None]
    A = np.column_stack([np.ones_like(tt), tt])
    coef, *_ = np.linalg.lstsq(A, Y, rcond=None)
    rms = float(np.sqrt(((Y - A @ coef) ** 2).sum(1).mean())) if len(ts) > 2 else 0.0
    return t0, coef[0], coef[1], rms


def at(f, t):
    t0, p, v, _ = f
    dt = t - t0
    return p + v * dt + 0.5 * G * dt * dt


class Track:
    _next = 1

    def __init__(self, h, origin):
        self.id = Track._next
        Track._next += 1
        self.pts = [h]
        self.confirmed = False
        self.origin = origin             # last ball point when this track started shortly after it (or None)

    @property
    def last_t(self):
        return self.pts[-1].t

    def arrays(self, extra=None, n=WINDOW):
        pts = self.pts[-n:] + ([extra] if extra is not None else [])
        return np.array([p.t for p in pts]), np.array([p.X for p in pts])

    def predict(self, t, gate):
        """Where should this track be at time t, and how far off may a point be?"""
        dt = t - self.last_t
        if len(self.pts) == 1:
            return self.pts[0].X, gate + V_MAX * dt
        f = fit(*self.arrays())
        return at(f, t), gate + 3 * f[3] + 3.0 * dt


class BallFilter:
    def __init__(self, court, preset="home", **overrides):
        self.P = dict(PRESETS[preset], **overrides)
        self.L, self.W = court
        self.tracks = []
        self.last_ball = None            # newest accepted ball point (Hyp)
        self.out = []                    # accepted points not yet collected: (Hyp, track id)
        self.counts = {"hypotheses": 0, "rejected 3D": 0, "ball points": 0, "ball tracks": 0}

    # -- step 1: is this pairing possible at all?
    def valid(self, h):
        P, (x, y, z) = self.P, h.X
        m = P["margin"]
        return (h.gap <= P["max_gap"] and -m <= x <= self.L + m and -m <= y <= self.W + m
                and -0.2 <= z <= P["z_max"])

    def recent_ball(self, h):
        """The last ball point, if it was seen just before h (this may be the
        same ball after a hit or bounce). Checked properly in is_ballistic."""
        b = self.last_ball
        if b is None or not (0 < h.t - b.t < 0.3) or np.linalg.norm(h.X - b.X) > 0.3 + V_MAX * (h.t - b.t):
            return None
        return b

    def fits(self, tr, h, tol):
        """Would the track still be a parabola with this point added?"""
        return fit(*tr.arrays(extra=h))[3] <= tol

    def is_ballistic(self, tr):
        """Has this track shown that it is a ball in flight?"""
        P = self.P
        if len(tr.pts) < 4:
            return False
        ts, Xs = tr.arrays(n=40)
        f = fit(ts, Xs)
        if f[3] > P["fit_tol"]:
            return False                             # not a parabola
        if np.median(Xs[:, 2]) < P["ground_z"]:
            return False                             # lying on the ground: a shadow
        # Same ball after a hit/bounce? Its new parabola must come FROM the contact point.
        after_hit = (tr.origin is not None and ts[-1] - ts[0] >= 0.04
                     and np.linalg.norm(at(f, tr.origin.t) - tr.origin.X) < P["back_tol"])
        if not after_hit:
            if len(tr.pts) < P["n_confirm"] or ts[-1] - ts[0] < P["min_span"]:
                return False
            if Xs[:, 2].max() < P["min_height"]:
                return False                         # stays low: a shadow / something on the sand
            if np.linalg.norm(Xs[-1] - Xs[0]) < P["min_speed"] * (ts[-1] - ts[0]):
                return False                         # too slow: a still object, a walking head
            return self.falls_right(ts, Xs, P["min_span"])
        return self.falls_right(ts, Xs)

    @staticmethod
    def falls_right(ts, Xs, min_span=0.3):
        """Over a long enough piece, the curve itself must be gravity (~ -9.81)."""
        if ts[-1] - ts[0] < min_span:
            return True
        az = 2 * np.polyfit(ts - ts[-1], Xs[:, 2], 2)[0]
        return -16.0 < az < -4.0

    def emit(self, tr, pts):
        for p in pts:
            self.out.append((p, tr.id))
            if self.last_ball is None or p.t >= self.last_ball.t:
                self.last_ball = p
        self.counts["ball points"] += len(pts)

    def take(self):
        """Ball points accepted since the last call (oldest first)."""
        out, self.out = sorted(self.out, key=lambda o: o[0].t), []
        return out

    def summary(self):
        tent = sum(1 for t in self.tracks if not t.confirmed)
        return (f"filter: {self.counts['ball points']} ball points in {self.counts['ball tracks']} flights, "
                f"{tent} candidate tracks, {self.counts['rejected 3D']} impossible pairings")

    # -- one A frame's worth of possible 3D positions
    def update(self, t, hyps):
        P = self.P
        self.counts["hypotheses"] += len(hyps)
        good = [h for h in hyps if self.valid(h)]
        self.counts["rejected 3D"] += len(hyps) - len(good)
        # The same ball can come out several times (slightly different B pairings): keep the best.
        good.sort(key=lambda h: h.gap)
        uniq = []
        for h in good:
            if all(np.linalg.norm(h.X - k.X) > 0.05 for k in uniq):
                uniq.append(h)
        # Tracks that got nothing for a while have ended.
        self.tracks = [tr for tr in self.tracks if t - tr.last_t <= MISS_S]
        # Match points to tracks: closest to each track's prediction first, real ball tracks first.
        pairs = []
        for tr in self.tracks:
            pred, gate = tr.predict(t, P["gate"])
            for j, h in enumerate(uniq):
                d = float(np.linalg.norm(h.X - pred))
                if d <= gate:
                    pairs.append((not tr.confirmed, d, tr, j))
        pairs.sort(key=lambda p: (p[0], p[1]))
        used_tr, used_h = set(), set()
        for _, d, tr, j in pairs:
            if tr.id in used_tr or j in used_h:
                continue
            tol = P["fit_tol"] * (1.5 if tr.confirmed else 2.0)
            if len(tr.pts) >= 3 and not self.fits(tr, uniq[j], tol):
                continue                     # would bend the parabola: e.g. the ball just bounced
            tr.pts.append(uniq[j])
            used_tr.add(tr.id)
            used_h.add(j)
            if tr.confirmed:
                self.emit(tr, [uniq[j]])
        # Unused points may be the start of something new.
        for j, h in enumerate(uniq):
            if j not in used_h:
                self.tracks.append(Track(h, self.recent_ball(h)))
        # Promote tracks that now look like a ball in flight; demote ones that stopped falling right.
        for tr in self.tracks:
            if not tr.confirmed and self.is_ballistic(tr):
                tr.confirmed = True
                self.counts["ball tracks"] += 1
                self.emit(tr, tr.pts)        # its earlier points were the ball too
            elif tr.confirmed and not self.falls_right(*tr.arrays(n=40)):
                tr.confirmed = False
        if len(self.tracks) > 80:            # lots of junk: forget the oldest unconfirmed
            keep = [tr for tr in self.tracks if tr.confirmed]
            rest = sorted((tr for tr in self.tracks if not tr.confirmed), key=lambda tr: tr.last_t)
            self.tracks = keep + rest[-(80 - len(keep)):]
