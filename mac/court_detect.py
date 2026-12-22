"""Find a court's 4 corners in one camera picture, and the camera pose from them.

Used by mac/court_app.py. Works for the beach court (tape lines on sand) and
for any rectangle drawn with lines that stand out from what is around them.

HOW THE DETECTION WORKS
1. Straighten the picture. The wide lens bends straight lines into curves.
   With the camera's K and dist we "undistort" the picture: every pixel goes
   where a perfect pinhole camera would have put it, and court lines become
   straight again (so a straight-line finder can find them).
2. Line pixels. Sand is roughly one color over a large area; tape is a thin
   stripe of a different color. For every pixel we compare its color with
   the typical color around it (a big median blur = "the sand here"). Pixels
   that differ a lot are candidates; big blobs (people, bags, shadows) are
   removed by keeping only THIN structures.
3. Straight lines. The Hough transform lets every line pixel vote for all
   the lines through it; real lines collect many votes. We keep the ~10
   strongest different lines and refit each to its pixels.
4. Pick the court. Try every set of 4 lines as the court's 4 sides. A good
   set (a) has tape along most of each side between the corners and (b)
   really looks like a 16 x 8 rectangle seen through THIS camera. (b) uses
   K: the homography from a rectangle to the picture has two columns h1, h2
   that must be perpendicular, with lengths in the ratio long side / short
   side. That also tells us which sides are the long ones.
"""
import itertools

import cv2
import numpy as np

CANVAS = 1.4     # undistorted picture is this much bigger than the original (keeps the edges)


class Straightener:
    """Maps between the raw (distorted) picture and a straightened one."""

    def __init__(self, K, dist, size):
        self.K, self.dist = np.asarray(K, float), np.asarray(dist, float)
        w, h = size
        self.size = (w, h)
        self.cw, self.ch = int(w * CANVAS), int(h * CANVAS)
        self.newK = self.K.copy()
        self.newK[0, 2] += (self.cw - w) / 2
        self.newK[1, 2] += (self.ch - h) / 2
        self.map1, self.map2 = cv2.initUndistortRectifyMap(
            self.K, self.dist, None, self.newK, (self.cw, self.ch), cv2.CV_32FC1)
        # Which straightened pixels come from inside the real picture?
        self.valid = ((self.map1 >= 0) & (self.map1 <= w - 1) &
                      (self.map2 >= 0) & (self.map2 <= h - 1)).astype(np.uint8)

    def straighten(self, img):
        return cv2.remap(img, self.map1, self.map2, cv2.INTER_LINEAR)

    def to_normalized(self, pts):          # straightened px -> pinhole f = 1 coordinates
        pts = np.asarray(pts, float).reshape(-1, 2)
        return (pts - self.newK[[0, 1], [2, 2]]) / self.newK[[0, 1], [0, 1]]

    def to_raw(self, pts):                 # straightened px -> raw (distorted) px
        n = self.to_normalized(pts)
        P = np.column_stack([n, np.ones(len(n))])
        p, _ = cv2.projectPoints(P, np.zeros(3), np.zeros(3), self.K, self.dist)
        return p.reshape(-1, 2)

    def from_raw(self, pts):               # raw px -> straightened px
        pts = np.asarray(pts, float).reshape(-1, 1, 2)
        n = cv2.undistortPoints(pts, self.K, self.dist).reshape(-1, 2)
        return n * self.newK[[0, 1], [0, 1]] + self.newK[[0, 1], [2, 2]]


def line_mask(img, color="auto", width=11, thr=6.0):
    """Pixels that look like court tape, in the RAW picture: thin stripes whose
    color differs from BOTH sides. A "top-hat" filter does exactly that: it
    keeps bright structures narrower than `width` px (black-hat: dark ones) and
    ignores big things (people, shadows, the sky/sand boundary). We run it on
    the brightness (L) and the two color channels (a = green-red,
    b = blue-yellow) and keep the strongest response, measured in units of
    the picture's own noise."""
    lab = cv2.cvtColor(cv2.GaussianBlur(img, (3, 3), 0), cv2.COLOR_BGR2LAB)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (width, width))
    L, a, b = cv2.split(lab)

    def top(c):
        return cv2.morphologyEx(c, cv2.MORPH_TOPHAT, k).astype(np.float32)

    def black(c):
        return cv2.morphologyEx(c, cv2.MORPH_BLACKHAT, k).astype(np.float32)

    responses = {"white": [top(L)], "dark": [black(L)], "blue": [black(b)], "red": [top(a)]}
    if color == "auto":
        chans = [top(L), black(L), top(a), black(a), top(b), black(b)]
    else:
        chans = responses[color]
    score = np.zeros(L.shape, np.float32)
    for r in chans:
        # A light blur: random grain averages out, a stripe 2+ px wide survives.
        r = cv2.GaussianBlur(r, (0, 0), 1.0)
        sigma = 1.4826 * np.median(np.abs(r - np.median(r))) + 0.3
        score = np.maximum(score, r / sigma)
    mask = (score > thr).astype(np.uint8) * 255
    # Drop small specks (footprints, grain): tape forms long connected pieces.
    n, lab_img, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep = np.zeros(n, bool)
    keep[1:] = np.maximum(stats[1:, cv2.CC_STAT_WIDTH], stats[1:, cv2.CC_STAT_HEIGHT]) >= 30
    return (keep[lab_img] * 255).astype(np.uint8)


def find_lines(mask, n_max=10, min_votes=50, min_pts=30):
    """Strongest straight lines, one at a time: find the best line, refit it
    to its pixels, ERASE those pixels, repeat. (Erasing stops one thick tape
    line from showing up as several almost-identical lines.)
    Each line is (nx, ny, c) with nx*x + ny*y = c and (nx, ny) of length 1."""
    work = mask.copy()
    out = []
    for _ in range(n_max):
        lines = cv2.HoughLines(work, 2, np.pi / 360, threshold=min_votes)
        if lines is None:
            break
        rho, theta = lines[0, 0]
        ys, xs = np.nonzero(work)
        pts = np.column_stack([xs, ys]).astype(np.float32)
        n = np.array([np.cos(theta), np.sin(theta)])
        close = np.abs(pts @ n - rho) < 6
        near = pts[close]
        if len(near) < min_pts:
            break
        vx, vy, x0, y0 = cv2.fitLine(near, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        nn = np.array([-vy, vx])
        line = (float(nn[0]), float(nn[1]), float(nn @ np.array([x0, y0])))
        # erase everything within 9 px of the refit line
        d = np.abs(pts @ nn - line[2])
        gone = pts[d < 9].astype(int)
        work[gone[:, 1], gone[:, 0]] = 0
        out.append(line)
    return out


def intersect(l1, l2):
    A = np.array([[l1[0], l1[1]], [l2[0], l2[1]]])
    if abs(np.linalg.det(A)) < 1e-6:
        return None
    return np.linalg.solve(A, [l1[2], l2[2]])


def rect_shape(norm_corners):
    """For 4 corners (pinhole f = 1 coords, in order around): how long is side
    0-1 compared with side 0-3 (as a rectangle in the world), and how far from
    90 degrees is it (cosine)? Uses the homography columns h1, h2."""
    sq = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])
    H = cv2.getPerspectiveTransform(sq, np.float32(norm_corners))
    h1, h2 = H[:, 0], H[:, 1]
    ratio = np.linalg.norm(h1) / np.linalg.norm(h2)
    cos = abs(h1 @ h2) / (np.linalg.norm(h1) * np.linalg.norm(h2))
    return ratio, cos


def convex(q):
    s = [np.cross(q[(i + 1) % 4] - q[i], q[(i + 2) % 4] - q[(i + 1) % 4]) for i in range(4)]
    return all(x > 0 for x in s) or all(x < 0 for x in s)


def side_cover(q, near, st, closed=True):
    """For each side of polygon q (straightened px): fraction of its length
    with tape within 3 px (only counting the part inside the real picture)."""
    cover, perim = [], 0.0
    for i in range(4):
        p0, p1 = q[i], q[(i + 1) % 4]
        n = max(int(np.linalg.norm(p1 - p0) / 4), 8)
        s = p0 + np.linspace(0.03, 0.97, n)[:, None] * (p1 - p0)
        xi = np.clip(s[:, 0].astype(int), 0, st.cw - 1)
        yi = np.clip(s[:, 1].astype(int), 0, st.ch - 1)
        inside = st.valid[yi, xi] > 0
        hit = (near[yi, xi] <= 3) & inside
        cover.append(hit.sum() / max(inside.sum(), 1) if inside.sum() > 3 else 0.0)
        perim += np.linalg.norm(p1 - p0)
    return np.array(cover), perim


def overshoot(q, near, st):
    """Tape should STOP at a real corner. For each corner, look along both of
    its sides a little PAST the corner (12% of the side, at least 15 px):
    how much tape is there? Returns the mean fraction (0 = clean corners)."""
    vals = []
    for i in range(4):
        for j in (i - 1, i + 1):
            p, o = q[i], q[j % 4]
            d = p - o
            ext = max(0.12 * np.linalg.norm(d), 15.0) / (np.linalg.norm(d) + 1e-9)
            s = p + np.linspace(0.15, 1.0, 10)[:, None] * ext * d
            xi = np.clip(s[:, 0].astype(int), 0, st.cw - 1)
            yi = np.clip(s[:, 1].astype(int), 0, st.ch - 1)
            inside = st.valid[yi, xi] > 0
            if inside.sum() >= 3:
                vals.append(((near[yi, xi] <= 3) & inside).sum() / inside.sum())
    return float(np.mean(vals)) if vals else 0.0


def to_norm_line(l, st):
    """Line nx*u + ny*v = c in straightened px -> homogeneous line in f = 1 coords."""
    fx, fy, cx, cy = st.newK[0, 0], st.newK[1, 1], st.newK[0, 2], st.newK[1, 2]
    return np.array([l[0] * fx, l[1] * fy, -(l[2] - l[0] * cx - l[1] * cy)])


def complete_three(la, lc, lb, st, want):
    """Court seen on 3 sides: a and b parallel (in the world), c joins them.
    Where must the missing 4th side be? Lines a and b meet at a vanishing
    point v1 = the world direction of a and b, seen from the camera. The
    direction of c is perpendicular to it (in the world), and lies on c.
    Those two directions give the ground plane's tilt; put the two known
    corners on that plane in 3D, measure side c, step along a and b by
    `want` times (or 1/want times) that length, and project back. Returns
    a list of candidate quads (straightened px)."""
    A, B, Cl = (to_norm_line(l, st) for l in (la, lb, lc))
    v1 = np.cross(A, B)
    v2 = np.cross(Cl, v1)                    # on c, and perpendicular to v1
    if np.linalg.norm(v1) < 1e-9 or np.linalg.norm(v2) < 1e-9:
        return []
    d1, d2 = v1 / np.linalg.norm(v1), v2 / np.linalg.norm(v2)
    N = np.cross(d1, d2)
    corners = []
    for l1, l2 in ((A, Cl), (B, Cl)):
        x = np.cross(l1, l2)
        if abs(x[2]) < 1e-12:
            return []
        corners.append(np.array([x[0] / x[2], x[1] / x[2], 1.0]))
    k0, k1 = (N @ r for r in corners)
    if abs(k0) < 1e-9 or abs(k1) < 1e-9 or np.sign(k0) != np.sign(k1):
        return []
    X0, X1 = corners[0] / k0, corners[1] / k1   # on the plane N.X = 1 (scale doesn't matter)
    if X0[2] < 0:
        X0, X1 = -X0, -X1
    side = np.linalg.norm(X1 - X0)
    out = []
    for ratio in (want, 1 / want):
        for sign in (1, -1):
            X3 = X0 + sign * ratio * side * d1
            X2 = X1 + sign * ratio * side * d1
            if X2[2] <= 0.01 or X3[2] <= 0.01:
                continue
            q = np.array([X0, X1, X2, X3])
            px = q[:, :2] / q[:, 2:3] * st.newK[[0, 1], [0, 1]] + st.newK[[0, 1], [2, 2]]
            out.append(px)
    return out


def tape_end(O, direction, near, st, step=2.0):
    """Walk from corner O along `direction` (unit, straightened px) while there
    is tape; small gaps (sand over the tape, a foot) are allowed. Returns the
    last tape point and the run length in px."""
    last, gap, t = 0.0, 0.0, step
    while True:
        p = O + t * direction
        xi, yi = int(p[0]), int(p[1])
        if not (0 <= xi < st.cw and 0 <= yi < st.ch) or st.valid[yi, xi] == 0:
            break
        if near[yi, xi] <= 3:
            last, gap = t, 0.0
        else:
            gap += step
            if gap > max(25.0, 0.08 * last):
                break
        t += step
    return O + last * direction, last


def complete_two(l1, l2, near, st, K, dist, size_m):
    """Only 2 sides seen, meeting at corner O: the tape on each runs to the
    next corner. That gives 3 corners with known court positions, enough to
    solve the camera pose (P3P) and project the 4th corner."""
    O = intersect(l1, l2)
    if O is None:
        return []
    ends = []
    for l in (l1, l2):
        dvec = np.array([-l[1], l[0]])
        runs = [tape_end(O, sgn * dvec, near, st) for sgn in (1, -1)]
        e, run = max(runs, key=lambda r: r[1])
        if run < 40:
            return []
        ends.append(e)
    L, W = size_m
    out = []
    raw = st.to_raw(np.array([O, ends[0], ends[1]]))
    for w1, w2 in (((L, 0, 0), (0, W, 0)), ((0, W, 0), (L, 0, 0))):
        world = np.array([(0, 0, 0), w1, w2], float)
        try:
            n, rvecs, tvecs = cv2.solveP3P(world, raw.reshape(-1, 1, 2), K, dist, flags=cv2.SOLVEPNP_P3P)
        except cv2.error:
            continue
        for rv, tv in zip(rvecs, tvecs):
            Rm, _ = cv2.Rodrigues(rv)
            Cw = -Rm.T @ tv.ravel()
            if abs(Cw[2]) < 0.05:
                continue
            X = np.array([[w1[0] + w2[0], w1[1] + w2[1], 0.0]])
            p4, _ = cv2.projectPoints(X, rv, tv, K, dist)
            q = np.array([O, ends[0], st.from_raw(p4.reshape(1, 2))[0], ends[1]])
            out.append(q)
    return out


def _detect(img, K, dist, size_m, color, thr):
    """Returns dict(corners=[4 raw px, side 0-1 = a LONG side], score, sides=[polylines],
    mask=straightened line mask, n_lines, inferred_side) ; corners None if not found."""
    h, w = img.shape[:2]
    st = Straightener(K, dist, (w, h))
    raw_mask = line_mask(img, color, thr=thr)
    mask = (st.straighten(raw_mask) > 60).astype(np.uint8) * 255      # straightened, lines now straight
    mask[cv2.erode(st.valid, np.ones((7, 7), np.uint8)) == 0] = 0
    lines = find_lines(mask)
    result = {"mask": mask, "raw_mask": raw_mask, "n_lines": len(lines), "corners": None}
    if len(lines) < 2:
        return result
    near = cv2.distanceTransform(255 - mask, cv2.DIST_L2, 3)   # distance to nearest tape pixel
    L, W = size_m
    want = max(L, W) / min(L, W)
    diag = np.hypot(st.cw, st.ch)

    def corners_ok(q):
        if not convex(q):
            return False
        raw = st.to_raw(q)
        if not np.all((raw[:, 0] >= -3) & (raw[:, 0] <= w + 2) & (raw[:, 1] >= -3) & (raw[:, 1] <= h + 2)):
            return False                                    # every corner must be in the picture
        return cv2.contourArea(q.astype(np.float32)) >= 0.003 * st.cw * st.ch

    cands = []      # (score, quad, cover, missing side index or None)
    # (1) all 4 sides are tape lines
    for quad in itertools.combinations(range(len(lines)), 4):
        for a, b, c, d in ((0, 1, 2, 3), (0, 2, 1, 3), (0, 3, 1, 2)):
            la, lb, lc, ld = (lines[quad[i]] for i in (a, b, c, d))   # a||b opposite, c||d opposite
            pts = [intersect(la, lc), intersect(lc, lb), intersect(lb, ld), intersect(ld, la)]
            if any(p is None for p in pts):
                continue
            q = np.array(pts)
            if not corners_ok(q):
                continue
            cover, perim = side_cover(q, near, st)
            if cover.min() < 0.35:
                continue
            ratio, cos = rect_shape(st.to_normalized(q))
            err = abs(np.log(max(ratio, 1 / ratio) / want))
            geom = np.exp(-(err / 0.25) ** 2) * np.exp(-(cos / 0.15) ** 2)
            pen = (1 - overshoot(q, near, st)) ** 2
            cands.append((float(cover.mean() * cover.min() ** 0.5 * geom * pen * perim / diag), q, cover, None))
    # (2) only 3 sides visible: rebuild the 4th from the court's shape
    for trio in itertools.permutations(range(len(lines)), 3):
        ia, ic, ib = trio
        if ia > ib:
            continue                                       # (a, b) and (b, a) are the same case
        for q in complete_three(lines[ia], lines[ic], lines[ib], st, want):
            if not corners_ok(q):
                continue
            cover, perim = side_cover(q, near, st)          # side 0 = c, 1 = b, 2 = missing, 3 = a
            seen = cover[[0, 1, 3]]
            if seen.min() < 0.45:
                continue
            pen = (1 - overshoot(q, near, st)) ** 2
            cands.append((float(0.85 * seen.mean() * seen.min() ** 0.5 * pen * perim / diag), q, cover, 2))
    # (3) only 2 sides seen: use where their tape ends as two more corners
    for i1, i2 in itertools.combinations(range(len(lines)), 2):
        for q in complete_two(lines[i1], lines[i2], near, st, K, dist, size_m):
            if not corners_ok(q):
                continue
            cover, perim = side_cover(q, near, st)          # side 0 = O-E1, 3 = E2-O
            seen = cover[[0, 3]]
            if seen.min() < 0.6:
                continue
            ratio, cos = rect_shape(st.to_normalized(q))
            err = abs(np.log(max(ratio, 1 / ratio) / want))
            geom = np.exp(-(err / 0.25) ** 2) * np.exp(-(cos / 0.15) ** 2)
            pen = (1 - overshoot(q, near, st)) ** 2
            bonus = 0.5 + 0.5 * cover[[1, 2]].mean()          # far sides partly seen = better
            cands.append((float(0.7 * seen.mean() * seen.min() ** 0.5 * geom * pen * bonus * perim / diag),
                          q, cover, None))
    if not cands:
        return result
    score, q, cover, missing = max(cands, key=lambda c: c[0])
    ratio, cos = rect_shape(st.to_normalized(q))
    order = [0, 1, 2, 3] if ratio >= 1 else [1, 2, 3, 0]
    q, cover = q[order], cover[order]
    if missing is not None:
        missing = order.index(missing)
    sides = []
    for i in range(4):
        p0, p1 = q[i], q[(i + 1) % 4]
        sides.append(st.to_raw(p0 + np.linspace(0, 1, 40)[:, None] * (p1 - p0)).tolist())
    result.update(corners=st.to_raw(q).tolist(), score=score, side_cover=[float(x) for x in cover],
                  shape_ratio=float(max(ratio, 1 / ratio)), shape_cos=float(cos), sides=sides,
                  inferred_side=missing, lines=[l for l in lines])
    return result


def detect_court(img, K, dist, size_m, color="auto"):
    """Returns dict(corners=[4 raw px, side 0-1 = a LONG side], score, sides=[polylines],
    mask, n_lines, inferred_side); corners None if no court was found.
    Tries a few sensitivity levels (how much a stripe must stand out from the
    sand) and keeps the best-scoring court."""
    best = None
    for thr in (5.0, 6.5, 8.0):
        r = _detect(img, K, dist, size_m, color, thr)
        r["threshold"] = thr
        if best is None or (r["corners"] is not None and
                            (best["corners"] is None or r["score"] > best["score"])):
            best = r
    return best


def long_side_first(corners, K, dist):
    """Reorder 4 corners (in order around) so side 0-1 is a long side (uses K)."""
    n = cv2.undistortPoints(np.asarray(corners, float).reshape(-1, 1, 2), K, dist).reshape(-1, 2)
    ratio, _ = rect_shape(n)
    c = list(corners)
    return c if ratio >= 1 else c[1:] + c[:1]


def solve_pose(corners_world_order, size_m, K, dist):
    """solvePnP with the 4 corners in world order (origin, +x, diagonal, +y)."""
    L, W = size_m
    world = np.array([[0, 0, 0], [L, 0, 0], [L, W, 0], [0, W, 0]], float)
    pix = np.asarray(corners_world_order, float).reshape(-1, 1, 2)
    ok, rvec, tvec = cv2.solvePnP(world, pix, K, dist, flags=cv2.SOLVEPNP_IPPE)
    if not ok:
        return None
    rvec, tvec = cv2.solvePnPRefineLM(world, pix, K, dist, rvec, tvec)
    R, _ = cv2.Rodrigues(rvec)
    C = (-R.T @ tvec).ravel()
    proj, _ = cv2.projectPoints(world, rvec, tvec, K, dist)
    err = np.linalg.norm(proj.reshape(-1, 2) - pix.reshape(-1, 2), axis=1)
    return dict(rvec=rvec.ravel(), tvec=tvec.ravel(), R=R, C=C, err=err)


def orient_and_solve(corners, marked, size_m, K, dist):
    """corners: 4 raw px in order around, side 0-1 long. marked: index of the
    corner with the marker (cone). World rule: origin at the marked corner, x
    along its LONG side, y along its SHORT side, z UP. Standing at the origin
    looking down the long side, the court must be on your LEFT for that to be
    possible (z = x cross y). If it is on the right, the corner across the
    short (end) line is used instead; both cameras apply the same rule, so
    they always agree on the origin."""
    c = [np.asarray(p, float) for p in corners]
    k = marked
    long_nb = k ^ 1                    # 0<->1 and 2<->3 are the long sides
    short_nb = 3 - k                   # 0<->3 and 1<->2 are the short sides
    diag = 3 - long_nb
    tries = [("marked corner", [k, long_nb, diag, short_nb]),
             ("corner across the end line from the marked one", [short_nb, diag, long_nb, k])]
    for label, order in tries:
        sol = solve_pose([c[i] for i in order], size_m, K, dist)
        if sol is not None and sol["C"][2] > 0:
            sol.update(origin_rule=label, order=order)
            return sol
    return None


def polylines_3d(segments, rvec, tvec, K, dist, size, samples=60):
    """Project 3D line segments into the raw picture as polylines; parts behind
    the camera or far outside the picture are cut off."""
    R, _ = cv2.Rodrigues(np.asarray(rvec, float))
    t = np.asarray(tvec, float).ravel()
    w, h = size
    out = []
    for p0, p1 in segments:
        p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
        P = p0 + np.linspace(0, 1, samples)[:, None] * (p1 - p0)
        z = (P @ R.T + t)[:, 2]
        uv, _ = cv2.projectPoints(P, np.asarray(rvec, float), t, K, dist)
        uv = uv.reshape(-1, 2)
        ok = (z > 0.2) & (uv[:, 0] > -w) & (uv[:, 0] < 2 * w) & (uv[:, 1] > -h) & (uv[:, 1] < 2 * h)
        run = []
        for good, p in zip(ok, uv):
            if good:
                run.append([float(p[0]), float(p[1])])
            elif len(run) > 1:
                out.append(run)
                run = []
            else:
                run = []
        if len(run) > 1:
            out.append(run)
    return out

