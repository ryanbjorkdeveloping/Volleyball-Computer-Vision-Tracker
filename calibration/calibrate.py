#!/usr/bin/env python3
"""Intrinsic calibration of one camera from checkerboard photos (runs on the Mac).

Usage:
    python3 calibration/calibrate.py A                    # images in calibration/images_A/
    python3 calibration/calibrate.py A --images some/dir  # or anywhere else
    python3 calibration/calibrate.py A --drop 3 17        # leave out bad shots by number
    python3 calibration/calibrate.py A --simple           # 5-coefficient model (default: 8, rational)
    python3 calibration/calibrate.py A --pattern 9x6 --square 0.0198   # board settings

Outputs:
    calibration/cam_A.json          K, dist, image size (+ RMS, info)
    calibration/undistort_A.jpg     before | after, side by side

THE IDEA IN ONE PARAGRAPH
We know the board's real geometry exactly: corner (i, j) sits at
(i*square, j*square, 0) meters in the board's own frame (z = 0: the board is flat).
In each photo we measure where those corners land in pixels. calibrateCamera
then searches for the K (fx, fy, cx, cy), the distortion coefficients, and one
pose (R, t) per photo that make the predicted pixels  u = K * distort([R|t] X)
match the measured ones as closely as possible (least squares).
The leftover mismatch is the "reprojection error". Under ~0.5 px = good.
"""
import argparse
import datetime
import glob
import json
import os
import re

# Turn off OpenCV's GPU (OpenCL) path: not needed here, and on the Mac it
# prints noisy cache warnings. Must be set BEFORE importing cv2.
os.environ.setdefault("OPENCV_OPENCL_RUNTIME", "disabled")

import cv2
import numpy as np

PATTERN = (9, 6)   # inner corners (columns, rows); change with --pattern
SQUARE = 0.020     # square size in meters; change with --square (MEASURE it)

HERE = os.path.dirname(os.path.abspath(__file__))


def board_points():
    """The 49 corners in board coordinates (meters). z = 0 because it's flat."""
    cols, rows = PATTERN
    pts = np.zeros((cols * rows, 3), np.float32)
    # mgrid makes every (i, j) pair; times square size turns indices into meters.
    pts[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * SQUARE
    return pts


def detect(gray):
    """Try several detectors, best first. Return raw corners or None.
    A real wooden chessboard has low, uneven contrast (wood grain, glare),
    so one method can fail where another works."""
    sb = getattr(cv2, "findChessboardCornersSB", None)
    base = cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_EXHAUSTIVE
    # CLAHE = local contrast boost: stretches light/dark within small tiles,
    # so washed-out (glare) or dim parts of the board become clearly two-toned.
    boosted = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(gray)
    for img in (gray, boosted):
        if sb is not None:
            for flags in (base | cv2.CALIB_CB_ACCURACY, base):
                found, corners = sb(img, PATTERN, flags=flags)
                if found:
                    return corners
        found, corners = cv2.findChessboardCorners(
            img, PATTERN,
            flags=cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE)
        if found:
            return corners
    return None


def find_corners(gray):
    """Find the inner corners, then refine them to sub-pixel accuracy."""
    corners = detect(gray)
    found = corners is not None
    if not found:
        return None
    # cornerSubPix: inside a small window around each corner, the image
    # gradient is perpendicular to the line from the true corner to that pixel.
    # Solving that gives the corner to ~0.1 px instead of whole pixels.
    # Window = (2*3+1) = 7 px wide; must stay smaller than one square in the image.
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    corners = cv2.cornerSubPix(gray, corners.astype(np.float32), (3, 3), (-1, -1), criteria)
    return corners


def shot_number(path):
    m = re.search(r"_(\d+)\.\w+$", path)
    return int(m.group(1)) if m else -1


def coverage_report(all_corners, size):
    """Distortion is strongest at the edges, so corners must reach the edges too.
    Split the image into a 4x3 grid and list cells with no corners at all."""
    w, h = size
    hit = np.zeros((3, 4), bool)
    for c in all_corners:
        for u, v in c.reshape(-1, 2):
            hit[min(int(v / h * 3), 2), min(int(u / w * 4), 3)] = True
    names = [["top-left", "top-mid-L", "top-mid-R", "top-right"],
             ["mid-left", "center-L", "center-R", "mid-right"],
             ["bottom-left", "bot-mid-L", "bot-mid-R", "bottom-right"]]
    empty = [names[r][c] for r in range(3) for c in range(4) if not hit[r, c]]
    if empty:
        print("  WARNING: no corners in these image regions:", ", ".join(empty))
        print("  -> take more shots with the board in those regions.")
    else:
        print("  every region of the image has corners: good.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cam", help="camera name, e.g. A or B")
    ap.add_argument("--pattern", default="9x6",
                    help="inner corners, columns x rows (default 9x6)")
    ap.add_argument("--square", type=float, default=0.020,
                    help="measured square size in meters (default 0.020)")
    ap.add_argument("--images", help="folder with calib_<cam>_*.jpg "
                    "(default: calibration/images_<cam>/)")
    ap.add_argument("--drop", type=int, nargs="*", default=[],
                    help="shot numbers to leave out")
    ap.add_argument("--simple", action="store_true",
                    help="5-coefficient distortion model instead of the default 8")
    ap.add_argument("--rational", action="store_true",
                    help="(default now; kept so old commands still work)")
    args = ap.parse_args()
    global PATTERN, SQUARE
    PATTERN = tuple(int(x) for x in args.pattern.lower().split("x"))
    SQUARE = args.square
    print(f"board: {PATTERN} inner corners, {SQUARE * 1000:.1f} mm squares")

    folder = args.images or os.path.join(HERE, f"images_{args.cam}")
    paths = sorted(glob.glob(os.path.join(folder, f"calib_{args.cam}_*.jpg")))
    paths = [p for p in paths if shot_number(p) not in args.drop]
    if not paths:
        raise SystemExit(f"no calib_{args.cam}_*.jpg images in {folder}")

    # ---- 1. find corners in every image -----------------------------------
    obj = board_points()
    obj_list, img_list, used, size = [], [], [], None
    for p in paths:
        gray = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        s = gray.shape[::-1]  # (width, height)
        if size is None:
            size = s
        elif s != size:
            print(f"  skip {os.path.basename(p)}: size {s} != {size}")
            continue
        corners = find_corners(gray)
        if corners is None:
            print(f"  skip {os.path.basename(p)}: board not found")
            continue
        obj_list.append(obj)
        img_list.append(corners)
        used.append(p)
    print(f"\nboard found in {len(used)} / {len(paths)} images, size {size[0]}x{size[1]}")
    if len(used) < 10:
        print("  (fewer than 10 good images: results will be shaky, aim for 20-30)")
    coverage_report(img_list, size)

    # ---- 2. calibrate -------------------------------------------------------
    # Unknowns: K (fx, fy, cx, cy), distortion, and a pose (rvec, tvec) per image.
    # Distortion numbers:
    #   k1, k2, k3 = radial  (straight lines bow, stronger toward the edges)
    #   p1, p2     = tangential (lens not perfectly parallel to the sensor)
    # RATIONAL model (default) adds k4, k5, k6: radial distortion becomes a
    # fraction (1 + k1 r^2 + k2 r^4 + k3 r^6) / (1 + k4 r^2 + k5 r^4 + k6 r^6),
    # which can follow a strong wide-angle lens all the way to the corners.
    # Measured on Pod B (2026-12-06): 5 numbers -> 0.61 px and a center ~90 px
    # off; rational -> 0.14 px with fx = fy and the center where it belongs.
    flags = 0 if args.simple else cv2.CALIB_RATIONAL_MODEL
    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(
        obj_list, img_list, size, None, None, flags=flags)

    # ---- 3. error per image -------------------------------------------------
    # Re-project the known 3D corners with the solved K, dist, and that image's
    # pose, and compare to the measured corners. RMS = sqrt(mean(dist^2)).
    errs = []
    for o, c, r, t in zip(obj_list, img_list, rvecs, tvecs):
        proj, _ = cv2.projectPoints(o, r, t, K, dist)
        d = np.linalg.norm(proj.reshape(-1, 2) - c.reshape(-1, 2), axis=1)
        errs.append(float(np.sqrt(np.mean(d ** 2))))
    errs = np.array(errs)
    bad_cut = max(2 * np.median(errs), 0.5)

    np.set_printoptions(precision=4, suppress=True)
    print("\nper-image reprojection error (px):")
    for p, e in sorted(zip(used, errs), key=lambda x: -x[1]):
        flag = "   <- consider --drop %d" % shot_number(p) if e > bad_cut else ""
        print(f"  {os.path.basename(p):22s} {e:.3f}{flag}")

    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    hfov = np.degrees(2 * np.arctan(size[0] / (2 * fx)))
    print("\nK =\n", K)
    print(f"  fx={fx:.1f} fy={fy:.1f} (should be nearly equal: square pixels)")
    print(f"  cx={cx:.1f} cy={cy:.1f} (image center is {size[0]/2:.0f}, {size[1]/2:.0f})")
    print(f"  horizontal FOV of the matching pinhole: ~{hfov:.0f} deg "
          "(from fx alone; the real lens sees a bit more, distortion squeezes the edges)")
    print("dist =", dist.ravel())
    print(f"\nRMS reprojection error: {rms:.3f} px  "
          f"({'GOOD' if rms < 0.5 else 'try dropping bad shots / more shots'}, target < 0.5)")

    # ---- 4. save ------------------------------------------------------------
    out = {
        "camera": args.cam,
        "image_size": [int(size[0]), int(size[1])],  # [width, height]
        "K": K.tolist(),
        "dist": dist.ravel().tolist(),
        "rms_px": float(rms),
        "n_images": len(used),
        "pattern_inner_corners": list(PATTERN),
        "square_m": SQUARE,
        "date": datetime.date.today().isoformat(),
    }
    json_path = os.path.join(HERE, f"cam_{args.cam}.json")
    with open(json_path, "w") as f:
        json.dump(out, f, indent=2)
    print("saved", json_path)

    # ---- 5. before / after picture -----------------------------------------
    # undistort() moves every pixel to where a perfect pinhole camera with the
    # same K would have put it: curved board edges should become straight.
    img = cv2.imread(used[int(np.argmax([np.ptp(c[:, 0, 0]) for c in img_list]))])
    und = cv2.undistort(img, K, dist)
    for im, label in ((img, "original"), (und, "undistorted")):
        cv2.putText(im, label, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
    side = np.hstack([img, und])
    side_path = os.path.join(HERE, f"undistort_{args.cam}.jpg")
    cv2.imwrite(side_path, side)
    print("saved", side_path)


if __name__ == "__main__":
    main()
