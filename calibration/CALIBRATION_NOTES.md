# Camera calibration notes (intrinsics)

Date: 2026-12-06. Phase 1 home prototype. The real values live in
`cam_A.json` and `cam_B.json`; this file explains them and how they were made.

## Final results

Image size for both: **1152 x 648** (Picamera2 main stream, ISP-scaled from
the 2304x1296 full-field-of-view sensor mode). Distortion model: **rational**
(8 coefficients, OpenCV order k1, k2, p1, p2, k3, k4, k5, k6).

| | Pod A (`ryanbjork02`, 192.168.1.214) | Pod B (`ryanbjork01`, 192.168.1.180) |
|---|---|---|
| RMS reprojection error | **0.090 px** | **0.136 px** |
| shots used | 25 of 25 | 21 of 25 (005 not found; 013, 022, 024 dropped) |
| fx / fy (px) | 492.30 / 492.06 | 491.46 / 491.52 |
| cx / cy (px) | 572.05 / 328.28 | 573.54 / 329.82 |
| k1, k2, p1, p2, k3 | -1.4076, 1.0380, -0.0002, 0.0001, -0.1148 | -0.8240, 0.2522, 0.0008, 0.0005, 0.1886 |
| k4, k5, k6 | -1.3667, 0.9427, -0.0539 | -0.7680, 0.1328, 0.2627 |
| horizontal field of view | 102.8 deg | 103.3 deg (spec: 102 deg) |
| stability (leave one shot out) | fx within 1 px, cx/cy within 0.2 px | fx, cx, cy within ~1 px |

Commands that produced them:

```
python3 calibration/calibrate.py A --square 0.0236
python3 calibration/calibrate.py B --square 0.0236 --drop 13 22 24
```

`--square 0.0236` (23.6 mm) is an estimate of the on-screen square. It does
NOT affect K or dist (only the board-to-camera distances), so both
calibrations are final. Measure it before using the screen board for anything
that needs real-world scale.

## What the numbers mean

- **fx, fy**: focal length in pixels. A point 1 m away and 1 m to the side of
  the camera's axis lands ~492 px from the center. fx = fy means square pixels.
- **cx, cy**: where the lens's center line hits the image. The image center is
  (576, 324); both lenses sit a few px off, which is normal.
- **Projection**: u = fx * x/z + cx, v = fy * y/z + cy (after distortion).
- **dist**: how the wide lens bends straight lines. Rational radial model:
  factor = (1 + k1 r^2 + k2 r^4 + k3 r^6) / (1 + k4 r^2 + k5 r^4 + k6 r^6).
  p1, p2 (lens tilted vs sensor) are ~0 on both: well-aligned lenses.
- Do not compare the k's one by one between cameras: different combinations can
  describe almost the same curve (A's k1 = -1.41 vs B's -0.82 looks huge, but the
  lenses behave nearly the same). Compare what they do to pixels instead.

How strong the distortion is (Pod B): a pixel near the center moves ~3 px when
undistorted, one at the right edge ~45 px, the bottom-right corner ~95 px.
That is why every pixel must be undistorted (`cv2.undistortPoints` with this K
and dist) before triangulating.

## Pod A vs Pod B: same pixel -> ray direction

| Pixel | Angle off axis, A | B | A vs B difference |
|---|---|---|---|
| (860, 324) middle-right | 30.5 deg | 30.5 deg | 0.18 deg |
| (1151, 324) right edge | 51.6 deg | 51.7 deg | 0.19 deg |
| (576, 0) top edge | 33.9 deg | 34.2 deg | 0.32 deg |
| (0, 0) top-left corner | 59.0 deg | 57.4 deg | 1.63 deg |
| (1151, 647) bottom-right corner | 59.1 deg | 56.9 deg | 2.23 deg |

So similar, yet not the same: 0.2 deg is ~1 cm at 3 m and ~3.5 cm at 10 m;
2 deg is ~10 cm at 3 m and ~35 cm at 10 m. Each camera needs its own
calibration. Part of the corner difference is real (manufacturing), part is
Pod B's uncertainty there (its extreme-corner shots were dropped). Keep the
play area out of the extreme corners of Pod B's image if possible.

## Rules (or the calibration is no longer valid)

- Same resolution and sensor mode: 1152x648 from the 2304x1296 mode.
- Never turn a camera in its case (both are UPRIGHT/landscape now).
- Fixed focus: do not touch the lens.
- Moving a camera on its tripod/shelf is fine for intrinsics; only extrinsics
  (R, t, step 4) must be redone after a move.

## How it was done (method that worked)

1. `pi/capture_calib.py <cam>` on the Pi: live view in a browser
   (http://<pi-ip>:8000) with corners drawn, a 3x3 zone grid and AUTO-CAPTURE
   (saves when the board is held still, in a zone that still needs shots, in a
   new pose). 25 shots per camera.
2. Board: `calibration/checkerboard_screen.html` full screen on the MacBook's
   built-in display (10x7 squares = 9x6 inner corners). A screen is perfectly
   flat and sharp.
3. Copy shots to `calibration/images_<cam>/`, run `calibration/calibrate.py`.
4. Check: RMS < 0.5 px, fx ~ fy, cx/cy near the image center, per-image errors,
   coverage of all image regions, and the before/after picture
   (`undistort_<cam>.jpg`: curved lines must become straight).

## What did NOT work (and why), Pod B attempts

| Try | Board | Result | Problem |
|---|---|---|---|
| 1 | wooden chessboard, 2 shots | RMS 0.32 but wild distortion | too few shots, all central: overfitting (low error, wrong model) |
| 2 | wooden chessboard, 14 shots | RMS 1.42 | the light wooden frame looks like more squares: grid detected shifted by one row in 6 shots; glare and low contrast |
| 3 | hand-colored graph paper, 16 shots | RMS 1.64 | all shots in a center strip; loose paper bends |
| 4 | same paper, 25 auto-captured shots | RMS 1.42, fx 492 vs fy 519 | coverage fixed, but the paper is not a flat, exact grid (bends, hand-drawn corners) |
| 5 | laptop screen, 5-coefficient model | RMS 0.61, cx 90 px off | 5 coefficients can't follow this wide lens; tangential terms got bent to fake it |
| 6 | laptop screen, rational model | **RMS 0.14** | final |

Lessons: a low error from a few central shots means nothing; the board must
be flat and precise; shots must cover the whole image; a ~100 deg lens needs
the rational model. Old attempts are kept in `calibration/old_wooden/` and
`calibration/old_paper/`.
