#!/usr/bin/env python3
"""Grab ONE photo for extrinsic calibration (runs on each Pi).

Usage (on the Pi, from a terminal):
    python3 capture_one.py A                 # saves extrinsic_A.jpg
    python3 capture_one.py B --pattern 7x7   # board to look for (default 7x7)

Camera settings are EXACTLY those of capture_calib.py (sensor mode 2304x1296 =
full field of view, ISP-scaled to 1152x648, auto exposure given 2 s to
settle). They must match: K and dist from the intrinsic calibration are only
valid for this resolution + crop.

It prints whether the chessboard is found, as a quick check. If you use the
table's corner dots instead of a chessboard, "not found" is fine: the dots are
clicked on the Mac.

Then copy the photo to the Mac (from a Mac terminal):
    scp ryanbjork02@192.168.1.214:extrinsic_A.jpg calibration/    # Pod A
    scp ryanbjork01@192.168.1.180:extrinsic_B.jpg calibration/    # Pod B
"""
import argparse
import time

import cv2
from picamera2 import Picamera2

SENSOR_SIZE = (2304, 1296)  # full-FOV sensor mode (same as capture_calib.py)
MAIN_SIZE = (1152, 648)     # what we get after the ISP scales it down


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cam", choices=["A", "B"], help="camera name")
    ap.add_argument("--pattern", default="7x7",
                    help="inner corners, columns x rows (default 7x7)")
    args = ap.parse_args()
    pattern = tuple(int(x) for x in args.pattern.lower().split("x"))

    picam2 = Picamera2()
    config = picam2.create_video_configuration(
        # "RGB888" is stored as B,G,R bytes = OpenCV's order: no conversion needed.
        main={"size": MAIN_SIZE, "format": "RGB888"},
        sensor={"output_size": SENSOR_SIZE, "bit_depth": 10},
    )
    picam2.configure(config)
    picam2.start()
    time.sleep(2)  # let auto exposure / white balance settle
    frame = picam2.capture_array("main")
    picam2.stop()
    print("sensor mode:", picam2.camera_configuration()["sensor"])
    print("main stream:", picam2.camera_configuration()["main"]["size"])

    name = f"extrinsic_{args.cam}.jpg"
    cv2.imwrite(name, frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
    print("saved", name)

    # Quick check only; the Mac does the careful detection.
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    found, _ = cv2.findChessboardCornersSB(
        gray, pattern, flags=cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_EXHAUSTIVE)
    print(f"chessboard {pattern[0]}x{pattern[1]}:", "FOUND" if found else "not found")


if __name__ == "__main__":
    main()
