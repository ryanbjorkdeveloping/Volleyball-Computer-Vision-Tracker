"""Runs on the Raspberry Pi.
Sends fake ball detections to the Mac at 60 fps, in the same format
the real system will use: {cam, frame_id, t, u, v}.

Usage:  python3 pi_sender.py <MAC_IP> [cam_name]
"""
import json
import math
import socket
import sys
import time

MAC_IP = sys.argv[1]
CAM = sys.argv[2] if len(sys.argv) > 2 else "B"
PORT = 5005
FPS = 60

sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
frame_id = 0
start = time.time()
print(f"Sending fake detections from camera {CAM} to {MAC_IP}:{PORT} at {FPS} fps. Ctrl+C to stop.")

while True:
    t = time.time()
    # Fake ball: moves across the 1456 x 1088 image along a parabola every 2 seconds.
    phase = ((t - start) % 2.0) / 2.0
    u = 100 + phase * 1256
    v = 900 - 1600 * phase * (1 - phase) * 1.2
    msg = {"cam": CAM, "frame_id": frame_id, "t": t, "u": round(u, 1), "v": round(v, 1)}
    sock.sendto(json.dumps(msg).encode(), (MAC_IP, PORT))
    frame_id += 1
    # Wait until the next frame time.
    next_t = start + frame_id / FPS
    time.sleep(max(0.0, next_t - time.time()))
