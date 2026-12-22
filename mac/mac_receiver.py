"""Runs on the Mac.
Receives detections from the Pi(s) and prints, once per second:
messages received, frame rate, and network delay.

Usage:  python3 mac_receiver.py
"""
import json
import socket
import time
from collections import defaultdict

PORT = 5005
sock = socket.socket(socket.AF_INET6, socket.SOCK_DGRAM)
sock.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)   # IPv4 AND IPv6
sock.bind(("::", PORT))
sock.settimeout(1.0)
print(f"Listening on port {PORT}. Ctrl+C to stop.")

counts = defaultdict(int)
delays = defaultdict(list)
last_frame = {}
dropped = defaultdict(int)
window_start = time.time()

while True:
    try:
        data, addr = sock.recvfrom(1024)
        now = time.time()
        msg = json.loads(data)
        cam = msg["cam"]
        counts[cam] += 1
        delays[cam].append((now - msg["t"]) * 1000)  # ms
        if cam in last_frame and msg["frame_id"] > last_frame[cam] + 1:
            dropped[cam] += msg["frame_id"] - last_frame[cam] - 1
        last_frame[cam] = msg["frame_id"]
        latest = msg
    except socket.timeout:
        pass

    if time.time() - window_start >= 1.0:
        if not counts:
            print("No data yet. Is the Pi sender running with the right Mac IP?")
        for cam in sorted(counts):
            d = sorted(delays[cam])
            median = d[len(d) // 2]
            print(f"cam {cam}: {counts[cam]} msgs/s | delay median {median:.1f} ms, "
                  f"max {d[-1]:.1f} ms | dropped {dropped[cam]} | last ball (u,v)=({latest['u']}, {latest['v']})")
        counts.clear(); delays.clear(); dropped.clear()
        window_start = time.time()

