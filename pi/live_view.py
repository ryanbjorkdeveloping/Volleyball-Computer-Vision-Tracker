#!/usr/bin/env python3
"""Plain live view of this Pi's camera in the Mac's browser (runs on each Pi).

Usage (on the Pi, from a terminal):
    python3 live_view.py A        # on ryanbjork02
    python3 live_view.py B        # on ryanbjork01
Then on the Mac open  http://<pi-ip>:8000   (or mac/both_views.html for both).
Ctrl+C quits.

Same camera settings as capture_calib.py / capture_one.py (sensor 2304x1296 =
full field of view, scaled to 1152x648), so what you see is exactly what the
calibration and the tracker see. Nothing is saved.
"""
import argparse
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

import cv2
from picamera2 import Picamera2

SENSOR_SIZE = (2304, 1296)
MAIN_SIZE = (1152, 648)
PORT = 8000

latest = {"jpg": None}
lock = threading.Lock()


def camera_loop(picam2, cam):
    while True:
        frame = picam2.capture_array("main")   # BGR ("RGB888" in Picamera2 = B,G,R bytes)
        cv2.putText(frame, f"camera {cam}  {time.strftime('%H:%M:%S')}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4)
        cv2.putText(frame, f"camera {cam}  {time.strftime('%H:%M:%S')}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        with lock:
            latest["jpg"] = jpg.tobytes()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        if self.path == "/frame.jpg":           # single still (for saving from the browser)
            with lock:
                jpg = latest["jpg"]
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.end_headers()
            self.wfile.write(jpg or b"")
            return
        if self.path != "/stream.mjpg":
            body = b'<html><body style="margin:0;background:#222">' \
                   b'<img src="/stream.mjpg" style="width:100%"></body></html>'
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.end_headers()
            self.wfile.write(body)
            return
        # MJPEG: one HTTP response that keeps sending JPEGs, the browser
        # replaces the picture each time = video.
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.end_headers()
        try:
            while True:
                with lock:
                    jpg = latest["jpg"]
                if jpg:
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n")
                time.sleep(0.1)                  # ~10 fps is plenty for looking
        except (BrokenPipeError, ConnectionResetError):
            pass


def my_ip():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 80))
        return s.getsockname()[0]
    except OSError:
        return "<pi-ip>"
    finally:
        s.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cam", choices=["A", "B"])
    cam = ap.parse_args().cam
    picam2 = Picamera2()
    picam2.configure(picam2.create_video_configuration(
        main={"size": MAIN_SIZE, "format": "RGB888"},
        sensor={"output_size": SENSOR_SIZE, "bit_depth": 10}))
    picam2.start()
    threading.Thread(target=camera_loop, args=(picam2, cam), daemon=True).start()
    server = DualStackServer(("::", PORT), Handler)
    server.daemon_threads = True
    print(f"camera {cam} LIVE VIEW: http://{my_ip()}:{PORT}   (Ctrl+C to quit)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        picam2.stop()


if __name__ == "__main__":
    main()
