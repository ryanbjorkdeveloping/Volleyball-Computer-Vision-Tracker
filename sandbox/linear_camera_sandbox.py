"""SANDBOX, not official code. Fake cameras for testing the linear camera model.

Two made-up cameras with guessed intrinsics and placements (no real calibration,
no lens distortion). Used to practice and test world -> pixel projection:
    P = K [R | t],   u = fx*xc/zc + ox,   v = fy*yc/zc + oy

Conventions (same as CLAUDE.md):
  World:  meters, origin at a court corner, x along length (16 m),
          y along width (8 m), z up (sand = 0).
  Camera: x = right, y = down, z = forward (depth). Pixel origin top-left.

Run it:  python3 sandbox/linear_camera_sandbox.py
"""
import numpy as np

IMAGE_W, IMAGE_H = 1456, 1088


def make_K(fx=930.0, fy=930.0, ox=728.0, oy=544.0):
    """Intrinsics: turns camera coordinates (meters) into pixels."""
    return np.array([[fx, 0, ox],
                     [0, fy, oy],
                     [0,  0,  1]], dtype=float)


def make_R_t(cam_pos, pan_deg, tilt_deg):
    """Extrinsics: where the camera is and where it points.

    cam_pos:  camera center C in world coords, e.g. (0, 0, 2).
    pan_deg:  direction it faces, measured from world +x toward +y.
    tilt_deg: how far it points down below horizontal.

    Returns R (3x3) and t (3,) so that  X_cam = R @ X_world + t.
    """
    pan, tilt = np.radians(pan_deg), np.radians(tilt_deg)
    up = np.array([0.0, 0.0, 1.0])

    # The camera's three axes, written in world coordinates:
    forward = np.array([np.cos(tilt) * np.cos(pan),   # camera z
                        np.cos(tilt) * np.sin(pan),
                        -np.sin(tilt)])
    right = np.cross(forward, up)                      # camera x
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)                    # camera y

    # Each ROW of R is one camera axis. R @ X does three dot products:
    # "how far along right / down / forward is this point?"
    R = np.vstack([right, down, forward])
    C = np.asarray(cam_pos, dtype=float)
    t = -R @ C          # shifts so the camera center lands at (0, 0, 0)
    return R, t


def make_P(K, R, t):
    """Full 3x4 projection matrix P = K [R | t]."""
    return K @ np.hstack([R, t.reshape(3, 1)])


def project(P, X_world):
    """World point(s) (N x 3) -> pixels (N x 2), plus depth zc for each point.

    Homogeneous coordinates: append 1, multiply by P, divide by the 3rd value.
    """
    X = np.atleast_2d(np.asarray(X_world, dtype=float))
    X_h = np.hstack([X, np.ones((len(X), 1))])     # (x, y, z, 1)
    x = (P @ X_h.T).T                              # (fx*xc + ox*zc, fy*yc + oy*zc, zc)
    depth = x[:, 2]
    uv = x[:, :2] / depth[:, None]                 # divide by zc
    return uv, depth


def in_image(uv, depth):
    """True where the point is in front of the camera and inside the frame."""
    return (depth > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < IMAGE_W) & \
           (uv[:, 1] >= 0) & (uv[:, 1] < IMAGE_H)


# Two FAKE pods: both on the y = 0 sideline, 2 m high, aimed diagonally across, tilted down.
FAKE_CAMERAS = {
    "A": dict(cam_pos=(0.0, 0.0, 2.0), pan_deg=45.0, tilt_deg=12.0),
    "B": dict(cam_pos=(16.0, 0.0, 2.0), pan_deg=135.0, tilt_deg=12.0),
}


if __name__ == "__main__":
    K = make_K()
    points = {
        "court center, 1 m up": (8, 4, 1),
        "net top center":       (8, 4, 2.43),
        "far corner (0, 8)":    (0, 8, 0),
        "far corner (16, 8)":   (16, 8, 0),
        "high ball (12, 6, 5)": (12, 6, 5),
    }
    for name, cfg in FAKE_CAMERAS.items():
        R, t = make_R_t(**cfg)
        P = make_P(K, R, t)
        print(f"\nFake camera {name} at {cfg['cam_pos']}, pan {cfg['pan_deg']} deg, tilt {cfg['tilt_deg']} deg")
        uv, depth = project(P, list(points.values()))
        ok = in_image(uv, depth)
        for (label, _), (u, v), d, vis in zip(points.items(), uv, depth, ok):
            print(f"  {label:22s} -> u={u:7.1f}  v={v:7.1f}  depth={d:5.2f} m  {'in frame' if vis else 'OUT of frame'}")

        # Sanity check against OpenCV's own projection (should match to ~0.001 px).
        try:
            import cv2
            rvec, _ = cv2.Rodrigues(R)
            uv_cv, _ = cv2.projectPoints(np.array(list(points.values()), dtype=float), rvec, t, K, None)
            print(f"  max difference vs cv2.projectPoints: {np.abs(uv_cv.reshape(-1, 2) - uv).max():.2e} px")
        except ImportError:
            print("  (OpenCV not installed on this Mac; skipped cv2 check)")
