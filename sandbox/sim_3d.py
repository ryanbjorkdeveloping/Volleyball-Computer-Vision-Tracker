"""SANDBOX, not official code. 3D visual of two-camera triangulation.

Shows, frame by frame, a fake serve and:
  - LEFT (3D, drag with the mouse to rotate): the court, the net, both cameras
    with their field of view, the true ball (black), one RAY from each camera
    through the pixel where that camera detected the ball, and the triangulated
    3D point (red). The trail shows the estimated path so far.
  - RIGHT: what each camera sees (its image), with the court lines projected in.
    Gray dot = true pixel, colored dot = noisy detection.

The steps for each frame (this is the real pipeline in miniature):
  1. true 3D ball  --P = K[R|t]-->  pixel in each camera       (projection)
  2. add pixel noise                                             (imperfect detector)
  3. pixel --K^-1, then R^T-->  a ray in the world               (back-projection)
  4. two rays --cv2.triangulatePoints-->  3D estimate             (triangulation)

Run it (from the sandbox folder):
  python sim_3d.py                  Mode B, cameras on the sideline, 1 px noise
  python sim_3d.py --noise 15       big noise, so you can SEE the rays miss
  python sim_3d.py --mode A --back  crop mode, cameras moved 2 m back
  python sim_3d.py --still 30       save frame 30 as a PNG instead of animating
Space bar = pause / play.
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation

import sim   # reuse the camera model, serve and triangulation from sim.py

CAM_COLORS = ("tab:blue", "tab:orange")
NET_HEIGHT = 2.43


# =============================================================================
# NEW MATH: going backwards, pixel -> ray
# =============================================================================
def pixel_to_ray(cam, uv):
    """Back-projection: which 3D ray does this pixel come from?

    Projection squashed depth away, so a pixel can't give a point, only a ray:
    "the ball is somewhere along this line".
      1. Undo K:  K^-1 @ (u, v, 1) = (xc/zc, yc/zc, 1), a direction in CAMERA coords.
      2. Undo R:  R is a rotation, so its inverse is just its transpose R^T.
                  R^T @ direction = the same direction in WORLD coords.
    The ray starts at the camera center C and goes along that direction.
    """
    d_cam = np.linalg.inv(cam["K"]) @ np.array([uv[0], uv[1], 1.0])
    d_world = cam["R"].T @ d_cam
    return np.array(cam["pos"], dtype=float), d_world / np.linalg.norm(d_world)


def closest_points(o1, d1, o2, d2):
    """Two rays in 3D almost never touch exactly (noise). Find the point on each
    ray that is closest to the other ray. The gap between them = how badly the
    rays "miss". (cv2.triangulatePoints solves a slightly different least-squares
    problem, but its answer lands very close to the middle of this gap.)

    Points on the rays: o1 + s*d1 and o2 + t*d2 (d1, d2 have length 1).
    Minimize the squared distance; setting both derivatives to 0 gives:
        s = (b*e - d) / (1 - b^2),   t = e + s*b
    with b = d1.d2, d = d1.(o1-o2), e = d2.(o1-o2).
    """
    w = o1 - o2
    b, d, e = d1 @ d2, d1 @ w, d2 @ w
    s = (b * e - d) / (1 - b * b)
    t = e + s * b
    return o1 + s * d1, o2 + t * d2


def project_lines(cam, X):
    """Project 3D polyline points into an image; NaN where behind the camera."""
    uv, _ = sim.project(cam, X)
    depth = (cam["R"] @ X.T).T[:, 2] + cam["t"][2]
    uv[depth <= 0.1] = np.nan
    return uv


def court_lines():
    """3D polylines for the court outline, the center (net) line and the net top."""
    n = 60
    def seg(a, b):
        return np.linspace(a, b, n)
    L, W = sim.COURT_L, sim.COURT_W
    outline = np.vstack([seg((0, 0, 0), (L, 0, 0)), seg((L, 0, 0), (L, W, 0)),
                         seg((L, W, 0), (0, W, 0)), seg((0, W, 0), (0, 0, 0))])
    net_x = sim.NET_X
    net = np.vstack([seg((net_x, 0, 0), (net_x, 0, NET_HEIGHT)),
                     seg((net_x, 0, NET_HEIGHT), (net_x, W, NET_HEIGHT)),
                     seg((net_x, W, NET_HEIGHT), (net_x, W, 0))])
    centre = seg((net_x, 0, 0), (net_x, W, 0))
    return [outline, net, centre]


# =============================================================================
# Precompute every frame (so the animation and stills always agree)
# =============================================================================
def compute_frames(cams, serve, noise_px, rng):
    cam1, cam2 = cams
    uv1, vis1 = sim.project(cam1, serve)
    uv2, vis2 = sim.project(cam2, serve)
    noisy1 = uv1 + rng.normal(0, noise_px, uv1.shape)
    noisy2 = uv2 + rng.normal(0, noise_px, uv2.shape)

    frames = []
    for i, X_true in enumerate(serve):
        f = dict(X_true=X_true, uv=(uv1[i], uv2[i]), noisy=(noisy1[i], noisy2[i]),
                 vis=(vis1[i], vis2[i]), est=None)
        if vis1[i] and vis2[i]:
            # The actual triangulation (same call the real Mac code will use)
            est = sim.triangulate(cam1, cam2, noisy1[i:i + 1], noisy2[i:i + 1])[0]
            o1, d1 = pixel_to_ray(cam1, noisy1[i])
            o2, d2 = pixel_to_ray(cam2, noisy2[i])
            p1, p2 = closest_points(o1, d1, o2, d2)
            f.update(est=est, rays=((o1, d1), (o2, d2)), closest=(p1, p2),
                     gap_mm=1000 * np.linalg.norm(p1 - p2),
                     err_cm=100 * np.linalg.norm(est - X_true),
                     angle=np.degrees(np.arccos(np.clip(d1 @ d2, -1, 1))))
        frames.append(f)
    return frames


# =============================================================================
# Drawing
# =============================================================================
def build_figure(cams, serve, frames, title):
    fig = plt.figure(figsize=(15, 8))
    gs = fig.add_gridspec(2, 3, width_ratios=(1.3, 1.3, 1))
    ax3d = fig.add_subplot(gs[:, :2], projection="3d")
    ax_img = [fig.add_subplot(gs[0, 2]), fig.add_subplot(gs[1, 2])]
    fig.suptitle(title)

    # ---- static 3D scene ----
    for line in court_lines():
        ax3d.plot(*line.T, color="k", lw=1)
    ax3d.plot(*serve.T, color="0.7", lw=1, ls=":", label="true path")
    for cam, c in zip(cams, CAM_COLORS):
        C = np.array(cam["pos"])
        ax3d.plot(*C, marker="s", color=c, markersize=8)
        ax3d.text(*(C + [0, 0, 0.3]), cam["name"], color=c)
        # Field of view: rays through the 4 image corners, 4 m long
        corners = [(0, 0), (cam["w"], 0), (cam["w"], cam["h"]), (0, cam["h"])]
        ends = [C + 4 * pixel_to_ray(cam, uv)[1] for uv in corners]
        for e in ends:
            ax3d.plot(*np.vstack([C, e]).T, color=c, lw=0.6, alpha=0.5)
        ax3d.plot(*np.vstack(ends + ends[:1]).T, color=c, lw=0.6, alpha=0.5)
    ax3d.set_xlim(-1, 17)
    ax3d.set_ylim(min(-1, cams[0]["pos"][1] - 1), 9)
    ax3d.set_zlim(0, 5)
    ax3d.set_box_aspect((18, ax3d.get_ylim()[1] - ax3d.get_ylim()[0], 5))
    ax3d.set_xlabel("x (m)")
    ax3d.set_ylabel("y (m)")
    ax3d.set_zlabel("z (m)")
    ax3d.view_init(elev=22, azim=-70)

    # ---- moving 3D things ----
    art = {}
    art["true"], = ax3d.plot([], [], [], "o", color="k", markersize=7, label="true ball")
    art["est"], = ax3d.plot([], [], [], "o", color="red", markersize=5, label="triangulated")
    art["trail"], = ax3d.plot([], [], [], "-", color="red", lw=1.5)
    art["shadow"], = ax3d.plot([], [], [], "o", color="0.5", markersize=4, alpha=0.6)
    art["rays"] = [ax3d.plot([], [], [], "-", color=c, lw=1.2)[0] for c in CAM_COLORS]
    art["gap"], = ax3d.plot([], [], [], "-", color="magenta", lw=3, label="gap between rays")
    ax3d.legend(loc="upper left", fontsize=8)
    art["info"] = fig.text(0.02, 0.02, "", family="monospace", fontsize=9, va="bottom")

    # ---- camera images ----
    art["img_true"], art["img_det"], art["img_trail"], art["img_msg"] = [], [], [], []
    for ax, cam, c in zip(ax_img, cams, CAM_COLORS):
        ax.set_xlim(0, cam["w"])
        ax.set_ylim(cam["h"], 0)                 # pixel origin top-left: v grows downward
        ax.set_aspect("equal")
        ax.set_facecolor("#f4ecd8")              # sand-ish
        ax.set_title(f"what {cam['name']} sees ({cam['w']}x{cam['h']})", fontsize=9, color=c)
        for line in court_lines():
            ax.plot(*project_lines(cam, line).T, color="k", lw=1)
        ax.plot(*project_lines(cam, serve).T, color="0.7", lw=1, ls=":")
        art["img_trail"].append(ax.plot([], [], "-", color=c, lw=1)[0])
        art["img_true"].append(ax.plot([], [], "o", color="0.5", markersize=6)[0])
        art["img_det"].append(ax.plot([], [], "o", color=c, markersize=5)[0])
        art["img_msg"].append(ax.text(0.5, 0.5, "", transform=ax.transAxes, ha="center",
                                      color="red", fontsize=12, weight="bold"))
        ax.tick_params(labelsize=7)
    fig.tight_layout(rect=(0, 0.06, 1, 0.96))
    return fig, art


def draw_frame(i, frames, art, dt):
    f = frames[i]
    X = f["X_true"]
    art["true"].set_data_3d([X[0]], [X[1]], [X[2]])
    art["shadow"].set_data_3d([X[0]], [X[1]], [0])      # ball's shadow on the sand

    ests = np.array([g["est"] for g in frames[:i + 1] if g["est"] is not None])
    if len(ests):
        art["trail"].set_data_3d(*ests.T)

    if f["est"] is not None:
        E = f["est"]
        art["est"].set_data_3d([E[0]], [E[1]], [E[2]])
        for line, (o, d) in zip(art["rays"], f["rays"]):
            end = o + d * (np.linalg.norm(X - o) + 1.5)   # draw ray 1.5 m past the ball
            line.set_data_3d(*np.vstack([o, end]).T)
        p1, p2 = f["closest"]
        art["gap"].set_data_3d(*np.vstack([p1, p2]).T)
        art["info"].set_text(
            f"t = {i * dt:4.2f} s   true ({X[0]:5.2f}, {X[1]:5.2f}, {X[2]:4.2f}) m   "
            f"estimate ({E[0]:5.2f}, {E[1]:5.2f}, {E[2]:4.2f}) m   error {f['err_cm']:5.1f} cm\n"
            f"rays miss each other by {f['gap_mm']:6.1f} mm   "
            f"angle between rays {f['angle']:5.1f} deg   (best near 90, worst near 0 or 180)")
    else:
        art["est"].set_data_3d([], [], [])
        art["gap"].set_data_3d([], [], [])
        for line in art["rays"]:
            line.set_data_3d([], [], [])
        art["info"].set_text(f"t = {i * dt:4.2f} s   true ({X[0]:5.2f}, {X[1]:5.2f}, {X[2]:4.2f}) m\n"
                             "a camera can't see the ball -> only one ray -> no 3D point")

    for k in range(2):
        u, v = f["uv"][k]
        art["img_true"][k].set_data([u], [v])
        if f["vis"][k]:
            nu, nv = f["noisy"][k]
            art["img_det"][k].set_data([nu], [nv])
            art["img_msg"][k].set_text("")
        else:
            art["img_det"][k].set_data([], [])
            art["img_msg"][k].set_text("ball out of frame")
        past = np.array([g["noisy"][k] for g in frames[:i + 1] if g["vis"][k]])
        if len(past):
            art["img_trail"][k].set_data(*past.T)


# =============================================================================
# MAIN
# =============================================================================
def main():
    parser = argparse.ArgumentParser(description="3D triangulation visual")
    parser.add_argument("--mode", choices=("A", "B"), default="B", help="camera mode (default B)")
    parser.add_argument("--back", action="store_true", help=f"cameras at y = {sim.SETBACK_Y:g} m")
    parser.add_argument("--noise", type=float, default=sim.PIXEL_NOISE, help="pixel noise sigma")
    parser.add_argument("--slow", type=float, default=4.0, help="slow-motion factor (default 4x)")
    parser.add_argument("--still", type=int, help="save this frame number as a PNG and exit")
    args = parser.parse_args()

    mode_label = next(k for k in sim.MODES if k.startswith(f"Mode {args.mode}"))
    cams = sim.make_cameras(sim.MODES[mode_label], sim.SETBACK_Y if args.back else 0.0)
    fps = 60
    t, serve = sim.make_serve(fps=fps)
    frames = compute_frames(cams, serve, args.noise, np.random.default_rng(sim.SEED))

    place = f"set back y={sim.SETBACK_Y:g}" if args.back else "sideline y=0"
    title = f"{mode_label}, {place}, {args.noise:g} px noise"
    fig, art = build_figure(cams, serve, frames, title)

    if args.still is not None:
        i = int(np.clip(args.still, 0, len(frames) - 1))
        draw_frame(i, frames, art, 1 / fps)
        out = Path(__file__).with_name(f"sim_3d_frame{i}.png")
        fig.savefig(out, dpi=110)
        print(f"Saved {out}")
        return

    anim = FuncAnimation(fig, draw_frame, frames=len(frames), fargs=(frames, art, 1 / fps),
                         interval=1000 / fps * args.slow, repeat=True, repeat_delay=1500)

    paused = [False]
    def on_key(event):
        if event.key == " ":
            (anim.resume if paused[0] else anim.pause)()
            paused[0] = not paused[0]
    fig.canvas.mpl_connect("key_press_event", on_key)
    plt.show()


if __name__ == "__main__":
    main()
