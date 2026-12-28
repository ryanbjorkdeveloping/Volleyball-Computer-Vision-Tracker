<p align="center">
  <img alt="Volleyball Computer Vision Tracker" src="https://shieldcn.dev/header/graph.svg?title=Volleyball+Computer+Vision+Tracker&amp;mode=dark" />
</p>

<p align="center">
  <a href="https://github.com/ryanbjorkdeveloping/mit-portfolio-links"><img alt="Ryan's MIT Portfolio" src="https://shieldcn.dev/badge/MIT%20Portfolio.svg?color=525252" /></a>
  <a href="LICENSE"><img alt="MIT License" src="https://shieldcn.dev/badge/MIT%20License.svg" /></a>
</p>

# Overview:
As a volleyball player obsessed with data, I wanted to find out my opponents' tendencies, hopefully make a more automated form of reffing, and help youth athletes with their own form and their own game by showing them where they hit.

### How it works:
Two Raspberry Pis, each with its own camera, find the ball in their pictures and send its position to a MacBook. The MacBook uses triangulation to combine the two views into a 3D position, then shows the ball on a 3D map of the court.

### Current status:
This is a working prototype. Camera calibration and ball detection run on the real cameras. Live 3D tracking has been tested with simulated cameras, and testing it on the real ones is next.

# Quick Start (no cameras needed):
You can try the 3D tracker on a Mac with simulated cameras.

```bash
git clone https://github.com/ryanbjorkdeveloping/Volleyball-Computer-Vision-Tracker.git
cd Volleyball-Computer-Vision-Tracker
pip3 install opencv-python numpy matplotlib
./go.sh demo easy
```

A 3D window opens with a simulated beach rally. **Gray dots** are the raw detections, including mistakes such as shadows and heads. The **green line** is the ball after the physics filter, which keeps only paths that move the way gravity says a ball should. Close the window to stop.

# Shortcut Commands:
`go.sh` runs many steps with one command. Run it from the project folder on the Mac. Most steps print `OK`, `NOTE`, or `PROBLEM`.

### Testing without the Pis

| Command | What it does |
| --- | --- |
| `./go.sh demo` | Starts two simulated beach cameras and opens the 3D tracker. This is the hard version, where the ball is often confused with other objects. |
| `./go.sh demo easy` | Same demo, but the ball is detected more reliably. |
| `./go.sh doctor` | Checks the Python packages, chrony, calibration files, SSH key, and network port, then runs a self-test of about 30 seconds. Run it before every session. |

### Running with the Pis

| Command | What it does |
| --- | --- |
| `./go.sh setup` | One time, with internet: creates an SSH key if needed, installs it on both Pis, installs chrony and OpenCV, turns on passwordless sudo, and copies the code. |
| `./go.sh home` | Full tabletop session: loads the home calibration, syncs the clocks, copies the code, starts both cameras, opens the camera views, and runs the 3D tracker. |
| `./go.sh beach` | Full beach session: the same steps, plus a question about the light and a court-calibration step. |
| `./go.sh court NAME` | The same full session at any place: `home`, `beach`, `indoor`, `tennis`, or your own. Add measurements to save them first, such as `./go.sh court beach --size 15.8 7.9`. |
| `./go.sh measure NAME --size LENGTH WIDTH` | Saves a place's measurements without starting a session. |
| `./go.sh places` | Lists every place, its measurements, and whether its cameras are calibrated. |
| `./go.sh save NAME` | Keeps the current camera positions for that place. |
| `./go.sh check` | Finds the Pis, starts the time server, copies the latest code, and checks clock sync, power, and temperature. Does not start the cameras. |
| `./go.sh views` | Opens both live camera views in the browser. The cameras must already be running. |
| `./go.sh tracker NAME` | Restarts only the 3D tracker for that place (`home` if you leave the name out). |
| `./go.sh stop` | Stops the camera programs on both Pis. |
| `./go.sh off` | Shuts down both Pis. Unplug them only after the green lights stop blinking. |
| `./go.sh` | Prints the list of commands. |

# Courts and Measurements:
Two kinds of settings are kept apart:

- **Lens values** belong to each camera and stay the same everywhere. Only `calibrate.py` changes them.
- **Place settings** change with where you play: court size, net height, ball size, search area, camera positions, and saved ball colors.

| Place | Court | Net | Ball |
| --- | --- | --- | --- |
| `home` | 1.16 × 0.54 m table | None | Tennis |
| `beach` | 16 × 8 m | 2.43 m | Volleyball |
| `indoor` | 18 × 9 m | 2.43 m | Volleyball |
| `tennis` | 23.77 × 10.97 m (doubles) | 1.07 m at the posts | Tennis |

These are starting values. For the best accuracy, measure the real court in meters and enter the long side first:

```bash
./go.sh measure beach --size 15.8 7.9 --diagonals 17.66 17.67
```

The two diagonals are optional. They check that the court is a true rectangle, which the calibration assumes. To add your own place, use a new name:

```bash
./go.sh measure driveway --size 10 5 --net 2.24 --ball 0.21
./go.sh court driveway
```

Other options are `--height` and `--margin`, which set how high and how far outside the lines to look for the ball, `--colors tennis` or `avp` for the starting ball colors, and `--like NAME`, which copies the other settings of a built-in place into a new one. If you change a court's size, the program asks you to calibrate that court again.

On a full tennis court, a far-away tennis ball is only 1–2 pixels wide with these cameras, so expect it to be missed. A smaller area works better.

# Full Setup:

### 1. What you need
- An Apple Silicon Mac with [Homebrew](https://brew.sh/) and Python 3
- Two Raspberry Pi 4s, each with an IMX708 Wide camera
- A stable mount for each camera
- One Wi-Fi network or phone hotspot shared by all three computers

### 2. Set up the Mac

```bash
brew install chrony
pip3 install opencv-python numpy matplotlib
./go.sh doctor
```

Notes about a missing SSH key or beach calibration are normal at this point.

### 3. Set up the Pis
1. Use Raspberry Pi Imager to install 64-bit Raspberry Pi OS on each card. Set a different hostname and username for each Pi, add your Wi-Fi, and turn on SSH. The scripts expect each Pi's hostname and username to be the same.
2. Connect the cameras and check each one by running `rpicam-still -n -o test.jpg` on its Pi.
3. Replace my device names with yours:
   - `go.sh`: the Pi usernames in `pod_user` and the fallback addresses in `pod_homeip`
   - `pi/pod_prepare.sh`: the Mac's `.local` name
4. On the Mac, run `./go.sh setup` and enter each Pi's password when asked.

`setup` lets the Pi user run `sudo` without a password, so only use it on Pis dedicated to this project.

### 4. Calibrate each lens
The calibration files in this repo belong to my cameras, so yours need their own. In the commands below, `<pi-a>` means `username@hostname.local` for camera A.

1. Open `calibration/checkerboard_screen.html` on the Mac, press F for full screen, and measure one square.
2. On camera A's Pi, run `python3 capture_calib.py A`. Open the address it prints **on a different device**, since the Mac is showing the checkerboard. Move the camera until every zone has enough photos; it saves them automatically.
3. On the Mac, copy the photos and calibrate, using your square size in meters:

```bash
mkdir -p calibration/images_A
scp '<pi-a>:calib_A_*.jpg' calibration/images_A/
python3 calibration/calibrate.py A --square 0.0236
```

Repeat for camera B. Aim for an error below 0.5 pixels and photos that reach every edge of the picture. Do not change the resolution afterward. More detail is in the [calibration notes](calibration/CALIBRATION_NOTES.md).

### 5. Calibrate the camera positions
Repeat this step whenever a camera moves.

**Tabletop:** mark four dots in a rectangle and label one of them "1". Fix both cameras in place so each sees all four dots.

1. Run `python3 capture_one.py A` on camera A's Pi and `python3 capture_one.py B` on camera B's Pi.
2. On the Mac, enter your measured length and width in meters, copy the photos, and run the calibration:

```bash
./go.sh measure home --size 1.16 0.54
scp '<pi-a>:extrinsic_A.jpg' '<pi-b>:extrinsic_B.jpg' calibration/
python3 calibration/extrinsics.py --target table --reclick
```

3. Click dot "1" first, then go around the rectangle. Check that both saved `extrinsic_*_axes.jpg` pictures show the same origin and directions.
4. Save the result as the home calibration. **`./go.sh home` loads this copy, so skipping this step brings back the old positions:**

```bash
./go.sh save home
```

**Full-size courts:** `./go.sh court NAME` opens the court app with that place's measurements and saves the calibration for you.

# Running a Session:

### Home
1. Turn on both Pis and connect them to the same Wi-Fi as the Mac.
2. Run `./go.sh home`.
3. The first time, click **controls** above a camera view, click the ball in the picture, and press **Save**. The two cameras share these settings.
4. Toss the ball in an arc. The physics filter needs to see it fly, so rolling it will not work.
5. Finish with `./go.sh stop`, or `./go.sh off` to shut down the Pis.

### Beach
1. At home, save the phone hotspot on each Pi (only needed once), then run `./go.sh doctor` on the Mac:

   ```bash
   sudo nmcli connection add type wifi ifname wlan0 con-name hotspot ssid "<hotspot name>" \
     wifi-sec.key-mgmt wpa-psk wifi-sec.psk "<password>" \
     connection.autoconnect-priority 10 802-11-wireless.hidden yes
   ```

2. At the court, fix the cameras in place, put a cone on one corner, and turn on the hotspot.
3. Run `./go.sh beach` (or `./go.sh court NAME` for another court), choose the light, and answer `y` to calibrate the court.
4. For each camera in the court app: **Grab from Pi → Detect court** (or **Place corners**) **→ Mark cone corner → Calibrate → Save**. Before saving, check that the drawn lines sit on the real ones. Use the same cone corner for both cameras.
5. Press Enter in the terminal to start tracking.

Each run saves its 3D points to `mac/logs/` as a CSV file.

### If something goes wrong

| Problem | What to try |
| --- | --- |
| A Pi is not reachable | Check that it is on and using the same network as the Mac. On an iPhone hotspot, keep the Personal Hotspot screen open while the Pis join. |
| Clock not synced, or no 3D points | Run `./go.sh check`, then `./go.sh tracker NAME`. |
| The ball is not detected | Open the camera's controls, pick the right light profile, click the ball, and press Save. |
| 3D positions look wrong | A camera probably moved. Repeat step 5 of the setup. |
| Port 5005 is in use | Close the other tracker window. |

# All Individual Commands:
`go.sh` runs the main ones for you. These are useful for testing one part at a time. Add `--help` to any command marked with * to see all its options.

<details>
<summary><b>Mac programs</b></summary>

| Command | What it does |
| --- | --- |
| `python3 mac/tracker.py` * | Live 3D tracker. Uses the last place unless you add `--place NAME`. Options include `--no-plot` (text only) and `--duration 20`. |
| `python3 mac/court_app.py` * | Court calibration app at `http://localhost:8090`. Use `--pi-a` and `--pi-b` to set the Pi addresses, and `--place NAME` to use a place's measurements. |
| `python3 mac/places.py list` * | Stores the measurements and camera positions of each place. `go.sh` runs it for you. |
| `python3 mac/mac_receiver.py` | Prints the message rate and delay from each Pi. |
| `open mac/both_views.html` | Shows both cameras side by side. It uses my home addresses, so `./go.sh views` is easier. |
| `sudo /opt/homebrew/sbin/chronyd -x -d -f mac/chrony_server.conf` | Runs the Mac time server by hand. |
| `python3 calibration/calibrate.py A` * | Calibrates one lens. `--drop 3 17` leaves out bad photos. |
| `python3 calibration/extrinsics.py --target table --size 1.16 0.54` * | Finds both camera positions. `--reclick` lets you choose the dots again. |

</details>

<details>
<summary><b>Pi programs</b></summary>

Run these on a Pi, using `A` or `B` for the camera. Only one program can use a camera at a time, so run `./go.sh stop` first.

| Command | What it does |
| --- | --- |
| `python3 ball_live.py A --mac <mac-name>.local` * | Detects the ball, shows the controls page on port 8000, and sends positions to the Mac. Options include `--place court.json` (the place file `go.sh` copies over), `--no-roi` (search the whole picture), `--peer <other-pi>.local` (share settings), and `--profile indoor`, `sun`, `shade`, or `dusk`. |
| `python3 live_view.py A` * | Shows the camera on port 8000 without detection. Useful for aiming. |
| `python3 capture_calib.py A` * | Takes the checkerboard photos for lens calibration. |
| `python3 capture_one.py A` * | Takes one photo for position calibration. |
| `python3 pi_sender.py <mac-ip> A` | Sends made-up positions to test the network with `mac_receiver.py`. |

`pod_install.sh` and `pod_prepare.sh` are run by `go.sh`.

</details>

<details>
<summary><b>Simulations and tests (no Pis needed)</b></summary>

| Command | What it does |
| --- | --- |
| `python3 sandbox/fake_pis.py` * | Simulates both Pis with a ball bouncing on the table. |
| `python3 sandbox/fake_beach_pis.py` * | Simulates both Pis at the beach, with shadows, heads, and clutter. |
| `python3 sandbox/fake_court.py` * | Tests court detection on simulated photos. Try `--color white`. |
| `python3 sandbox/calib_sim.py` * | Tests lens calibration on simulated photos. |
| `python3 sandbox/extrinsics_sim.py` * | Tests position calibration on simulated photos. |
| `python3 sandbox/sim.py --back` * | Compares camera modes and positions, and maps the expected error. |
| `python3 sandbox/sim_3d.py` * | Animates how two camera rays meet at the ball. Try `--noise 15`. |
| `python3 sandbox/linear_camera_sandbox.py` | Checks the basic camera math against OpenCV. |

To measure the tracker's accuracy, start the tracker in one terminal:

```bash
python3 mac/tracker.py --place home --no-plot --duration 13
```

Then right away, in a second terminal, start the simulated cameras. When the tracker finishes, compare its log with the true path:

```bash
python3 sandbox/fake_pis.py
python3 sandbox/fake_pis.py --check "$(ls -t mac/logs/track_*.csv | head -1)"
```

</details>

# What's Used:

<p align="left">
  <a href="calibration/CALIBRATION_NOTES.md"><img alt="Calibration Notes" src="https://shieldcn.dev/badge/Calibration%20Notes.svg" /></a>
  <a href="sandbox/"><img alt="Simulations" src="https://shieldcn.dev/badge/Simulations.svg?color=636363" /></a>
</p>

| What's Used | What it does |
| --- | --- |
| [Python 3](https://www.python.org/) | Runs the camera, calibration, ball-detection, triangulation, and display code. |
| [OpenCV](https://opencv.org/) [1] | Detects the ball and court, calibrates the cameras, estimates camera position, and performs triangulation. |
| [NumPy](https://numpy.org/) [2] | Handles vectors, matrices, curve fitting, and the math behind 3D position calculations. |
| [Matplotlib](https://matplotlib.org/) [3] | Displays tracking results and plots the simulated 3D ball paths. |
| [Picamera2](https://github.com/raspberrypi/picamera2) | Controls the Arducam cameras and captures video from each Raspberry Pi. |
| Raspberry Pi 4 (2) | Each one runs a camera and its ball-detection software. |
| [Arducam 12MP IMX708 Wide Camera Module](https://docs.arducam.com/Raspberry-Pi-Camera/Native-camera/12MP-IMX708/) (2) | Provides high-resolution camera video for the two-view tracking setup. |
| [Raspberry Pi OS and Imager](https://www.raspberrypi.com/software/) | Provides the operating system and tools used to install and configure both Raspberry Pis. |
| SSH | Allows remote setup and control of the Raspberry Pis and their software. |
| MacBook | Receives tracking data, calculates the combined 3D position, and serves as the time server and display. |
| [chrony](https://chrony-project.org/) | Synchronizes clocks between the Raspberry Pis and the MacBook for consistent timing. |
| Calibration photos and sandbox simulations | Calibrate camera views and test ball paths without requiring a full live court. The photos are kept private. |
| Mark's power tools and camera-box materials | Used to build the physical camera housing for the court setup. |
| Tripod | Holds the camera enclosure and keeps the camera view stable and repeatable. |
| [Inspiration video](https://youtu.be/L23oIHZE14w) by Code In a Jiffy | "Build an AI/ML Tennis Analysis system with YOLO, PyTorch, and Key Point Extraction": the one-camera tennis-ball tracking video that inspired the project. |
| YOLO (pretrained object detection) | First attempt at ball detection; replaced with OpenCV logic because it ran better on the Raspberry Pis. Not in the current code. |
| [Shree K. Nayar's computer vision lectures](https://fpcv.cs.columbia.edu/) (Columbia) [9] | Taught me the camera calibration and triangulation concepts used in the tracker. |
| [Claude Code](https://claude.com/claude-code) | Helped turn the tracking math into software, configure the ball detector, debug problems, plan the project, manage version control, and draft the reviewed documentation. |
| GitHub Copilot | Helped with some README edits, which I reviewed. |

# Published Methods:
I use these methods through OpenCV. The papers are the ones OpenCV credits.

| Method | What it does |
| --- | --- |
| Camera calibration [4, 5] | Measures how each lens bends the picture, so it can be corrected. |
| Checkerboard corner detection [6] | Finds the calibration points in each photo. |
| Plane-based pose estimation (IPPE) [7] | Works out where each camera is from the court corners. |
| Three-point pose (P3P) [8] | Rebuilds the court when some of its lines are hidden. |

# References:

1. G. Bradski, "The OpenCV Library," *Dr. Dobb's Journal of Software Tools*, 2000.
2. C. R. Harris, K. J. Millman, S. J. van der Walt, et al., "Array programming with NumPy," *Nature*, vol. 585, pp. 357–362, 2020. [doi:10.1038/s41586-020-2649-2](https://doi.org/10.1038/s41586-020-2649-2)
3. J. D. Hunter, "Matplotlib: A 2D Graphics Environment," *Computing in Science & Engineering*, vol. 9, no. 3, pp. 90–95, 2007. [doi:10.1109/MCSE.2007.55](https://doi.org/10.1109/MCSE.2007.55)
4. Z. Zhang, "A flexible new technique for camera calibration," *IEEE Transactions on Pattern Analysis and Machine Intelligence*, vol. 22, no. 11, pp. 1330–1334, 2000. [doi:10.1109/34.888718](https://doi.org/10.1109/34.888718)
5. J.-Y. Bouguet, *Camera Calibration Toolbox for Matlab*.
6. A. Duda and U. Frese, "Accurate Detection and Localization of Checkerboard Corners for Calibration," *29th British Machine Vision Conference (BMVC)*, 2018. [PDF](http://bmvc2018.org/contents/papers/0508.pdf)
7. T. Collins and A. Bartoli, "Infinitesimal Plane-Based Pose Estimation," *International Journal of Computer Vision*, vol. 109, no. 3, pp. 252–286, 2014. [doi:10.1007/s11263-014-0725-5](https://doi.org/10.1007/s11263-014-0725-5)
8. Y. Ding, J. Yang, V. Larsson, C. Olsson, and K. Åström, "Revisiting the P3P Problem," *IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, 2023. [PDF](https://openaccess.thecvf.com/content/CVPR2023/papers/Ding_Revisiting_the_P3P_Problem_CVPR_2023_paper.pdf)
9. S. K. Nayar, *First Principles of Computer Vision*, lecture series, Columbia University. [fpcv.cs.columbia.edu](https://fpcv.cs.columbia.edu/)
