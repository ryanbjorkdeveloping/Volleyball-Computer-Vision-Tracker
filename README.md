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
