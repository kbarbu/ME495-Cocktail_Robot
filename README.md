# Cocktail Making Robot
Authors: Karissa Barbu, Gina Jiang, Marika Ragnartz, Jeremiah Richard

Motion contains a library to simplify planning with the /move_group node, and allows the Franka FER arm to pour a drink of up to four different juices into a cup. The bottle positions and cup position are detected from computer vision.

[![pouring demo](https://img.youtube.com/vi/z2Kwc_0eRWs/0.jpg)](https://www.youtube.com/watch?v=z2Kwc_0eRWs)


## Quickstart
1. ssh into station and run `ros2 launch franka_fer_moveit_config real.launch.py use_rviz:=false robot_ip:=panda.robot` to start the controllers and moveit.
2. On laptop, run `ros2 launch franka_fer_moveit_config moveit_rviz.launch.py robot_ip:=panda.robot` to launch Rviz.
3. In a separate terminal, run `ros2 run motion pour_node` to run pour_node.
4. In a third terminal, run `python3 src/F26_hw3_Group1/docs/robot.py` to connect to the [web server](https://me495-embeddedsystems.github.io/F26_hw3_Group1/) for users to submit their drinks online. The web-app runs continuously and there is no setup required to have it working.
    - Note: If running locally, run `ros2 service call /make_[drink_name] std_srvs/srv/Trigger` to start a drink order.

## Overall System
This project uses one RealSense camera and computer vision through the ultralytics YOLO package to detect the bottles based on the color tape at the bottom of each bottle. After receiving a drink order from a service call, the Franka arm will pick up and pour the required bottles of juice based on the predetermined recipe. This pouring position is determined from the cup position received from computer vision. The Franka also has the additional feature to pick up a battery-powered mixer and mix the drink after it has been made.

## Pour Node
The main node of this project is "pour_node" which controls the movement of the robot to pick up and pour each drink. The node receives the positions of the bottles and the cup from computer vision and determines the path to take to execute the drink order.

After picking up a bottle, the robot plans two paths and picks the shortest path to move to the pouring position. This path has an additional constraint to keep the gripper orientation parallel to the ground when grasping a bottle and moving into the pour position. The pour position is determined relative to the cup position and has a position constraint and an orientation constraint to ensure that the gripper can rotate in the correct direction to pour the bottle. After pouring from the bottle, the robot reverses the trajectory of the path it took and places the bottle down in the same location it picked the bottle up from.

# Python environment setup

Our vision code needs some extra pip packages. We install them into a separate ROS 2 workspace and source it underneath the project workspace. This follows the "Direct Into A Workspace" method from the
[course notes](https://nu-msr.github.io/ros_notes/ros2/howto/pip.html).

## One-time setup

1. Create the `py` workspace with an empty package, then build it:

   ```bash
   source /opt/ros/<distro>/setup.bash
   mkdir -p ~/ws/py/src
   cd ~/ws/py/src
   ros2 pkg create --build-type ament_python py_venv
   cd ~/ws/py
   colcon build
   source install/setup.bash
   ```

2. Install the pip packages into the `py` workspace (not with plain `pip install`):

   ```bash
   PREFIX=$(ros2 pkg prefix py_venv) && PYTHONUSERBASE=$PREFIX pip3 install --user --break-system-packages -r <path-to-this-repo>/requirements.txt
   ```

3. Build the project workspace for this repo where `hw3-group` is the name of your workspace:

   ```bash
   cd ~/ws/<hw3-group>
   source ~/ws/py/install/setup.bash
   colcon build
   ```

4. Check that it worked:

   ```bash
   source ~/ws/<hw3-group>/install/setup.bash
   python3 -c "import ultralytics, pyrealsense2; print('ok')"
   ```

## In every new terminal, run:

```bash
source /opt/ros/<distro>/setup.bash
source ~/ws/py/install/setup.bash
source ~/ws/<hw3-group>/install/setup.bash
```

Keep this order: each workspace sits on top of the one before it.

## Notes

- Pip packages can override system ones and break ROS packages. If that happens, install with
  `--no-deps`, or uninstall the conflicting package:
  `PYTHONUSERBASE=$(ros2 pkg prefix py_venv) pip3 uninstall --break-system-packages <package>`
- Only one program can use the RealSense at a time.
- `best.pt` (YOLO weights) and `calibration.json` must be next to `detector.py`, or installed
  with the package (see `data_files` in `setup.py`).

# Camera calibration

The demo uses the saved camera-to-robot transform in
`final_project/motion/motion/models/calibration.json`. Its `Tbc` matrix maps
RealSense color-camera coordinates in meters into the Franka base frame.
Use the saved file for the existing camera placement. Run the steps below
only when collecting a new calibration.

### Set up the camera laptop

Source ROS and the Python workspace from the setup above. Check that the
same Python environment can load the camera and tag libraries:

```bash
python3 -c 'import cv2, numpy, scipy, pyrealsense2; from apriltag import apriltag; apriltag("tagStandard41h12")'
```

If the AprilTag import fails on Ubuntu, run `sudo apt install python3-apriltag`
and repeat the check. The binding reads the team's Standard41 tag in the lab.
If SciPy is missing, install it with `sudo apt install python3-scipy`.
`pyrealsense2` is installed through the Python workspace setup above.

Keep the repository under your ROS workspace's `src/` directory. From the
workspace root (the directory containing `src/`), build only the
`camera_calibration` package, source the workspace, and check the command:

```bash
colcon build --packages-select camera_calibration
source install/setup.bash
ros2 run camera_calibration calibrate --help
```

### Verify camera calibration with OpenCV 5.1.0

The calibration suite passed with OpenCV 4.10.0 and 5.1.0. The commands
below load OpenCV 5.1.0 from a temporary directory, confirm the version,
and run the calibration tests without hardware.

```bash
(
  set -e
  OPENCV_DIR="$(mktemp -d)"
  python3 -m pip install --no-deps --target "$OPENCV_DIR" opencv-python==5.1.0.95
  export PYTHONPATH="$OPENCV_DIR${PYTHONPATH:+:$PYTHONPATH}"
  python3 -c 'import cv2; print(cv2.__version__, cv2.__file__); assert cv2.__version__ == "5.1.0"'
  colcon test --packages-select camera_calibration --return-code-on-test-failure
  colcon test-result --verbose
)
```

### Collect a new calibration if needed

Connect the Intel RealSense to the camera laptop, keep the camera fixed,
and rigidly attach the calibration AprilTag to the gripper.
Close RealSense Viewer so the calibration tool can open the camera. Use
the lab station's live Franka transform feed and the same `ROS_DOMAIN_ID`
on both computers. On the laptop, run `ros2 run tf2_ros tf2_echo base fer_hand_tcp`.
Check that the timestamps keep advancing and the pose updates after you
hand-guide the arm. If the feed stops in white-light mode, pause and have
the lab operator restore it before collecting. Stop the check with Ctrl+C.

The example uses the team's RealSense and AprilTag. Set `CAMERA_SERIAL`
to your Intel RealSense serial number and `STATION_SSH` to your station login.
If you use a different AprilTag, update `--family`, `--id`, and `--size` in
both commands. Measure the tag side between its detection corners in meters.
The collector uses SSH to match camera timestamps to the station clock.

```bash
CAMERA_SERIAL=938422076779
STATION_SSH=student@station.robot
RUN_DIR="$(mktemp -d)"
ros2 run camera_calibration calibrate detect \
  --serial "$CAMERA_SERIAL" --family tagStandard41h12 --id 152 --size 0.05644 \
  --width 1920 --height 1080 --fps 30 --frames 60 --image "$RUN_DIR/corners.png"

ros2 run camera_calibration calibrate collect \
  --serial "$CAMERA_SERIAL" --family tagStandard41h12 --id 152 --size 0.05644 \
  --width 1920 --height 1080 --fps 30 --base base --gripper fer_hand_tcp \
  --fixed-confirmed --solve-mount --station-clock "$STATION_SSH" \
  --preview --record-repeats --output "$RUN_DIR/calibration.json"
```

Confirm that the detection check can see the tag before collecting poses.
Use the guiding buttons to move the arm by hand while the lights are white.
Click the camera preview. Press **Enter** after the robot stops at each
pose. Check that the report's pose count increases before moving on.
Rejected captures and recorded repeats do not count. Collect at least six
accepted poses, rotating the wrist about at least two axes, then press **Q**.
The last accepted pose is held out for validation.

### Review and install the new calibration

Review `$RUN_DIR/calibration.json` before replacing the demo calibration.
Only proceed when the report status is `checks_passed_lab_review_required`
and the lab team has reviewed the result. Export the matrix to a separate
file first:

```bash
python3 - "$RUN_DIR/calibration.json" "$RUN_DIR/calibration-for-motion.json" <<'PY'
import json
from pathlib import Path
import sys

report = json.loads(Path(sys.argv[1]).read_text())
result = report["result"]
if result["status"] != "checks_passed_lab_review_required":
    raise SystemExit(f"Calibration not exported: {result['status']}")
with Path(sys.argv[2]).open("x") as output:
    json.dump({"Tbc": result["T_base_camera"]}, output, indent=2)
PY
```

After approval, from the repository root, back up the existing file and
copy the new transform into the detector's models folder:

```bash
CALIBRATION=final_project/motion/motion/models/calibration.json
cp "$CALIBRATION" "$RUN_DIR/calibration-before-update.json" &&
  cp "$RUN_DIR/calibration-for-motion.json" "$CALIBRATION"
```

From the ROS workspace root, run `colcon build --packages-select motion`
and `source install/setup.bash`, then restart the detector or pour node so
it reads the new matrix.
