# Cocktail Making Robot
Authors: Karissa Barbu, Gina Jiang, Marika Ragnartz, Jeremiah Richard

Motion contains a library to simplify planning with the /move_group node, and runs a pick and 
place demo in Rviz as well as on a Franka. The pick and place demo involves picking up a block, moving it
over a barrier, and dropping the block on the other side of the barrier.

## Quickstart
1. ssh into station and run `ros2 launch franka_fer_moveit_config real.launch.py use_rviz:=false robot_ip:=panda.robot` to start the controllers and moveit.
2. On laptop, run `ros2 launch franka_fer_moveit_config moveit_rviz.launch.py robot_ip:=panda.robot` to launch Rviz.
3. In a separate terminal, run `ros2 run motion pick_node` to run pick_node.
4. (Optional) If only running the Rviz demo, use `ros2 launch motion pickplace.launch.xml` to start the Rviz demo and run pick_node.
5. In a third terminal, run `ros2 service call /pick std_srvs/srv/Trigger` to start the pick and place task.

## Nodes and Launch files

## Overall system Discussion

## Python environment setup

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

2. Install the pip packages into that workspace (not with plain `pip install`):

   ```bash
   PREFIX=$(ros2 pkg prefix py_venv) && PYTHONUSERBASE=$PREFIX pip3 install --user --break-system-packages -r <path-to-this-repo>/requirements.txt
   ```

3. Build the project workspace for this repo where `hw3-group` is the name of your other workspace running this repo:

   ```bash
   cd ~/ws/hw3-group
   source ~/ws/py/install/setup.bash
   colcon build
   ```

4. Check that it worked:

   ```bash
   source ~/ws/hw3-group/install/setup.bash
   python3 -c "import ultralytics, pyrealsense2; print('ok')"
   ```

## In every new terminal, run:

```bash
source /opt/ros/<distro>/setup.bash
source ~/ws/py/install/setup.bash
source ~/ws/hw3-group/install/setup.bash
```

Keep this order: each workspace sits on top of the one before it.

## Notes

- Pip packages can override system ones and break ROS packages. If that happens, install with
  `--no-deps`, or uninstall the conflicting package:
  `PYTHONUSERBASE=$(ros2 pkg prefix py_venv) pip3 uninstall --break-system-packages <package>`
- Only one program can use the RealSense at a time.
- `best.pt` (YOLO weights) and `calibration.json` must be next to `detector.py`, or installed
  with the package (see `data_files` in `setup.py`).
