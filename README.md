# ME450 Embedded Systems Homework 2
Authors: Karissa Barbu, Gina Jiang, Marika Ragnartz, Jeremiah Richard

Motion contains a library to simplify planning with the /move_group node, and runs a pick and 
place demo in Rviz as well as on a Franka. The pick and place demo involves picking up a block, moving it
over a barrier, and dropping the block on the other side of the barrier.

## Quickstart
1. ssh into station and run `ros2 launch franka_fer_moveit_config real.launch.py use_rviz:=false robot_ip:=panda.robot` to start the controllers and moveit.
2. In a separate terminal, run `ros2 launch motion pickplace.launch.xml` to start the Franka demo and run pick_node. The launch file takes an argument `demo` the defaults to True and starts the Franka demo. If False, only Rviz is launched.
3. In a third terminal, run `ros2 service call /pick std_srvs/srv/Trigger` to start the pick and place task.
5. Here is a video of the Rviz demo:

6. Here is a video of the Franka demo:


https://github.com/user-attachments/assets/349ffc48-1515-419e-93e4-1f3214277b1c


