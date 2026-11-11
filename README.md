# ME450 Embedded Systems Homework 3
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
6. Here is a video of the Rviz demo:

https://github.com/user-attachments/assets/27c3cca9-cd78-4032-ad0d-f9dc160da585

7. Here is a video of the Franka demo:


https://github.com/user-attachments/assets/349ffc48-1515-419e-93e4-1f3214277b1c


