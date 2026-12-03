from geometry_msgs.msg import Pose

import numpy as np

class Pour():
    """Return a pouring position given cup position."""

    def __init__(self):
        """Initialize class with a ROS node and set up clients."""
        self.declare_parameter('y_offset', 0.25)
        self.declare_parameter('z_offset', 1.0)

        self.y_offset = self.get_parameter('y_offset').value
        self.z_offset = self.get_parameter('z_offset').value

        self.goal_pose = Pose()

    def pour_setup(self, cup_pose):
        """
        Send the robot to the target pose.

        Args: cup_pose: A Pose object of the cup.

        Returns: A Pose object for the gripper to pour from.

        """
        self.goal_pose.pose.position.x = cup_pose.pose.position.x
        self.goal_pose.pose.position.y = cup_pose.pose.position.y + self.y_offset
        self.goal_pose.pose.position.z = cup_pose.pose.position.z + self.z_offset

        self.goal_pose.orientation.x = 0.0
        self.goal_pose.orientation.z = 0.0
        self.goal_pose.orientation.y = np.sin(np.pi / 4.0)
        self.goal_pose.orientation.w = np.cos(np.pi / 4.0)

        return self.goal_pose

    def pour_orientation(self):
        self.goal_pose.pose.orientation.x = -0.6532815
        self.goal_pose.pose.orientation.y =  0.2705981
        self.goal_pose.pose.orientation.z = -0.6532815
        self.goal_pose.pose.orientation.w =  0.2705981

        return self.goal_pose