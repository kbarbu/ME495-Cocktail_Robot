from geometry_msgs.msg import PoseStamped

from rclpy.node import Node

import numpy as np

class Pour():
    """Return a pouring position given cup position."""

    def __init__(self, node: Node):
        """Initialize class with a ROS node and set up clients."""
        self.node = node

        self.node.declare_parameter('x_offset', -0.094)
        self.node.declare_parameter('y_offset', -0.235)
        self.node.declare_parameter('z_offset', 0.16)

        self.x_offset = self.node.get_parameter('x_offset').value
        self.y_offset = self.node.get_parameter('y_offset').value
        self.z_offset = self.node.get_parameter('z_offset').value

        self.goal_pose = PoseStamped()

    def pour_setup(self, cup_pose, bottle: float = 0):
        """
        Send the robot to the target pose.

        Args: cup_pose: A PoseStamped object of the cup.

        Returns: A Pose object for the gripper to pour from.

        """
        self.goal_pose.header.frame_id = 'base'
        self.goal_pose.pose.position.x = cup_pose.pose.position.x + self.x_offset
        self.goal_pose.pose.position.y = cup_pose.pose.position.y + self.y_offset
        self.goal_pose.pose.position.z = cup_pose.pose.position.z + self.z_offset

        if bottle == 2:
            self.goal_pose.pose.position.y = self.goal_pose.pose.position.y + 0.01

        self.goal_pose.pose.orientation.x = 0.0
        self.goal_pose.pose.orientation.y = np.sin(np.pi / 4.0)
        self.goal_pose.pose.orientation.z = 0.0
        self.goal_pose.pose.orientation.w = np.cos(np.pi / 4.0)

        # self.goal_pose.pose.orientation.x = -0.5
        # self.goal_pose.pose.orientation.y =  0.5
        # self.goal_pose.pose.orientation.z =  0.5
        # self.goal_pose.pose.orientation.w =  0.5

        return self.goal_pose

    def pour_orientation(self):
        self.goal_pose.pose.orientation.x = -0.6123724
        self.goal_pose.pose.orientation.y = 0.3535534
        self.goal_pose.pose.orientation.z = -0.6123724
        self.goal_pose.pose.orientation.w = 0.3535534
        # self.goal_pose.pose.orientation.x = 0.2705981
        # self.goal_pose.pose.orientation.y = 0.6532815
        # self.goal_pose.pose.orientation.z = 0.2705981
        # self.goal_pose.pose.orientation.w = 0.6532815

        return self.goal_pose