"""Coordinate a pick-and-place task using the Franka robot.

ROS Interfaces:
    Services:
        pick (std_srvs/srv/Trigger):
            Starts the pick-and-place task.

    Publishers:
        None directly.

    Subscribers:
        None directly.

    Parameters:
        TBD.
"""

import rclpy
from rclpy.node import Node
from std_srvs.srv import Trigger

from motion.MotionPlanner import MotionPlanner
from motion.RobotState import RobotState
from motion.PlanningScene import PlanningScene
from geometry_msgs.msg import PoseStamped
from action_msgs.msg import GoalStatus
from moveit_msgs.msg import MoveItErrorCodes

class PickNode(Node):
    """Coordinate the pick-and-place sequence using the group's code."""

    def __init__(self):
        """Initialize the pick-and-place ROS node and its components."""
        super().__init__("pick_node")

        self.planner = MotionPlanner(self)
        self.robot_state = RobotState(self)
        self.pick_service = self.create_service(Trigger, "pick", self.pick_callback)

    async def pick_callback(self, request, response):
        """Handle a request to perform the pick-and-place task.

        Args:
            request (Trigger.Request): Incoming request to start the task.
            response (Trigger.Response): Response to populate with the result.

        Returns:
            Trigger.Response: Indicates whether the requested motion succeeded.
        """
        goal_pose = PoseStamped()
        goal_pose.header.frame_id = "world"

        # example positions for pick and place
        goal_pose.pose.position.x = 0.4
        goal_pose.pose.position.y = 0.2
        goal_pose.pose.position.z = 0.25

        goal_pose.pose.orientation.x = 0.0
        goal_pose.pose.orientation.y = 0.0
        goal_pose.pose.orientation.z = 0.0
        goal_pose.pose.orientation.w = 1.0

        # get robot current joint positions
        current_joints = self.robot_state.get_joint_config()



        # Request the movement and wait for MoveIt to accept or reject it.
        plan_future = self.planner.plan_pose(current_joints, goal_pose, execute_later = False)
        movement_request = await plan_future

        if not movement_request.accepted:
            response.success = False
            response.message = "Movement request rejected."
            return response

        # Wait for the movement to finish.
        result = await movement_request.get_result_async()

        # Check whether the movement succeeded.
        response.success = result.status == GoalStatus.STATUS_SUCCEEDED and result.result.error_code.val == MoveItErrorCodes.SUCCESS
        response.message = "Movement completed." if response.success else "Movement failed."

        return response

    def main(args=None):
        """Initialize ROS 2 and run the pick-and-place node."""
        rclpy.init(args = args)
        node = PickNode()
        rclpy.spin(node)
        node.destroy_node()
        rclpy.shutdown()


    if __name__ == "__main__":
        main()


