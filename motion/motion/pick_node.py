"""Coordinate a pick-and-place task using the Franka robot.

ROS Interfaces:
    Services:
        pick (std_srvs/srv/Trigger):
            Starts the pick-and-place task.

    Actions:
        gripper_action (control_msgs/action/GripperCommand):
            Commands the Franka gripper to open.

    Parameters:
        gripper_action (str): ROS action name for the gripper controller.
        open_width (float): Desired gripper opening in meters.
"""

import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient

from std_srvs.srv import Trigger
from geometry_msgs.msg import PoseStamped
from action_msgs.msg import GoalStatus
from moveit_msgs.msg import MoveItErrorCodes
from control_msgs.action import GripperCommand

from motion.MotionPlanner import MotionPlanner
from motion.RobotState import RobotState


class PickNode(Node):
    """Coordinate the pick-and-place sequence using the group's code."""

    def __init__(self):
        """Initialize the pick-and-place ROS node and its components."""
        super().__init__("pick_node")

        self.planner = MotionPlanner(self)
        self.robot_state = RobotState(self)
        self.pick_service = self.create_service(Trigger, "pick", self.pick_callback)

        # Configure the gripper action client.
        self.declare_parameter("gripper_action", "/fer_gripper/gripper_action")
        self.declare_parameter("open_width", 0.06)  # TODO: Verify required gripper width.

        self.gripper_action_name = self.get_parameter("gripper_action").value
        self.open_width = self.get_parameter("open_width").value
        self.franka_hand_controller = ActionClient(self, GripperCommand, self.gripper_action_name)

    async def open_gripper(self):
        """Open the gripper and check whether the command succeeds.

        Returns:
            bool: True if the gripper reaches its requested opening.
        """
        # Check whether the gripper controller is available.
        if not self.franka_hand_controller.server_is_ready():
            self.get_logger().error("Gripper action server unavailable.")
            return False

        # Configure and send the gripper opening command.
        goal = GripperCommand.Goal()
        goal.command.position = self.open_width / 2.0
        goal.command.max_effort = 0.0

        movement_request = await self.franka_hand_controller.send_goal_async(goal)

        if not movement_request.accepted:
            self.get_logger().error("Gripper opening request rejected.")
            return False

        # Wait for completion and check the result.
        result = await movement_request.get_result_async()

        if result.status == GoalStatus.STATUS_SUCCEEDED and result.result.reached_goal:
            self.get_logger().info("Gripper opened successfully.")
            return True
        else:
            self.get_logger().error("Gripper opening failed.")
            return False

    async def pick_callback(self, request, response):
        """Handle a request to perform the pick-and-place task.

        Args:
            request (Trigger.Request): Incoming request to start the task.
            response (Trigger.Response): Response to populate with the result.

        Returns:
            Trigger.Response: Indicates whether the requested operations succeeded.
        """
        goal_pose = PoseStamped()
        goal_pose.header.frame_id = "world"

        # TODO: Replace example coordinates with the actual scene values.
        goal_pose.pose.position.x = 0.4
        goal_pose.pose.position.y = 0.2
        goal_pose.pose.position.z = 0.25

        # TODO: Verify the correct downward-facing gripper orientation.
        goal_pose.pose.orientation.x = 0.0
        goal_pose.pose.orientation.y = 0.0
        goal_pose.pose.orientation.z = 0.0
        goal_pose.pose.orientation.w = 1.0

        # Get the robot's current joint positions.
        current_joints = self.robot_state.get_joint_config()

        # Bullet Point 1: Request the movement.
        plan_future = self.planner.plan_pose(current_joints, goal_pose, execute_later=False)
        movement_request = await plan_future

        if not movement_request.accepted:
            response.success = False
            response.message = "Movement request rejected."
            return response

        # Wait for the arm movement to finish.
        result = await movement_request.get_result_async()

        if result.status != GoalStatus.STATUS_SUCCEEDED or result.result.error_code.val != MoveItErrorCodes.SUCCESS:
            response.success = False
            response.message = "Arm movement failed."
            return response

        # Bullet Point 2: Open the gripper.
        gripper_opened = await self.open_gripper()

        if not gripper_opened:
            response.success = False
            response.message = "Gripper opening failed."
            return response

        # Remaining pick-and-place steps have not been implemented.
        response.success = False
        response.message = "Approach and gripper opening completed; remaining steps pending."
        return response


def main(args=None):
    """Initialize ROS 2 and run the pick-and-place node."""
    rclpy.init(args=args)
    node = PickNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
