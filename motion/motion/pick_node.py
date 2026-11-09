"""Coordinate a pick-and-place task using the Franka robot.

ROS Interfaces:
    Services:
        pick (std_srvs/srv/Trigger):
            Starts the pick-and-place task.

    Actions:
        gripper_action (control_msgs/action/GripperCommand):
            Commands the Franka gripper to open and close.

    Parameters:
        gripper_action (str): ROS action name for the gripper controller.
        open_width (float): Desired gripper opening in meters.
        closed_width (float): Desired gripper closing width in meters.
        lower_distance (float): Distance to lower the gripper in meters.
        lift_distance (float): Distance to lift the object in meters.
        end_effector_link (str): Robot link used for Cartesian movements.
"""

import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.executors import MultiThreadedExecutor

from std_srvs.srv import Trigger
from geometry_msgs.msg import PoseStamped
from action_msgs.msg import GoalStatus
from moveit_msgs.msg import MoveItErrorCodes
from control_msgs.action import GripperCommand

from motion.MotionPlanner import MotionPlanner
from motion.RobotState import RobotState

from copy import deepcopy
from moveit_msgs.srv import GetCartesianPath
from moveit_msgs.action import ExecuteTrajectory

from moveit_msgs.msg import AttachedCollisionObject, CollisionObject, PlanningScene
from moveit_msgs.srv import ApplyPlanningScene
from shape_msgs.msg import SolidPrimitive
from geometry_msgs.msg import Pose


class PickNode(Node):
    """Coordinate the pick-and-place sequence using the group's code."""

    def __init__(self):
        """Initialize the pick-and-place ROS node and its components."""
        super().__init__("pick_node")

        self.planner = MotionPlanner(self)
        self.robot_state = RobotState(self)

        # Keep pick requests separate from the clients they depend on.
        self.pick_callback_group = MutuallyExclusiveCallbackGroup()
        self.pick_service = self.create_service(
            Trigger, "pick", self.pick_callback,
            callback_group=self.pick_callback_group
        )

        # Configure the gripper action client.
        self.declare_parameter("gripper_action", "/fer_gripper/gripper_action")
        self.declare_parameter("open_width", 0.06)  # TODO: Verify required gripper width.
        self.declare_parameter("closed_width", 0.02)  # TODO: Adjust for the actual object.

        self.gripper_action_name = self.get_parameter("gripper_action").value
        self.open_width = self.get_parameter("open_width").value
        self.closed_width = self.get_parameter("closed_width").value
        self.franka_hand_controller = ActionClient(self, GripperCommand, self.gripper_action_name)

        # Configure vertical movement.
        self.declare_parameter("lower_distance", 0.10)
        self.declare_parameter("lift_distance", 0.03)  # TODO: Verify lift height.
        self.declare_parameter("end_effector_link", "fer_hand_tcp")

        self.lower_distance = self.get_parameter("lower_distance").value
        self.lift_distance = self.get_parameter("lift_distance").value
        self.end_effector_link = self.get_parameter("end_effector_link").value

        # MoveIt interfaces for Cartesian paths.
        self.cartesian_client = self.create_client(GetCartesianPath, "/compute_cartesian_path")
        self.trajectory_client = ActionClient(self, ExecuteTrajectory, "/execute_trajectory")

        # Configure the object for attachment.
        self.declare_parameter("object_id", "pick_object")
        self.declare_parameter("object_size", [0.04, 0.04, 0.08])  # TODO: Actual [x, y, z] dimensions.
        self.declare_parameter("object_offset", [0.0, 0.0, 0.0])  # TODO: Object center relative to attachment link.
        self.declare_parameter("object_touch_links", ["fer_hand", "fer_leftfinger", "fer_rightfinger"])  # TODO: Verify link names.

        self.object_id = self.get_parameter("object_id").value
        self.object_size = self.get_parameter("object_size").value
        self.object_offset = self.get_parameter("object_offset").value
        self.object_touch_links = self.get_parameter("object_touch_links").value

        self.planning_scene_client = self.create_client(ApplyPlanningScene, "/apply_planning_scene")

        # Configure the destination on the opposite side of the obstacle.
        self.declare_parameter("place_position", [0.0, 0.0, 0.0])  # TODO: Actual [x, y, z] coordinates.
        self.declare_parameter("place_position_configured", False)

        self.place_position = self.get_parameter("place_position").value
        self.place_position_configured = self.get_parameter("place_position_configured").value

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

    async def close_gripper(self):
        """Close the gripper around the object and check the result.

        Returns:
            bool: True if the gripper action reports success.
        """
        # Check whether the gripper controller is available.
        if not self.franka_hand_controller.server_is_ready():
            self.get_logger().error("Gripper action server unavailable.")
            return False

        # Request the desired finger position.
        goal = GripperCommand.Goal()
        goal.command.position = self.closed_width / 2.0
        goal.command.max_effort = 20.0  # TODO: Verify safe gripping force.

        movement_request = await self.franka_hand_controller.send_goal_async(goal)

        if not movement_request.accepted:
            self.get_logger().error("Gripper closing request rejected.")
            return False

        # Wait for the gripper action to finish.
        result = await movement_request.get_result_async()

        if result.status == GoalStatus.STATUS_SUCCEEDED and (result.result.reached_goal or result.result.stalled):
            self.get_logger().info("Gripper closing command completed.")
            return True
        else:
            self.get_logger().error("Gripper failed to close.")
            return False

    # BEGIN_CITATION [1j]
    async def move_vertical(self, approach_pose, lifting = False):
        """Move the gripper vertically downward or upward.

        Args:
            approach_pose (PoseStamped): Original pose above object.
            lifting (bool): True to lift, False to lower.

        Returns:
            bool: True if the movement completes successfully.
        """
        # Calculate the target position for lowering or lifting.
        target_pose = deepcopy(approach_pose.pose)

        if lifting:
            target_pose.position.z = approach_pose.pose.position.z - self.lower_distance + self.lift_distance
        else:
            target_pose.position.z = approach_pose.pose.position.z - self.lower_distance

        # Check that the required MoveIt interfaces are available.
        if not self.cartesian_client.service_is_ready() or not self.trajectory_client.server_is_ready():
            self.get_logger().error("Cartesian planning or execution is unavailable.")
            return False

        current_joints = self.robot_state.get_joint_config()

        if current_joints is None:
            self.get_logger().error("Current joint configuration is unavailable.")
            return False

        # Request a straight downward path from the current robot state.
        request = GetCartesianPath.Request()
        request.header.frame_id = approach_pose.header.frame_id
        request.group_name = "fer_arm"
        request.link_name = self.end_effector_link
        request.start_state.joint_state = current_joints
        request.waypoints = [target_pose]
        request.max_step = 0.01
        request.jump_threshold = 0.0
        request.avoid_collisions = True

        result = await self.cartesian_client.call_async(request)

        # Reject incomplete, unsuccessful, or collision-blocked paths.
        if result.error_code.val != MoveItErrorCodes.SUCCESS or result.fraction < 0.999:
            self.get_logger().error("Could not plan the complete vertical path.")
            return False

        # Send the completed path for execution.
        goal = ExecuteTrajectory.Goal()
        goal.trajectory = result.solution

        movement_request = await self.trajectory_client.send_goal_async(goal)

        if not movement_request.accepted:
            self.get_logger().error("Vertical movement was rejected.")
            return False

        # Wait until execution finishes.
        movement_result = await movement_request.get_result_async()

        if movement_result.status == GoalStatus.STATUS_SUCCEEDED and movement_result.result.error_code.val == MoveItErrorCodes.SUCCESS:
            self.get_logger().info("Vertical movement completed successfully.")
            return True
        else:
            self.get_logger().error("Vertical movement failed.")
            return False

    async def attach_object(self):
        """Attach a box representing the grasped object to the robot.

        Returns:
            bool: True if MoveIt accepts the planning scene update.
        """
        # Make sure the planning scene service is available.
        if not self.planning_scene_client.service_is_ready():
            self.get_logger().error("Planning scene service unavailable.")
            return False

        # Create a rectangular collision object using scene parameters.
        box = SolidPrimitive()
        box.type = SolidPrimitive.BOX
        box.dimensions = list(self.object_size)

        # Locate the box relative to the robot's attachment link.
        box_pose = Pose()
        box_pose.position.x = self.object_offset[0]
        box_pose.position.y = self.object_offset[1]
        box_pose.position.z = self.object_offset[2]
        box_pose.orientation.w = 1.0

        collision_object = CollisionObject()
        collision_object.id = self.object_id
        collision_object.header.frame_id = self.end_effector_link
        collision_object.primitives = [box]
        collision_object.primitive_poses = [box_pose]
        collision_object.operation = CollisionObject.ADD

        # Attach the collision object to the end-effector.
        attached_object = AttachedCollisionObject()
        attached_object.link_name = self.end_effector_link
        attached_object.object = collision_object
        attached_object.touch_links = list(self.object_touch_links)

        # Send only the changes to the existing planning scene.
        scene = PlanningScene()
        scene.is_diff = True
        scene.robot_state.is_diff = True
        scene.robot_state.attached_collision_objects = [attached_object]

        request = ApplyPlanningScene.Request()
        request.scene = scene

        result = await self.planning_scene_client.call_async(request)

        if result is not None and result.success:
            self.get_logger().info("Object attached to the end-effector.")
            return True
        else:
            self.get_logger().error("Failed to attach object to the planning scene.")
            return False

    async def detach_object(self):
        """Remove the attached object from the robot's planning scene.

        Returns:
            bool: True if MoveIt accepts the detach request.
        """
        # Check that the planning scene service is available.
        if not self.planning_scene_client.service_is_ready():
            self.get_logger().error("Planning scene service unavailable.")
            return False

        # Identify the object to remove from the end-effector.
        attached_object = AttachedCollisionObject()
        attached_object.link_name = self.end_effector_link
        attached_object.object.id = self.object_id
        attached_object.object.operation = CollisionObject.REMOVE

        # Send the attachment removal as a planning scene update.
        scene = PlanningScene()
        scene.is_diff = True
        scene.robot_state.is_diff = True
        scene.robot_state.attached_collision_objects = [attached_object]

        request = ApplyPlanningScene.Request()
        request.scene = scene

        result = await self.planning_scene_client.call_async(request)

        if result is not None and result.success:
            self.get_logger().info("Object detached from the end-effector.")
            return True
        else:
            self.get_logger().error("Failed to detach the object.")
            return False


    async def move_to_place(self, approach_pose):
        """Move the attached object to the other side of the obstacle.

        Args:
            approach_pose (PoseStamped): Original approach pose above the object.

        Returns:
            bool: True if the robot completes the requested movement.
        """
        # Do not move until the destination coordinates are verified.
        if not self.place_position_configured:
            self.get_logger().error("Destination coordinates have not been configured.")
            return False

        # Create the destination pose with the same gripper orientation.
        place_pose = deepcopy(approach_pose)
        place_pose.pose.position.x = self.place_position[0]
        place_pose.pose.position.y = self.place_position[1]
        place_pose.pose.position.z = self.place_position[2]

        # Read the robot's current joint configuration.
        current_joints = self.robot_state.get_joint_config()

        if current_joints is None:
            self.get_logger().error("Current joint configuration is unavailable.")
            return False

        # Request a collision-aware movement to the destination.
        plan_future = self.planner.plan_pose(current_joints, place_pose, execute_later=False)
        movement_request = await plan_future

        if not movement_request.accepted:
            self.get_logger().error("Destination movement request rejected.")
            return False

        # Wait for the movement to finish.
        result = await movement_request.get_result_async()

        if result.status == GoalStatus.STATUS_SUCCEEDED and result.result.error_code.val == MoveItErrorCodes.SUCCESS:
            self.get_logger().info("Object moved to the destination successfully.")
            return True
        else:
            self.get_logger().error("Failed to move object to the destination.")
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

        # Bullet Point 3: Lower the gripper toward the object.
        gripper_lowered = await self.move_vertical(goal_pose, lifting=False)

        if not gripper_lowered:
            response.success = False
            response.message = "Failed to lower the gripper."
            return response

        # Bullet Point 4: Close the gripper around the object.
        gripper_closed = await self.close_gripper()

        if not gripper_closed:
            response.success = False
            response.message = "Failed to close the gripper."
            return response

        # Bullet Point 5: Lift the object slightly off the table.
        object_lifted = await self.move_vertical(goal_pose, lifting=True)

        if not object_lifted:
            response.success = False
            response.message = "Failed to lift the object."
            return response

        # Bullet Point 6: Attach the object to the end-effector.
        object_attached = await self.attach_object()

        if not object_attached:
            response.success = False
            response.message = "Failed to attach the object."
            return response

        # Bullet Point 7: Move the object to the other side of the obstacle.
        object_moved = await self.move_to_place(goal_pose)

        if not object_moved:
            response.success = False
            response.message = "Failed to move the object to the destination."
            return response

        # Bullet Point 8: Release the object and detach it.
        gripper_opened = await self.open_gripper()

        if not gripper_opened:
            response.success = False
            response.message = "Failed to release the object."
            return response

        object_detached = await self.detach_object()

        if not object_detached:
            response.success = False
            response.message = "Failed to detach the object."
            return response

        # All pick-and-place steps have completed.
        response.success = True
        response.message = "Pick-and-place task completed successfully."
        return response


def main(args=None):
    """Initialize ROS 2 and run the pick-and-place node."""
    rclpy.init(args=args)
    node = PickNode()
    executor = MultiThreadedExecutor(num_threads=4)

    try:
        executor.add_node(node)
        executor.spin()
    finally:
        executor.shutdown()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
    # END_CITATION
