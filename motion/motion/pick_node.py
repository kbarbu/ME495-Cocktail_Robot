"""Coordinate the pick-and-place task in Franka MOCK DEMO ONLY.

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
from geometry_msgs.msg import PoseStamped, Pose
from action_msgs.msg import GoalStatus
from moveit_msgs.msg import (MoveItErrorCodes, PlanningSceneComponents)
from control_msgs.action import GripperCommand

from motion.MotionPlanner import MotionPlanner
from motion.RobotState import RobotState

from copy import deepcopy
from moveit_msgs.srv import GetCartesianPath
from moveit_msgs.action import ExecuteTrajectory, MoveGroup

from moveit_msgs.msg import AttachedCollisionObject, CollisionObject, PlanningScene
from moveit_msgs.srv import ApplyPlanningScene, GetPlanningScene
from shape_msgs.msg import SolidPrimitive
from moveit_msgs.msg import (BoundingVolume, Constraints, PositionConstraint, OrientationConstraint)
from tf2_ros import Buffer, TransformListener
from rclpy.time import Time
import math
import time
import asyncio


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
        self.declare_parameter("closed_width", 0.04)  # TODO: Adjust for the actual object.

        self.gripper_action_name = self.get_parameter("gripper_action").value
        self.open_width = self.get_parameter("open_width").value
        self.closed_width = self.get_parameter("closed_width").value
        self.franka_hand_controller = ActionClient(self, GripperCommand, self.gripper_action_name)

        # Configure vertical movement.
        self.declare_parameter("lower_distance", 0.33)
        self.declare_parameter("lift_distance", 0.06)  # TODO: Verify lift height.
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
        self.declare_parameter("object_touch_links", ["fer_hand", "fer_leftfinger", "fer_rightfinger"])  # TODO: Verify link names.

        self.object_id = self.get_parameter("object_id").value
        self.object_size = self.get_parameter("object_size").value
        self.object_touch_links = self.get_parameter("object_touch_links").value + [self.end_effector_link]

        self.planning_scene_client = self.create_client(ApplyPlanningScene, "/apply_planning_scene")
        self.scene_read_client = self.create_client(GetPlanningScene, "/get_planning_scene")
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.move_group_client = ActionClient(self, MoveGroup, "/move_action")

        # Scene geometry is specified in the launch configuration, in base-frame meters.
        self.declare_parameter("table_position", [0.45, 0.0, -0.05])
        self.declare_parameter("table_size", [0.60, 0.65, 0.10])
        self.declare_parameter("obstacle_position", [0.30, 0.0, 0.14])
        self.declare_parameter("obstacle_size", [0.05, 0.07, 0.28])
        self.declare_parameter("object_position", [0.45, 0.20, 0.04])
        self.declare_parameter("approach_position", [0.45, 0.20, 0.42])
        self.declare_parameter("approach_orientation", [1.0, 0.0, 0.0, 0.0])
        self.declare_parameter("enable_motion", False)
        self.enable_motion = self.get_parameter("enable_motion").value
        self.scene_callback_group = MutuallyExclusiveCallbackGroup()
        self.scene_service = self.create_service(
            Trigger, "setup_pick_scene", self.setup_scene_callback,
            callback_group=self.scene_callback_group
        )

        # Configure the destination on the opposite side of the obstacle.
        self.declare_parameter("place_position", [0.45, -0.20, 0.42])  # TODO: Actual [x, y, z] coordinates.
        self.declare_parameter("place_position_configured", True)

        self.place_position = self.get_parameter("place_position").value
        self.place_position_configured = self.get_parameter("place_position_configured").value

    # BEGIN_CITATION [1j]
    def make_scene_box(self, name, position, size, operation=CollisionObject.ADD):
        """Create a collision box expressed in the robot base frame."""
        collision_object = CollisionObject()
        collision_object.id = name
        collision_object.header.frame_id = "base"
        collision_object.operation = operation
        if operation == CollisionObject.ADD:
            primitive = SolidPrimitive()
            primitive.type = SolidPrimitive.BOX
            primitive.dimensions = list(size)
            pose = Pose()
            pose.position.x, pose.position.y, pose.position.z = position
            pose.orientation.w = 1.0
            collision_object.primitives = [primitive]
            collision_object.primitive_poses = [pose]
        return collision_object

    async def apply_scene(self, scene):
        """Apply a scene diff and report whether MoveIt accepted it."""
        if not self.planning_scene_client.service_is_ready():
            self.get_logger().error("MoveIt planning scene service is unavailable.")
            return False
        request = ApplyPlanningScene.Request()
        request.scene = scene
        result = await self.planning_scene_client.call_async(request)
        return result is not None and result.success

    async def setup_scene(self):
        """Install the table, obstacle, and initial movable object in MoveIt."""
        scene = PlanningScene()
        scene.is_diff = True
        for name, prefix in [
            ("pick_table", "table"),
            ("pick_obstacle", "obstacle"),
            (self.object_id, "object"),
        ]:
            position = self.get_parameter(prefix + "_position").value
            size = (self.object_size if prefix == "object"
                    else self.get_parameter(prefix + "_size").value)
            if len(position) != 3 or len(size) != 3 or any(x <= 0 for x in size):
                self.get_logger().error("Invalid dimensions or position for " + name)
                return False
            scene.world.collision_objects.append(
                self.make_scene_box(name, position, size)
            )
        success = await self.apply_scene(scene)
        if success:
            self.get_logger().info("Configured table, obstacle, and pickup object.")
        return success

    async def setup_scene_callback(self, request, response):
        """Configure the scene without commanding any robot motion."""
        response.success = await self.setup_scene()
        response.message = ("Scene configured" if response.success
                            else "Scene configuration failed")
        return response

    async def remove_world_pick_object(self):
        """Remove the object before fingers enter its occupied volume."""
        scene = PlanningScene()
        scene.is_diff = True
        scene.world.collision_objects.append(
            self.make_scene_box(self.object_id, [0, 0, 0], [1, 1, 1],
                                CollisionObject.REMOVE)
        )
        return await self.apply_scene(scene)

    # END_CITATION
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

    async def tcp_pose(self):
        """Read the actual end-effector transform; never assume a commanded pose was reached."""
        for _ in range(30):
            try:
                tr = self.tf_buffer.lookup_transform("base", self.end_effector_link, Time())
                return tr.transform
            except Exception:
                await asyncio.sleep(0.1)
        raise RuntimeError("Cannot read base -> TCP transform")

    async def object_counts(self):
        """Return the current world and attached pick_object entries from MoveIt."""
        if not self.scene_read_client.service_is_ready():
            raise RuntimeError("/get_planning_scene unavailable")
        req = GetPlanningScene.Request()
        req.components.components = (PlanningSceneComponents.WORLD_OBJECT_GEOMETRY |
                                     PlanningSceneComponents.ROBOT_STATE_ATTACHED_OBJECTS)
        scene = (await self.scene_read_client.call_async(req)).scene
        world = [x for x in scene.world.collision_objects if x.id == self.object_id]
        attached = [x for x in scene.robot_state.attached_collision_objects
                    if x.object.id == self.object_id]
        return world, attached

    async def require_scene(self, expected_world, expected_attached):
        world, attached = await self.object_counts()
        if len(world) != expected_world or len(attached) != expected_attached:
            raise RuntimeError("Object state unexpected: world=%s attached=%s" %
                               (len(world), len(attached)))
        if attached and attached[0].link_name != self.end_effector_link:
            raise RuntimeError("Object attached to unexpected link")
        return world, attached

    async def execute_cartesian_z(self, target_z, require_attached=None):
        """Move vertically from measured TCP pose with collision checking."""
        if require_attached is not None:
            await self.require_scene(0 if require_attached else 1,
                                     1 if require_attached else 0)
        tr = await self.tcp_pose()
        p = tr.translation
        q = tr.rotation
        if abs(q.x) < 0.97 or abs(q.w) > 0.15:
            raise RuntimeError("Refusing vertical move: gripper not downward")
        if not self.cartesian_client.service_is_ready() or not self.trajectory_client.server_is_ready():
            raise RuntimeError("Cartesian planning/execution unavailable")
        joints = self.robot_state.get_joint_config()
        if joints is None:
            raise RuntimeError("No joint states")
        waypoint = Pose()
        waypoint.position.x, waypoint.position.y, waypoint.position.z = p.x, p.y, target_z
        waypoint.orientation = q
        req = GetCartesianPath.Request()
        req.header.frame_id = "base"
        req.group_name = "fer_arm"
        req.link_name = self.end_effector_link
        req.start_state.joint_state = joints
        req.waypoints = [waypoint]
        req.max_step = 0.01
        req.jump_threshold = 0.0
        req.avoid_collisions = True
        if hasattr(req, "max_velocity_scaling_factor"):
            req.max_velocity_scaling_factor = 0.10
        if hasattr(req, "max_acceleration_scaling_factor"):
            req.max_acceleration_scaling_factor = 0.10
        result = await self.cartesian_client.call_async(req)
        if (result is None or result.error_code.val != MoveItErrorCodes.SUCCESS
                or result.fraction < 0.999
                or len(result.solution.joint_trajectory.points) < 2):
            raise RuntimeError("Incomplete Cartesian path to z=%.3f" % target_z)
        goal = ExecuteTrajectory.Goal()
        goal.trajectory = result.solution
        handle = await self.trajectory_client.send_goal_async(goal)
        if not handle.accepted:
            raise RuntimeError("Cartesian trajectory rejected")
        outcome = await handle.get_result_async()
        if (outcome.status != GoalStatus.STATUS_SUCCEEDED or
                outcome.result.error_code.val != MoveItErrorCodes.SUCCESS):
            raise RuntimeError("Cartesian execution failed")
        final = await self.tcp_pose()
        if abs(final.translation.z - target_z) > 0.025:
            raise RuntimeError("Cartesian execution reported success but TCP z differs")
        self.get_logger().info("Verified Cartesian TCP z=%.3f" % final.translation.z)

    async def move_group_target(self, target, keep_downward):
        """Collision-aware MoveGroup step, with explicit valid orientation quaternion."""
        if not self.move_group_client.server_is_ready():
            raise RuntimeError("/move_action unavailable")
        goal = MoveGroup.Goal()
        goal.request.group_name = "fer_arm"
        goal.request.start_state.is_diff = True
        goal.request.allowed_planning_time = 15.0
        goal.request.num_planning_attempts = 5
        goal.request.max_velocity_scaling_factor = 0.10
        goal.request.max_acceleration_scaling_factor = 0.10
        goal.planning_options.plan_only = False
        goal.planning_options.replan = False
        sphere = SolidPrimitive()
        sphere.type = SolidPrimitive.SPHERE
        sphere.dimensions = [0.01]
        region_pose = Pose()
        region_pose.position.x, region_pose.position.y, region_pose.position.z = target
        region_pose.orientation.w = 1.0
        pc = PositionConstraint()
        pc.header.frame_id = "base"
        pc.link_name = self.end_effector_link
        pc.constraint_region = BoundingVolume(primitives=[sphere], primitive_poses=[region_pose])
        pc.weight = 1.0
        c = Constraints(position_constraints=[pc])
        if keep_downward:
            oc = OrientationConstraint()
            oc.header.frame_id = "base"
            oc.link_name = self.end_effector_link
            oc.orientation.x = 1.0
            oc.orientation.y = 0.0
            oc.orientation.z = 0.0
            oc.orientation.w = 0.0  # Important: quaternion w defaults to 1.0 otherwise!
            oc.absolute_x_axis_tolerance = 0.03
            oc.absolute_y_axis_tolerance = 0.03
            oc.absolute_z_axis_tolerance = 0.03
            oc.weight = 1.0
            c.orientation_constraints.append(oc)
        goal.request.goal_constraints = [c]
        handle = await self.move_group_client.send_goal_async(goal)
        if not handle.accepted:
            raise RuntimeError("MoveGroup goal rejected")
        outcome = await handle.get_result_async()
        if (outcome.status != GoalStatus.STATUS_SUCCEEDED or
                outcome.result.error_code.val != MoveItErrorCodes.SUCCESS):
            raise RuntimeError("MoveGroup failed at %r" % (target,))
        pose = await self.tcp_pose()
        error = math.sqrt((pose.translation.x - target[0])**2 +
                          (pose.translation.y - target[1])**2 +
                          (pose.translation.z - target[2])**2)
        if error > 0.035:
            raise RuntimeError("MoveGroup reported success but TCP missed target: %.3fm" % error)
        if keep_downward and (abs(pose.rotation.x) < 0.97 or abs(pose.rotation.w) > 0.15):
            raise RuntimeError("MoveGroup reported success but orientation not downward")
        self.get_logger().info("Verified TCP at (%.3f, %.3f, %.3f)" %
                               (pose.translation.x, pose.translation.y, pose.translation.z))

    async def attach_object(self):
        """Move existing world object to TCP attachment, preserving its exact pose."""
        await self.require_scene(1, 0)
        pose = await self.tcp_pose()
        if not (0.40 < pose.translation.x < 0.50 and
                0.15 < pose.translation.y < 0.25 and
                0.075 < pose.translation.z < 0.11):
            raise RuntimeError("Not at expected grasp pose: refusing attachment")
        ao = AttachedCollisionObject()
        ao.link_name = self.end_effector_link
        ao.object.id = self.object_id
        ao.object.operation = CollisionObject.ADD
        ao.touch_links = list(set(self.object_touch_links + [self.end_effector_link]))
        scene = PlanningScene()
        scene.is_diff = True
        scene.robot_state.is_diff = True
        scene.robot_state.attached_collision_objects.append(ao)
        accepted = await self.apply_scene(scene)
        # Verify actual scene rather than trusting ApplyPlanningScene alone.
        await self.require_scene(0, 1)
        if not accepted:
            self.get_logger().warning("Scene update response false, but attachment verified")

    async def detach_object(self):
        """Detach at current placement; MoveIt transfers object to world at actual pose."""
        await self.require_scene(0, 1)
        tr = await self.tcp_pose()
        if not (0.39 < tr.translation.x < 0.50 and
                -0.26 < tr.translation.y < -0.14 and
                0.08 < tr.translation.z < 0.13):
            raise RuntimeError("Refusing detach: TCP not at placement height")
        if abs(tr.rotation.x) < 0.97 or abs(tr.rotation.w) > 0.15:
            raise RuntimeError("Refusing detach: TCP not downward")
        ao = AttachedCollisionObject()
        ao.link_name = self.end_effector_link
        ao.object.id = self.object_id
        ao.object.operation = CollisionObject.REMOVE
        scene = PlanningScene()
        scene.is_diff = True
        scene.robot_state.is_diff = True
        scene.robot_state.attached_collision_objects.append(ao)
        await self.apply_scene(scene)
        world, _ = await self.require_scene(1, 0)
        p = world[0].pose.position
        if not (0.39 < p.x < 0.51 and -0.26 < p.y < -0.14 and
                0.01 <= p.z <= 0.09):
            raise RuntimeError("Released world object at unexpected pose")
        self.get_logger().info("Released world object at %.3f %.3f %.3f" %
                               (p.x, p.y, p.z))

    async def pick_callback(self, request, response):
        """Run verified mock-demo sequence; abort safely on any failed stage."""
        if not self.enable_motion:
            response.success = False
            response.message = "Motion disabled (default). Set enable_motion:=true in MOCK DEMO ONLY."
            return response
        if not self.place_position_configured:
            response.success = False
            response.message = "Destination not configured"
            return response
        stage = "initializing"
        try:
            # Refuse to overwrite a previously placed/attached object.
            await self.require_scene(1, 0)  # The object must already exist from /setup_pick_scene.
            pose = await self.tcp_pose()
            if pose.translation.z < 0.30:
                raise RuntimeError("Start robot at safe elevated/home pose; reset mock demo first")
            approach = list(self.get_parameter("approach_position").value)
            place = list(self.place_position)
            if len(approach) != 3 or len(place) != 3:
                raise RuntimeError("Invalid approach/place coordinates")
            if not (0.39 < place[0] < 0.52 and -0.26 < place[1] < -0.14
                    and 0.38 < place[2] < 0.48):
                raise RuntimeError("Placement target outside verified mock-demo region")
            stage = "approach"
            await self.move_group_target(approach, keep_downward=True)
            stage = "open gripper"
            if not await self.open_gripper():
                raise RuntimeError("Gripper opening failed")
            # The world object remains in scene. Collision-check approach to grasp.
            stage = "descent to grasp"
            await self.execute_cartesian_z(0.09, require_attached=False)
            stage = "close gripper"
            if not await self.close_gripper():
                raise RuntimeError("Gripper closing failed")
            stage = "attach object"
            await self.attach_object()
            stage = "initial lift"
            await self.execute_cartesian_z(0.15, require_attached=True)
            stage = "raise clear of obstacle"
            await self.move_group_target([approach[0], approach[1], 0.42], keep_downward=False)
            stage = "transport"
            await self.move_group_target(place, keep_downward=False)
            stage = "restore downward orientation"
            # At current measured position to avoid unnecessary horizontal motion.
            measured = await self.tcp_pose()
            await self.move_group_target([measured.translation.x,
                                          measured.translation.y,
                                          measured.translation.z], keep_downward=True)
            stage = "placement descent"
            await self.execute_cartesian_z(0.10, require_attached=True)
            stage = "detach at actual placement"
            await self.detach_object()
            stage = "open gripper to release"
            if not await self.open_gripper():
                raise RuntimeError("Gripper release failed")
            response.success = True
            response.message = "Mock-demo pick-and-place completed; object is in world scene."
        except Exception as exc:
            self.get_logger().error("Pick aborted at %s: %s" % (stage, exc))
            response.success = False
            response.message = "Stopped at %s: %s" % (stage, exc)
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
