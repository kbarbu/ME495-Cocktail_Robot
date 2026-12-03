"""
Coordinate a pick-and-place task using the Franka robot.

The node builds on the group's motion planning interface:
    MotionPlanner: pose planning/execution and Cartesian paths
    PlanningScene: table, obstacle and the attached object
    RobotState:    current joint configuration, end-effector pose and IK

A call to /pick runs these steps:
    1. Move the arm directly above the object.
    2. Open the gripper.
    3. Move straight down until the object is between the fingers.
    4. Close the gripper.
    5. Lift the object slightly off the table.
    6. Attach a box (the size of the object) to the end-effector.
    7. Move the object to the other side of the obstacle.
    8. Release the object and detach the box.

ROS Interfaces:
    Services:
        pick (std_srvs/srv/Trigger):
            Starts the pick-and-place task.

    Actions:
        gripper_action (control_msgs/action/GripperCommand):
            Commands the Franka gripper to open and close.

    Configuration parameters:
        gripper_action (str): ROS action name for the gripper controller.
        require_gripper (bool): Fail if the gripper server is missing
            (set true on the real robot). When false the gripper steps are
            skipped with a warning, so the arm motion can still be
            demonstrated without a gripper controller.
        open_width (float): Desired gripper opening in meters.
        closed_width (float): Desired gripper closing width in meters.
        lower_distance (float): Distance to lower the gripper in meters.
        lift_distance (float): Distance to lift the object in meters.
        end_effector_link (str): Robot link used for Cartesian movements.
        grasp_orientation (float[4]): Gripper orientation [x, y, z, w]
            (default points the gripper straight down).
        object_id (str): Collision object name for the grasped object.
        object_position (float[3]): Object center [x, y, z] in the base frame.
        object_size (float[3]): Object [x, y, z] dimensions in meters.
        object_offset (float[3]): Object center relative to the TCP when grasped.
        object_touch_links (str[]): Links allowed to touch the attached object.
        table_position / table_size (float[3]): Table box in the base frame.
        obstacle_position / obstacle_size (float[3]): Obstacle box.
        place_position (float[3]): End-effector position for releasing the
            object, on the other side of the obstacle.

"""

from copy import deepcopy

from action_msgs.msg import GoalStatus
from control_msgs.action import GripperCommand
from geometry_msgs.msg import PoseStamped
from motion.MotionPlanner import MotionPlanner
from motion.PlanningScene import PlanningScene
from motion.RobotState import RobotState
from moveit_msgs.msg import MoveItErrorCodes
import rclpy
from rclpy.action import ActionClient
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.task import Future
from std_srvs.srv import Trigger

import numpy as np


class PickNode(Node):
    """Coordinate the pick-and-place sequence using the group's code."""

    def __init__(self):
        """Initialize the pick-and-place ROS node and its components."""
        super().__init__('pick_node')

        # All three components share this node.
        self.planner = MotionPlanner(self)
        self.robot_state = RobotState(self)
        self.scene = PlanningScene(self)

        # Gripper action client.
        self.declare_parameter('gripper_action', '/fer_gripper/gripper_action')
        self.declare_parameter('require_gripper', False)
        self.declare_parameter('open_width', 0.06)
        self.declare_parameter('closed_width', 0.049)

        self.gripper_action_name = self.get_parameter('gripper_action').value
        self.require_gripper = self.get_parameter('require_gripper').value
        self.open_width = self.get_parameter('open_width').value
        self.closed_width = self.get_parameter('closed_width').value
        self.franka_hand_controller = ActionClient(self, GripperCommand, self.gripper_action_name)

        # Vertical movement and grasp orientation.
        self.declare_parameter('lower_distance', 0.10) # TODO: UPDATE
        self.declare_parameter('lift_distance', 0.03) # TODO: UPDATE
        self.declare_parameter('end_effector_link', 'fer_hand_tcp')
        # Rotating the hand 180 degrees about x makes the fingers point down.
        self.declare_parameter('grasp_orientation', [0.0, 
                                                     0.0, 
                                                     np.sin(np.pi / 4.0), 
                                                     np.cos(np.pi / 4.0)])

        self.lower_distance = self.get_parameter('lower_distance').value
        self.lift_distance = self.get_parameter('lift_distance').value
        self.end_effector_link = self.get_parameter('end_effector_link').value
        self.grasp_orientation = self.get_parameter('grasp_orientation').value

        # The object to move. All positions are in the "base" frame (x points
        # away from the robot). By default the obstacle is a wall in front of
        # the robot, the object sits beyond it, and the destination is on the
        # robot's side of the wall, near the hand's home position. The arm
        # therefore has to reach over the wall and carry the object back over it.
        self.declare_parameter('bottle_id', 'pick_bottle') # TODO: double check pick_bottle / pick_object
        self.declare_parameter('bottle_position', [0.477, -0.2, 0.1]) # from vision
        self.declare_parameter('bottle_size', [0.0508, 0.0508, 0.0508])
        self.declare_parameter('bottle_offset', [0.0, 0.0, 0.0])
        self.declare_parameter(
            'bottle_touch_links', ['fer_hand', 'fer_leftfinger', 'fer_rightfinger'])

        self.bottle_id = self.get_parameter('bottle_id').value
        self.bottle_position = self.get_parameter('bottle_position').value
        self.bottle_size = self.get_parameter('bottle_size').value
        self.bottle_offset = self.get_parameter('bottle_offset').value
        self.bottle_touch_links = self.get_parameter('bottle_touch_links').value

        self.declare_parameter('cup_id', 'cup_object')
        self.declare_parameter('cup_position', [0.477, 0.0, 0.1]) # from vision
        self.declare_parameter('cup_size', [0.0508, 0.0508, 0.0508])
        self.declare_parameter('cup_offset', [0.0, 0.0, 0.0])
        self.declare_parameter(
            'cup_touch_links', ['fer_hand', 'fer_leftfinger', 'fer_rightfinger'])

        self.cup_id = self.get_parameter('cup_id').value
        self.cup_position = self.get_parameter('cup_position').value
        self.cup_size = self.get_parameter('cup_size').value
        self.cup_offset = self.get_parameter('cup_offset').value
        self.cup_touch_links = self.get_parameter('cup_touch_links').value

        # Static parts of the planning scene.
        self.declare_parameter('table_position', [0.45, 0.0, -0.035])
        self.declare_parameter('table_size', [1.2, 1.2, 0.05])

        self.table_position = self.get_parameter('table_position').value
        self.table_size = self.get_parameter('table_size').value

        self.object_attached = False # planning scene

        # Publish the scene as soon as move_group is listening, so it shows up
        # in RViz before the first /pick. The scene is also re-published at the
        # start of every pick.
        self.scene_timer = self.create_timer(1.0, self.load_scene_once)

        # /pick awaits many other callbacks (actions, services, timers). It has
        # its own callback group so that it never blocks the callbacks it is
        # waiting for, which all live in the node's default group.
        self.pick_group = MutuallyExclusiveCallbackGroup()
        self.bottle_set_service = self.create_service(Trigger, 'bottle_set', self.bottle_set_callback,
                                                callback_group=self.pick_group)
        self.pick_bottle_service = self.create_service(Trigger, 'pick_bottle', self.pick_bottle_callback,
                                                callback_group=self.pick_group)
        self.pour_set_service = self.create_service(Trigger, 'pour_set', self.pour_set_callback,
                                                callback_group=self.pick_group)
        self.pour_service = self.create_service(Trigger, 'pour', self.pour_callback,
                                                callback_group=self.pick_group)
        self.place_bottle_service = self.create_service(Trigger, 'place_bottle', self.place_bottle_callback,
                                                callback_group=self.pick_group)


    # ------------------------------------------------------------------
    # Small helpers
    # ------------------------------------------------------------------
    async def sleep(self, seconds):
        """Wait without blocking the executor thread."""
        future = Future()

        def done():
            if not future.done():
                future.set_result(None)

        timer = self.create_timer(seconds, done)
        await future
        self.destroy_timer(timer)

    async def wait_until(self, predicate, timeout, period=0.1):
        """
        Poll predicate() until it is true.

        Returns
        -------
            bool: False if the timeout expires first.

        """
        waited = 0.0
        while not predicate():
            if waited >= timeout:
                return False
            await self.sleep(period)
            waited += period
        return True

    def make_pose(self, position, orientation=None):
        """Create a PoseStamped in the base frame."""
        pose = PoseStamped()
        pose.header.frame_id = 'base'
        pose.pose.position.x = float(position[0])
        pose.pose.position.y = float(position[1])
        pose.pose.position.z = float(position[2])
        x, y, z, w = orientation if orientation is not None else self.grasp_orientation
        pose.pose.orientation.x = float(x)
        pose.pose.orientation.y = float(y)
        pose.pose.orientation.z = float(z)
        pose.pose.orientation.w = float(w)
        return pose

    @staticmethod
    def succeeded(result):
        """Check whether an action result reports success."""
        return (result.status == GoalStatus.STATUS_SUCCEEDED
                and result.result.error_code.val == MoveItErrorCodes.SUCCESS)

    # ------------------------------------------------------------------
    # Planning scene
    # ------------------------------------------------------------------
    def scene_objects(self):
        """Return static objects in PlanningScene.load format."""
        return [
            {'name': 'table', 'position': list(self.table_position),
                'size': list(self.table_size)},
        ]

    def load_scene_once(self):
        """Publish the table and obstacle once move_group is listening."""
        if self.scene.ps.get_subscription_count() == 0:
            return
        self.scene.load(self.scene_objects())
        self.scene_timer.cancel()
        self.get_logger().info('Planning scene loaded.')

    async def reset_scene(self):
        """Clear anything left from an earlier run and publish the static scene."""
        await self.wait_until(lambda: self.scene.ps.get_subscription_count() > 0, 5.0)

        if self.object_attached:
            self.scene.detach(self.object_id, link=self.end_effector_link)
            self.object_attached = False
        self.scene.remove_box(self.object_id)
        self.scene.load(self.scene_objects())
        await self.sleep(0.5)

    async def attach_object(self):
        """
        Attach a box the size of the object to the end-effector.

        Returns
        -------
            bool: True once the box has been added and attached.

        """
        ee_pose = self.robot_state.get_ee_location()
        if ee_pose is None:
            self.get_logger().error('End-effector pose is unavailable.')
            return False

        center = [ee_pose.position.x + self.object_offset[0],
                  ee_pose.position.y + self.object_offset[1],
                  ee_pose.position.z + self.object_offset[2]]

        # The box must exist in the scene before it can be attached.
        self.scene.add_box(self.object_id, center, list(self.object_size))
        await self.sleep(0.5)
        self.scene.attach(self.object_id, link=self.end_effector_link,
                          touch_links=list(self.object_touch_links))
        self.object_attached = True
        await self.sleep(0.5)

        self.get_logger().info('Object attached to the end-effector.')
        return True

    async def detach_object(self):
        """
        Detach the box from the end-effector and remove it from the scene.

        The box only stands in for the object while it is carried, so it is
        removed after detaching; otherwise it would overlap the open fingers.

        Returns
        -------
            bool: True once the box has been detached.

        """
        self.scene.detach(self.object_id, link=self.end_effector_link)
        self.object_attached = False
        await self.sleep(0.5)
        self.scene.remove_box(self.object_id)
        await self.sleep(0.5)

        self.get_logger().info('Object detached from the end-effector.')
        return True

    # ------------------------------------------------------------------
    # Gripper
    # ------------------------------------------------------------------
    async def send_gripper_goal(self, position, max_effort, name):
        """
        Send a gripper command and wait for the result.

        Returns
        -------
            bool: True if the gripper reached the goal or stalled on the object.

        """
        if not await self.wait_until(self.franka_hand_controller.server_is_ready, 2.0):
            if self.require_gripper:
                self.get_logger().error('Gripper action server unavailable.')
                return False
            self.get_logger().warn(f"Gripper action server unavailable; skipping '{name}'.")
            return True

        goal = GripperCommand.Goal()
        goal.command.position = position
        goal.command.max_effort = max_effort

        goal_handle = await self.franka_hand_controller.send_goal_async(goal)

        if not goal_handle.accepted:
            self.get_logger().error(f"Gripper '{name}' request rejected.")
            return False

        result = await goal_handle.get_result_async()
        self.get_logger().info(
            f"Gripper '{name}': status={result.status}, "
            f'reached_goal={result.result.reached_goal}, stalled={result.result.stalled}, '
            f'position={result.result.position:.4f}, effort={result.result.effort:.2f}')

        if (result.status == GoalStatus.STATUS_SUCCEEDED
                and (result.result.reached_goal or result.result.stalled)):
            self.get_logger().info(f"Gripper '{name}' completed.")
            return True
        self.get_logger().error(f"Gripper '{name}' failed.")
        return False

    async def open_gripper(self):
        """
        Open the gripper.

        Returns
        -------
            bool: True if the gripper reaches its requested opening.

        """
        return await self.send_gripper_goal(self.open_width / 2.0, 0.0, 'open')

    async def close_gripper(self):
        """
        Close the gripper around the object.

        Returns
        -------
            bool: True if the gripper action reports success.

        """
        return await self.send_gripper_goal(self.closed_width / 2.0, 20.0, 'close')

    # ------------------------------------------------------------------
    # Arm motion
    # ------------------------------------------------------------------
    async def check_reachable(self, pose, label):
        """
        Log a warning if IK cannot find a collision-free solution for pose.

        This is only advisory: the planner makes the final decision.

        """
        try:
            solution = await self.robot_state.inverse_kin(pose=pose.pose)
        except RuntimeError as err:
            self.get_logger().warn(f'Could not check reachability of the {label}: {err}')
            return
        if solution is None:
            self.get_logger().warn(f'IK found no collision-free solution for the {label}.')

    async def move_to_pose(self, pose, label):
        """
        Plan and execute a collision-aware move to pose.

        Args
        ----
            pose (PoseStamped): goal pose of the end-effector.
            label (str): description used in log messages.

        Returns
        -------
            bool: True if the robot reaches the pose.

        """
        current_joints = self.robot_state.get_joint_config()
        if current_joints is None:
            self.get_logger().error('Current joint configuration is unavailable.')
            return False

        goal_handle = await self.planner.plan_pose(current_joints, pose, execute_later=False)

        if not goal_handle.accepted:
            self.get_logger().error(f'Move to the {label} was rejected.')
            return False

        result = await goal_handle.get_result_async()

        if self.succeeded(result):
            self.get_logger().info(f'Moved to the {label}.')
            await self.sleep(0.3)  # let joint states and tf catch up
            return True
        self.get_logger().error(
            f'Move to the {label} failed (MoveIt error code {result.result.error_code.val}).')
        return False

    async def move_vertical(self, dz):
        """
        Move the end-effector straight up or down.

        Args
        ----
            dz (float): displacement in meters (negative moves down).

        Returns
        -------
            bool: True if the full movement completes successfully.

        """
        current_pose = self.robot_state.get_ee_location()
        current_joints = self.robot_state.get_joint_config()
        if current_pose is None or current_joints is None:
            self.get_logger().error('Current robot state is unavailable.')
            return False

        target = deepcopy(current_pose)
        target.position.z += dz

        # Straight-line path that keeps the current orientation.
        plan = await self.planner.plan_cartesian([target], current_joints, execute_later=True)

        if plan.error_code.val != MoveItErrorCodes.SUCCESS or plan.fraction < 0.999:
            self.get_logger().error(
                f'Could not plan the complete vertical path (fraction {plan.fraction:.2f}).')
            return False

        goal_handle = await self.planner.execute_plan(plan)

        if not goal_handle.accepted:
            self.get_logger().error('Vertical movement was rejected.')
            return False

        result = await goal_handle.get_result_async()

        if self.succeeded(result):
            self.get_logger().info('Vertical movement completed successfully.')
            await self.sleep(0.3)
            return True
        self.get_logger().error('Vertical movement failed.')
        return False

    # ------------------------------------------------------------------
    # The task
    # ------------------------------------------------------------------
    async def run_pick_and_place(self):
        """
        Run the eight pick-and-place steps.

        Returns
        -------
            tuple[bool, str]: success flag and a message for the service response.

        """
        log = self.get_logger()

        # Make sure everything we depend on is up (move_group and the joint
        # states may still be starting when the launch file has just begun).
        if not await self.wait_until(
                lambda: self.robot_state.get_joint_config() is not None, 10.0):
            return False, 'No joint states received.'

        moveit_ready = (lambda: self.planner._client.server_is_ready()
                        and self.planner._cli_traj.server_is_ready()
                        and self.planner.cart.service_is_ready())
        if not await self.wait_until(moveit_ready, 10.0):
            return False, 'MoveIt (move_group) is not available.'

        await self.reset_scene()

        # Pose directly above the object; lowering by lower_distance puts the
        # fingertips at the object's center height.
        grasp_height = self.object_position[2] + 0.02
        above_object = self.make_pose([self.object_position[0],
                                       self.object_position[1],
                                       grasp_height + self.lower_distance])
        place_pose = self.make_pose(self.place_position)

        await self.check_reachable(above_object, 'pose above the object')
        await self.check_reachable(place_pose, 'place pose')

        log.info('Step 1/8: moving above the object.')
        if not await self.move_to_pose(above_object, 'pose above the object'):
            return False, 'Failed to move above the object.'

        log.info('Step 2/8: opening the gripper.')
        if not await self.open_gripper():
            return False, 'Gripper opening failed.'

        log.info('Step 3/8: lowering the gripper.')
        if not await self.move_vertical(-self.lower_distance):
            return False, 'Failed to lower the gripper.'

        log.info('Step 4/8: closing the gripper.')
        if not await self.close_gripper():
            return False, 'Failed to close the gripper.'

        log.info('Step 5/8: lifting the object.')
        if not await self.move_vertical(self.lift_distance):
            return False, 'Failed to lift the object.'

        log.info('Step 6/8: attaching the object.')
        if not await self.attach_object():
            return False, 'Failed to attach the object.'

        log.info('Step 7/8: moving the object past the obstacle.')

        # Raise the carried object above the wall before crossing it.
        wall_top = self.obstacle_position[2] + self.obstacle_size[2] / 2.0
        clearance_height = wall_top + self.object_size[2] / 2.0 + 0.10

        current_pose = self.robot_state.get_ee_location()
        if current_pose is None:
            return False, 'Could not determine the current end-effector pose.'

        # First move vertically above the wall.
        lift_over_wall = clearance_height - current_pose.position.z
        if lift_over_wall > 0.0:
            if not await self.move_vertical(lift_over_wall):
                return False, 'Failed to lift the object above the obstacle.'

        # Carry the object across while maintaining wall clearance.
        crossing_pose = self.make_pose([
            self.place_position[0],
            self.place_position[1],
            clearance_height,
        ])

        if not await self.move_to_pose(crossing_pose, 'pose above the destination'):
            return False, 'Failed to carry the object over the obstacle.'

        # Lower toward the specified placement pose.
        if not await self.move_to_pose(place_pose, 'place pose'):
            return False, 'Failed to move the object to the destination.'

        log.info('Step 8/8: releasing the object.')

        log.info('Step 8/8: releasing the object.')
        if not await self.open_gripper():
            return False, 'Failed to release the object.'
        if not await self.detach_object():
            return False, 'Failed to detach the object.'

        return True, 'Pick-and-place task completed successfully.'

    async def pick_callback(self, request, response):
        """
        Handle a request to perform the pick-and-place task.

        Args
        ----
            request (Trigger.Request): Incoming request to start the task.
            response (Trigger.Response): Response to populate with the result.

        Returns
        -------
            Trigger.Response: Indicates whether the requested operations succeeded.

        """
        try:
            success, message = await self.run_pick_and_place()
        except Exception as err:  # report the problem rather than leave the caller hanging
            self.get_logger().error(f'Pick-and-place raised an exception: {err!r}')
            success, message = False, f'Unexpected error: {err}'

        if success:
            self.get_logger().info(message)
        else:
            self.get_logger().error(message)

        response.success = success
        response.message = message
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


if __name__ == '__main__':
    main()
