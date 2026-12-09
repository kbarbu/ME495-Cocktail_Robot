"""
Coordinate a pick-and-place task using the Franka robot.

The node builds on the group's motion planning interface:
    MotionPlanner: pose planning/execution and Cartesian paths
    PlanningScene: table, obstacle and the attached object
    RobotState:    current joint configuration, end-effector pose and IK

    log.info('Step 1: opening the gripper.')
    log.info('Step 2: moving in front of bottle.')
    log.info('Step 3: moving to bottle block.')
    log.info('Step 4: closing the gripper.')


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
        bottle_id (str): Collision object name for the grasped object.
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
from motion.detector import Detector
from motion.MotionPlanner import MotionPlanner
from motion.PlanningScene import PlanningScene
from motion.pour import Pour
from motion.RobotState import RobotState
from moveit_msgs.msg import MoveItErrorCodes
import rclpy
from rclpy.action import ActionClient
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.task import Future
from std_srvs.srv import Trigger
from franka_msgs.action import Grasp

import copy

from builtin_interfaces.msg import Duration

import numpy as np


class PourNode(Node):
    """Coordinate the pick-and-place sequence using the group's code."""

    def __init__(self):
        """Initialize the pick-and-place ROS node and its components."""
        super().__init__('pour_node')

        # All three components share this node.
        self.planner = MotionPlanner(self)
        self.robot_state = RobotState(self)
        self.scene = PlanningScene(self)
        self.pour = Pour(self)
        self.grasp_client = ActionClient(self, Grasp, '/fer_gripper/grasp')
        self.det = Detector(show=False)
        # self.positions = self.det.get_positions()
        # self.get_logger().info(f"POSITIONS: {self.positions}")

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
        self.declare_parameter('lift_distance', 0.1) # TODO: UPDATE
        self.declare_parameter('backup_vertical_distance', 0.2) # TODO: UPDATE
        self.declare_parameter('backup_horizontal_distance', 0.14) # TODO: UPDATE
        self.declare_parameter('end_effector_link', 'fer_hand_tcp')
        # Rotating the hand to make the fingers point sideways to pick up bottle.
        self.declare_parameter('grasp_orientation', [-0.5, 
                                                      0.5,
                                                      0.5, 
                                                      0.5])

        self.lower_distance = self.get_parameter('lower_distance').value
        self.lift_distance = self.get_parameter('lift_distance').value
        self.backup_vertical_distance = self.get_parameter('backup_vertical_distance').value
        self.backup_horizontal_distance = self.get_parameter('backup_horizontal_distance').value
        self.end_effector_link = self.get_parameter('end_effector_link').value
        self.grasp_orientation = self.get_parameter('grasp_orientation').value

        # The object to move. All positions are in the "base" frame (x points
        # away from the robot). By default the obstacle is a wall in front of
        # the robot, the object sits beyond it, and the destination is on the
        # robot's side of the wall, near the hand's home position. The arm
        # therefore has to reach over the wall and carry the object back over it.
        # this (bottle_id) is actually box attached to bottle
        self.declare_parameter('bottle1_id', 'bottle1') # TODO: double check pick_bottle / pick_object
        self.declare_parameter('bottle2_id', 'bottle2')
        self.declare_parameter('bottle3_id', 'bottle3')
        self.declare_parameter('bottle4_id', 'bottle4')

        # self.declare_parameter('bottle_position', [0.477, 0.3, 0.083]) # from vision
        self.table_width = 0.01905
        self.bottle_z_pos = 0.107 + self.table_width # hardcoded z to avoid bottom overhang

        # self.bottle_z_pos = 0.113 + self.table_width # with under-gripper part

        self.declare_parameter('bottle_x_offset', 0.055)
        self.bottle_x_offset = self.get_parameter('bottle_x_offset').value
        self.declare_parameter('bottle_y_offset', 0.015)
        self.bottle_y_offset = self.get_parameter('bottle_y_offset').value
        self.declare_parameter('bottle_z_offset', 0.015)
        self.bottle_z_offset = self.get_parameter('bottle_z_offset').value

        self.declare_parameter('bottle_position', [0.477, 0.3, self.bottle_z_pos]) # from vision
        self.declare_parameter('bottle_size', [0.0508, 0.0508, 0.0508])
        self.declare_parameter('bottle_offset', [0.0, 0.0, 0.0])
        self.declare_parameter(
            'bottle_touch_links', ['fer_hand', 'fer_leftfinger', 'fer_rightfinger'])

        self.bottle1_id = self.get_parameter('bottle1_id').value
        self.bottle2_id = self.get_parameter('bottle2_id').value
        self.bottle3_id = self.get_parameter('bottle3_id').value
        self.bottle4_id = self.get_parameter('bottle4_id').value

        self.bottle_ids = [self.bottle1_id, self.bottle2_id, self.bottle3_id, self.bottle4_id]

        # # self.bottle_position = self.get_parameter('bottle_position').value
        # self.bottle_position1 = list(self.positions['Bottle_Pink']) # Bottle_1
        # self.bottle_position1[0] = self.bottle_position1[0] - self.bottle_x_offset # offset x for vision
        # self.bottle_position1[1] = self.bottle_position1[1] + self.bottle_y_offset # offset y for vision
        # self.bottle_position1[2] = self.bottle_z_pos # offset z for vision
        self.bottle_size = self.get_parameter('bottle_size').value # TODO: planning scene is not reading in size
        self.bottle_offset = self.get_parameter('bottle_offset').value
        self.bottle_touch_links = self.get_parameter('bottle_touch_links').value

        # self.bottle_position2 = list(self.positions['Bottle_Red']) # Bottle_2
        # self.bottle_position2[0] = self.bottle_position2[0] - self.bottle_x_offset # offset x for vision
        # self.bottle_position2[1] = self.bottle_position2[1] + self.bottle_y_offset # offset y for vision
        # self.bottle_position2[2] = self.bottle_z_pos  # offset z for vision

        # self.bottle_positions = [self.bottle_position1, self.bottle_position2]

        # self.get_logger().info(f"BOTTLE 1 POSITION W OFFSET: {self.bottle_position1}")


        self.declare_parameter('cup_id', 'cup_object')
        self.declare_parameter('cup_position', [0.7, 0.0, 0.09/2]) # from vision
        self.declare_parameter('cup_size', [0.09, 0.09, 0.09])
        self.declare_parameter('cup_offset', [0.0, 0.0, 0.0])
        self.declare_parameter(
            'cup_touch_links', ['fer_hand', 'fer_leftfinger', 'fer_rightfinger'])

        self.cup_id = self.get_parameter('cup_id').value
        # self.cup_position = self.get_parameter('cup_position').value
        # self.cup_position = list(self.positions['Cup'])
        self.cup_size = self.get_parameter('cup_size').value
        self.cup_offset = self.get_parameter('cup_offset').value
        self.cup_touch_links = self.get_parameter('cup_touch_links').value

        # Static parts of the planning scene.
        self.declare_parameter('table_position', [0.45, 0.0, -0.025+self.table_width])
        self.declare_parameter('table_size', [1.2, 1.2, 0.0754])

        self.table_position = self.get_parameter('table_position').value
        self.table_size = self.get_parameter('table_size').value

        self.mixer_position = [0.6745, -0.3048, self.table_width+0.03]
        self.declare_parameter('mixer_grasp_orientation', [1.0, 0.0, 0.0, 0.0])
        self.mixer_grasp_orientation = self.get_parameter('mixer_grasp_orientation').value
        

        
        self.bottle1_attached = False # planning scene
        self.bottle2_attached = False
        self.bottle3_attached = False
        self.bottle4_attached = False

        self.bottles_attached = [self.bottle1_attached, self.bottle2_attached,
                                 self.bottle3_attached, self.bottle4_attached]

        # Publish the scene as soon as move_group is listening, so it shows up
        # in RViz before the first /pick. The scene is also re-published at the
        # start of every pick.
        # self.scene_timer = self.create_timer(1.0, self.load_scene_once)

        # /pick awaits many other callbacks (actions, services, timers). It has
        # its own callback group so that it never blocks the callbacks it is
        # waiting for, which all live in the node's default group.
        self.pick_group = MutuallyExclusiveCallbackGroup()
        self.bottle_set_service = self.create_service(Trigger, 'set_bottle', self.set_bottle_callback,
                                                callback_group=self.pick_group)
        self.pick_bottle_service = self.create_service(Trigger, 'pick_bottle', self.pick_bottle_callback,
                                                callback_group=self.pick_group)
        self.pour_set_service = self.create_service(Trigger, 'set_pour', self.set_pour_callback,
                                                callback_group=self.pick_group)
        self.pour_service = self.create_service(Trigger, 'pour', self.pour_callback,
                                                callback_group=self.pick_group)
        self.place_bottle_service = self.create_service(Trigger, 'place_bottle', self.place_bottle_callback,
                                                callback_group=self.pick_group)

        self.make_drink_service = self.create_service(Trigger, 'make_drink', self.make_drink_callback,
                                                callback_group=self.pick_group)

        self.make_virgin_sunrise_service = self.create_service(Trigger, 'make_virgin_sunrise',
                                                               self.make_virgin_sunrise_callback,
                                                               callback_group=self.pick_group)
        self.make_paloma_service = self.create_service(Trigger, 'make_paloma',
                                                        self.make_paloma_callback,
                                                        callback_group=self.pick_group)
        self.make_shirley_temple_service = self.create_service(Trigger, 'make_shirley_temple',
                                                        self.make_shirley_temple_callback,
                                                        callback_group=self.pick_group)
        self.make_citrus_fizz_service = self.create_service(Trigger, 'make_citrus_fizz',
                                                        self.make_citrus_fizz_callback,
                                                        callback_group=self.pick_group)

        self.make_gray_drink_service = self.create_service(Trigger, 'make_gray_drink', self.make_gray_drink_callback,
                                        callback_group=self.pick_group)


    # ------------------------------------------------------------------
    # Small helpers
    # ------------------------------------------------------------------
    # TODO: TRY TO MAKE WORK WITHOUT SLEEP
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
    async def update_positions(self):
        self.positions = self.det.get_positions()
        self.get_logger().info(f"POSITIONS: {self.positions}")

        self.bottle_position1 = list(self.positions['Bottle_Pink'])
        # self.bottle_position1 = list(self.positions['Bottle_Gray'])
        self.bottle_position1[0] = self.bottle_position1[0] - self.bottle_x_offset # offset x for vision
        self.bottle_position1[1] = self.bottle_position1[1] + self.bottle_y_offset # offset y for vision
        self.bottle_position1[2] = self.bottle_z_pos  # offset z for vision

        self.bottle_position2 = list(self.positions['Bottle_Blue'])
        self.bottle_position2[0] = self.bottle_position2[0] - self.bottle_x_offset # offset x for vision
        self.bottle_position2[1] = self.bottle_position2[1] + self.bottle_y_offset # offset y for vision
        self.bottle_position2[2] = self.bottle_z_pos  # offset z for vision

        self.bottle_position3 = list(self.positions['Bottle_Red'])
        self.bottle_position3[0] = self.bottle_position3[0] - self.bottle_x_offset # offset x for vision
        self.bottle_position3[1] = self.bottle_position3[1] + self.bottle_y_offset # offset y for vision
        self.bottle_position3[2] = self.bottle_z_pos  # offset z for vision

        self.bottle_position4 = list(self.positions['Bottle_Yellow'])
        self.bottle_position4[0] = self.bottle_position4[0] - self.bottle_x_offset # offset x for vision
        self.bottle_position4[1] = self.bottle_position4[1] + self.bottle_y_offset # offset y for vision
        self.bottle_position4[2] = self.bottle_z_pos  # offset z for vision

        self.bottle_positions = [self.bottle_position1, self.bottle_position2,
                                 self.bottle_position3, self.bottle_position4]

        self.cup_position = list(self.positions['Cup'])

        self.get_logger().info(f"UPDATED BOTTLE 1 POSITION W OFFSET: {self.bottle_position1}")



    def scene_objects(self):
        """Return static objects in PlanningScene.load format."""
        # self.get_logger().info(f'Scene object bottle position: {self.bottle_position1}')
        return [
            {'name': 'table', 
             'type': 'box',
             'position': list(self.table_position),
             'size': list(self.table_size),},
            {'name': self.bottle_ids[0],
             'type': 'bottle',
             'position': list(self.bottle_positions[0]),
             'size': list(self.bottle_size),},
            {'name': self.bottle_ids[1],
             'type': 'bottle',
             'position': list(self.bottle_positions[1]),
             'size': list(self.bottle_size),},
            {'name': self.bottle_ids[2],
             'type': 'bottle',
             'position': list(self.bottle_positions[2]),
             'size': list(self.bottle_size),},
            {'name': self.bottle_ids[3],
             'type': 'bottle',
             'position': list(self.bottle_positions[3]),
             'size': list(self.bottle_size),},
            {'name': self.cup_id,
             'type': 'cup',
             'position': list(self.cup_position),
             'size': list(self.cup_size),},        ]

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

        for i in range(len(self.bottles_attached)):
            if self.bottles_attached[i]:
                self.scene.detach(self.bottle_ids[i], link=self.end_effector_link)
                self.bottles_attached[i] = False
            self.scene.remove_box(self.bottle_ids[i]) # remove from scene
        self.scene.load(self.scene_objects()) # load all from scene
        # await self.sleep(0.5)

    async def attach_object(self, bottle: float):
        """
        Attach a box the size of the object to the end-effector.

        Returns
        -------
            bool: True once the box has been added and attached.

        """
        # ee_pose = self.robot_state.get_ee_location()
        # if ee_pose is None:
        #     self.get_logger().error('End-effector pose is unavailable.')
        #     return False

        # center = [ee_pose.position.x + self.bottle_offset[0],
        #           ee_pose.position.y + self.bottle_offset[1],
        #           ee_pose.position.z + self.bottle_offset[2]]

        # await self.sleep(0.5)
        self.scene.attach(self.bottle_ids[bottle], 
                          link=self.end_effector_link,
                          touch_links=list(self.bottle_touch_links))
        self.bottles_attached[bottle] = True
        # await self.sleep(0.5)

        self.get_logger().info('Object attached to the end-effector.')
        return True

    async def detach_object(self, bottle):
        """
        Detach the box from the end-effector and remove it from the scene.

        The box only stands in for the object while it is carried, so it is
        removed after detaching; otherwise it would overlap the open fingers.

        Returns
        -------
            bool: True once the box has been detached.

        """
        self.scene.detach(self.bottle_ids[bottle], link=self.end_effector_link)
        self.bottles_attached[bottle] = False
        # await self.sleep(0.5)
        # self.scene.remove_box(self.bottle_id)
        # await self.sleep(0.5)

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

        self.get_logger().info(f"GRIPPER GOAL HANDLE: {goal_handle}")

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

    async def grasp(self, force: float=70.0):
        goal = Grasp.Goal()
        goal.width = 0.04
        goal.speed = 0.05
        goal.force = force
        goal.epsilon.inner = 0.01
        goal.epsilon.outer = 0.01

        goal_handle = await self.grasp_client.send_goal_async(goal)
        if not goal_handle.accepted:
            return False
        result = (await goal_handle.get_result_async()).result
        if not result.success:
            self.get_logger().error(f'Grasp failed: {result.error}')
        return True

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
            self.get_logger().info(f'Could not check reachability of the {label}: {err}')
            return
        if solution is None:
            self.get_logger().info(f'IK found no collision-free solution for the {label}.')

    async def move_to_joints(self, pose, label):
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
        self.get_logger().info('Move to pose...')

        current_joints = self.robot_state.get_joint_config()
        if current_joints is None:
            self.get_logger().error('Current joint configuration is unavailable.')
            return False

        goal_handle = await self.planner.plan_joints(current_joints, pose, execute_later=False)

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

    async def move_to_pose(self, pose, label, speed: float=0.1, pouring: bool=False, parallel: bool=False):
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
        self.get_logger().info('Move to pose...')

        current_joints = self.robot_state.get_joint_config()
        if current_joints is None:
            self.get_logger().error('Current joint configuration is unavailable.')
            return False

        goal_handle = await self.planner.plan_pose(current_joints, pose, parallel, speed, pouring, execute_later=False)

        self.get_logger().info(f"Target for cartesian: {type(pose)}")
        self.get_logger().info(f"Target.pose for cartesian: {type(pose.pose)}")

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

    async def move_to_pose_cartesian(self, pose, label, speed: float=0.1):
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
        self.get_logger().info('Move to pose...')

        current_joints = self.robot_state.get_joint_config()
        if current_joints is None:
            self.get_logger().error('Current joint configuration is unavailable.')
            return False

        plan = await self.planner.plan_cartesian([pose.pose], current_joints, speed, execute_later=True)
        # goal_handle = await self.planner.plan_pose(current_joints, pose, execute_later=False)

        goal_handle = await self.planner.execute_plan(plan)

        self.get_logger().info(f"Target for cartesian: {type(pose)}")
        self.get_logger().info(f"Target.pose for cartesian: {type(pose.pose)}")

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
        plan = await self.planner.plan_cartesian([target], current_joints, speed=0.2, execute_later=True)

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
            # await self.sleep(0.3)
            return True
        self.get_logger().error('Vertical movement failed.')
        return False

    def reverse_trajectory(self, traj, current_joints=None):
        rev = copy.deepcopy(traj)
        points = rev.joint_trajectory.points

        total = points[-1].time_from_start.sec + points[-1].time_from_start.nanosec * 1e-9

        points.reverse()

        for p in points:
            t = total - (p.time_from_start.sec + p.time_from_start.nanosec * 1e-9)
            p.time_from_start = Duration(sec=int(t), nanosec=int((t - int(t)) * 1e9))
            p.velocities = [-v for v in p.velocities]

        # controller requires zero velocity/acceleration at the end (and a clean start)
        for p in (points[0], points[-1]):
            p.velocities = [0.0] * len(p.positions)
            p.accelerations = [0.0] * len(p.positions)

        if current_joints is not None:
            cur = dict(zip(current_joints.name, current_joints.position))
            names = rev.joint_trajectory.joint_names
            points[0].positions = [cur.get(n, x) for n, x in zip(names, points[0].positions)]
        return rev

    # ------------------------------------------------------------------
    # The task
    # ------------------------------------------------------------------
    async def run_bottle_set(self, bottle):
        '''bottle: bottle number for indexing'''
        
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

        offset_from_block = 0.06
        self.bottle_setup = self.make_pose([self.bottle_positions[bottle][0],
                                       self.bottle_positions[bottle][1]-offset_from_block,
                                       self.bottle_positions[bottle][2]])
        log.info(f"Bottle set position: {self.bottle_setup}")

        await self.check_reachable(self.bottle_setup, 'bottle_setup')

        # check if gripper is 
        log.info('Step 1: opening the gripper.')
        if not await self.open_gripper():
            return False, 'Gripper opening failed.'

        log.info('Step 2: moving in front of bottle.')
        if not await self.move_to_pose_cartesian(self.bottle_setup, 'pose in front of bottle', speed=0.5):
            return False, 'Failed to move in front of bottle.'

        ee_pose = self.robot_state.get_ee_location()
        log.info(f"EE pose in front of bottle: {ee_pose}")

        return True, 'Bottle setup completed successfully.'

    async def run_pick_bottle(self, bottle):
        log = self.get_logger()

        self.bottle_pick = self.make_pose([self.bottle_positions[bottle][0],
                                            self.bottle_positions[bottle][1],
                                            self.bottle_positions[bottle][2]])

        self.bottle_pick_high = self.make_pose([self.bottle_positions[bottle][0],
                                                self.bottle_positions[bottle][1],
                                                self.bottle_positions[bottle][2]+self.lift_distance])

        self.bottle_pick_back = self.make_pose([self.bottle_positions[bottle][0],
                                                self.bottle_positions[bottle][1]-self.backup_horizontal_distance,
                                                self.bottle_positions[bottle][2]+self.lift_distance])

        log.info('Step 3: moving to bottle block.')
        if not await self.move_to_pose_cartesian(self.bottle_pick, 'pose at bottle block.', speed=0.5):
            return False, 'Failed to move around bottle block.'

        log.info('Step 4: closing the gripper.')
        if not await self.grasp():
            return False, 'Failed to close the gripper.'

        log.info('Step 5: attach the bottle')
        if not await self.attach_object(bottle):
            return False, 'Failed to attach the bottle.'

        log.info('Step 6: lifting the object.')
        if not await self.move_to_pose_cartesian(self.bottle_pick_high, 'pose after bottle pick.'):
            return False, 'Failed to lift the object.'

        log.info('Step 6.5: move back after lifting object.')
        if not await self.move_to_pose_cartesian(self.bottle_pick_back, 'pose after bottle pick high.'):
            return False, 'Failed to lift the object.'
        
        return True, 'Bottle picked up successfully.'

    async def run_pour_set(self):
        log = self.get_logger()

        cup_pose = self.make_pose([self.cup_position[0],
                                   self.cup_position[1],
                                   self.cup_position[2]])
        self.pour_setup = self.pour.pour_setup(cup_pose)

        log.info(f"self.pour_setup: {self.pour_setup}")

        log.info('Step 7: setting up to pour.')

        current_joints = self.robot_state.get_joint_config()
        if current_joints is None:
            self.get_logger().error('Current joint configuration is unavailable.')
            return False

        # evaluate shortest path
        potential_paths = []
        potential_path_time = []
        num_potential_paths = 2
        for i in range(num_potential_paths):
            goal_handle = await self.planner.plan_pose(current_joints, self.pour_setup, parallel=True, speed=0.5, pouring=False, execute_later=True)
            
            log.info(f'Step 7a accepted={goal_handle.accepted}')
            if not goal_handle.accepted:
                return False, 'Step 7a rejected.'
            
            result = await goal_handle.get_result_async()
            log.info(f'Step 7a status={result.result and result.status} error_code={result.result.error_code.val}')
            if not self.succeeded(result):
                return False, f'Step 7a planning failed ({result.result.error_code.val}).'

            # self.traj = result.result.planned_trajectory

            potential_paths.append(result.result.planned_trajectory)

            path_duration = result.result.planned_trajectory.joint_trajectory.points[-1].time_from_start
            path_time = path_duration.sec + (path_duration.nanosec * 1e-9)
            potential_path_time.append(path_time)
            log.info(f'Potential path time = {potential_path_time}')

        chosen_path_idx = potential_path_time.index(min(potential_path_time))
        self.traj = potential_paths[chosen_path_idx] # this is our chosen path

        if not await self.planner.execute_trajectory(self.traj):
            return False, 'Failed to move to pouring trajectory.'

        # if not await self.move_to_pose(self.pour_setup, 'pose for pouring.', speed=0.5, parallel=True):
        #     return False, 'Failed to move to pouring pose.'

        self.pouring_joint_state = self.robot_state.get_joint_config()

        log.info(f"pouring joint state: {self.pouring_joint_state}")

        return True, 'Ready to pour.'

    async def run_pour(self, pour_time):
        log = self.get_logger()

        pour = self.pour.pour_orientation()
        log.info(f"BEFORE pour: {pour}")

        log.info('Step 8: pouring.')
        if not await self.move_to_pose(pour, 'orientation for pouring.', speed=0.7, pouring=True):
            return False, 'Failed to pour.'

        cup_pose = self.make_pose([self.cup_position[0],
                                   self.cup_position[1],
                                   self.cup_position[2]])
        pour_setup = self.pour.pour_setup(cup_pose)
        pour_setup.pose.position.y = pour_setup.pose.position.y - 0.1

        log.info(f"AFTER pour: {pour}")

        await self.sleep(pour_time) # pour for 1 second

        log.info('Step 9: stop pouring.')
        if not await self.move_to_pose_cartesian(pour_setup, 'pose for pouring.', speed=0.5):
            return False, 'Failed to move to pouring pose.'

        log.info(f"STOP pour_setup: {pour_setup}")

        return True, 'Pour complete.'

    async def run_place_bottle(self, bottle):
        log = self.get_logger()

        self.bottle_done = self.bottle_setup
        self.bottle_done.pose.position.y  = self.bottle_done.pose.position.y - self.backup_horizontal_distance
        self.bottle_done.pose.position.z = self.bottle_done.pose.position.z + self.backup_vertical_distance

        self.bottle_place_set = self.bottle_pick_high
        self.bottle_place_set.pose.position.y = self.bottle_place_set.pose.position.y - self.backup_horizontal_distance

        log.info('Step 9.1: return to pouring joint state.')
        if not await self.move_to_joints(self.pouring_joint_state, 'pose at bottle high.'):
            return False, 'Failed to return to pouring joint state.'

        log.info(f"pouring joint state: {self.pouring_joint_state}")
        log.info(f"current joint state: {self.robot_state.get_joint_config()}")

        current_joint_state = self.robot_state.get_joint_config()

        log.info('Step 9.2: reversing trajectory.')
        if not await self.planner.execute_trajectory(self.reverse_trajectory(self.traj, current_joint_state)):
            return False, 'Failed to reverse trajectory.'

        # log.info('Step 9.: before putting bottle back.')
        # if not await self.move_to_pose(self.bottle_place_set, 'pose at bottle high.', parallel=True, speed=0.3):
        #     return False, 'Failed to replace bottle high.'
        
        # log.info('Step 9.5: before putting bottle back.')
        # if not await self.move_to_pose(self.bottle_pick_high, 'pose at bottle high.', parallel=True, speed=0.3):
        #     return False, 'Failed to replace bottle high.'

        # move slightly up to avoid collision with table
        self.bottle_pick.pose.position.z = self.bottle_pick.pose.position.z + 0.003
        log.info('Step 10: putting bottle back.')
        if not await self.move_to_pose_cartesian(self.bottle_pick, 'pose at bottle block.', speed=0.3):
            return False, 'Failed to replace bottle.'

        log.info('Step 11: releasing bottle.')
        if not await self.open_gripper():
            return False, 'Failed to open gripper'
        if not await self.detach_object(bottle):
            return False, 'Failed to detach the bottle.'

        log.info('Step 12: moving back.')
        if not await self.move_to_pose_cartesian(self.bottle_setup, 'pose in front of bottle.'):
            return False, 'Failed to back up from bottle.'

        log.info('Step 13: moving up.')
        if not await self.move_to_pose_cartesian(self.bottle_done, 'pose after bottle placed.'):
            return False, 'Failed to move up.'

        return True, 'Bottle placed.'

    async def mix(self):
        log = self.get_logger()

        mixer_pose_above = self.make_pose([self.mixer_position[0],
                                     self.mixer_position[1],
                                     self.mixer_position[2]+0.3], 
                                     self.mixer_grasp_orientation)

        mixer_pose = self.make_pose(self.mixer_position, self.mixer_grasp_orientation)

        mixer_pose_above_cup = self.make_pose([self.cup_position[0],
                                   self.cup_position[1],
                                   self.cup_position[2] + 0.15],
                                   [np.sin(np.pi / 4.0), 0.0, np.sin(np.pi / 4.0), 0.0])
        
        mixer_pose_in_cup = self.make_pose([self.cup_position[0],
                                            self.cup_position[1],
                                            self.cup_position[2] - 0.05],
                                            [0.0, np.sin(np.pi / 4.0), 0.0, np.sin(np.pi / 4.0)])

        log.info('move to above mixer.')
        if not await self.move_to_pose(mixer_pose_above, 'mixer_pose_above.', speed=0.1):
            return False, 'Failed to move to above mixer pose.'

        log.info('picking up mixer.')
        if not await self.move_to_pose(mixer_pose, 'mixer_pose.', speed=0.1):
            return False, 'Failed to move to mixer pose.'

        log.info('close gripper.')
        if not await self.grasp(force=50.0):
            return False, 'Failed to close gripper'

        log.info('pick up mixer.')
        if not await self.move_vertical(self.backup_vertical_distance):
            return False, 'Failed to move up'

        log.info('pick up mixer.')
        if not await self.move_to_pose(mixer_pose_above_cup, 'mixer_pose.', speed=0.1):
            return False, 'Failed to move above cup'

        log.info('pick up mixer.')
        if not await self.move_to_pose_cartesian(mixer_pose_in_cup, 'mixer_pose.', speed=0.1):
            return False, 'Failed to move into cup'

        log.info('pick up mixer.')
        if not await self.move_to_pose_cartesian(mixer_pose_above_cup, 'mixer_pose.', speed=0.1):
            return False, 'Failed to move back above cup'
        
    async def set_bottle_callback(self, request, response):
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
            success, message = await self.run_bottle_set(0) # hardcoded first bottle
        except Exception as err:  # report the problem rather than leave the caller hanging
            self.get_logger().error(f'Bottle_set raised an exception: {err!r}')
            success, message = False, f'Unexpected error: {err}'

        if success:
            self.get_logger().info(message)
        else:
            self.get_logger().error(message)

        response.success = success
        response.message = message
        return response

    async def pick_bottle_callback(self, bottle, request, response):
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
            success, message = await self.run_pick_bottle(bottle)
        except Exception as err:  # report the problem rather than leave the caller hanging
            self.get_logger().error(f'Pick_bottle raised an exception: {err!r}')
            success, message = False, f'Unexpected error: {err}'

        if success:
            self.get_logger().info(message)
        else:
            self.get_logger().error(message)

        response.success = success
        response.message = message
        return response

    async def set_pour_callback(self, request, response):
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
            success, message = await self.run_pour_set()
        except Exception as err:  # report the problem rather than leave the caller hanging
            self.get_logger().error(f'Pour_set raised an exception: {err!r}')
            success, message = False, f'Unexpected error: {err}'

        if success:
            self.get_logger().info(message)
        else:
            self.get_logger().error(message)

        response.success = success
        response.message = message
        return response

    async def pour_callback(self, request, response):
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
            success, message = await self.run_pour()
        except Exception as err:  # report the problem rather than leave the caller hanging
            self.get_logger().error(f'Pour raised an exception: {err!r}')
            success, message = False, f'Unexpected error: {err}'

        if success:
            self.get_logger().info(message)
        else:
            self.get_logger().error(message)

        response.success = success
        response.message = message
        return response

    async def place_bottle_callback(self, bottle, request, response):
        # also think about resetting for next bottle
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
            success, message = await self.run_place_bottle(bottle)
        except Exception as err:  # report the problem rather than leave the caller hanging
            self.get_logger().error(f'Place_bottle raised an exception: {err!r}')
            success, message = False, f'Unexpected error: {err}'

        if success:
            self.get_logger().info(message)
        else:
            self.get_logger().error(message)

        response.success = success
        response.message = message
        return response

    async def pour_bottle(self, bottle, pour_time):
        procedure = [self.run_bottle_set(bottle),
                        self.run_pick_bottle(bottle),
                        self.run_pour_set(),
                        self.run_pour(pour_time),
                        self.run_place_bottle(bottle)]

    
        for callback in procedure:
            try:
                success, message = await callback
                self.get_logger().info(f"Callback: {callback}")
                if not success and callback != self.run_pour(pour_time):
                    break
            except Exception as err:  # report the problem rather than leave the caller hanging
                self.get_logger().error(f'Place_bottle raised an exception: {err!r}')
                success, message = False, f'Unexpected error: {err}'


        return success, message
    

    async def make_drink_callback(self, request, response):
        """
        Handle a request to perform the pick-and-place task.
        # 0 1 2 3
        Bottle order: PINK BLUE RED YELLOW

        Args
        ----
            request (Trigger.Request): Incoming request to start the task.
            response (Trigger.Response): Response to populate with the result.

        Returns
        -------
            Trigger.Response: Indicates whether the requested operations succeeded.

        """
        await self.update_positions()
        await self.reset_scene()

        order = [3, 2, 0, 1]
        pour_times = [] # how long to pour in seconds
        
        for i in range(len(order)):
            try:
                success, message = await self.pour_bottle(order[i], pour_times[i])
                if not success:
                    break
            except Exception as err:  # report the problem rather than leave the caller hanging
                self.get_logger().error(f'Place_bottle raised an exception: {err!r}')
                success, message = False, f'Unexpected error: {err}' 
                return response

        if success:
            self.get_logger().info(message)
        else:
            self.get_logger().error(message)       

        response.success = success
        response.message = message
        return response

    async def make_virgin_sunrise_callback(self, request, response):
        """
        Handle a request to perform the pick-and-place task.
        # orange juice & grenadine
        # 0 1 2 3
        Bottle order: PINK BLUE RED YELLOW
        Juice order: sprite, grapefruit, grenadine, orange juice

        Args
        ----
            request (Trigger.Request): Incoming request to start the task.
            response (Trigger.Response): Response to populate with the result.

        Returns
        -------
            Trigger.Response: Indicates whether the requested operations succeeded.

        """
        await self.update_positions()
        await self.reset_scene()

        order = [3, 2]
        pour_times = [7.0, 0.0] # how long to pour in seconds
        
        for i in range(len(order)):
            try:
                success, message = await self.pour_bottle(order[i], pour_times[i])
                if not success:
                    break
            except Exception as err:  # report the problem rather than leave the caller hanging
                self.get_logger().error(f'Place_bottle raised an exception: {err!r}')
                success, message = False, f'Unexpected error: {err}' 
                return response

        if success:
            self.get_logger().info(message)
        else:
            self.get_logger().error(message)       

        response.success = success
        response.message = message
        return response

    async def make_paloma_callback(self, request, response):
        """
        Handle a request to perform the pick-and-place task.
        # 0 1 2 3
        Bottle order: PINK BLUE RED YELLOW
        Juice order: sprite, grapefruit, grenadine, orange juice


        Args
        ----
            request (Trigger.Request): Incoming request to start the task.
            response (Trigger.Response): Response to populate with the result.

        Returns
        -------
            Trigger.Response: Indicates whether the requested operations succeeded.

        """
        await self.update_positions()
        await self.reset_scene()

        order = [1, 0, 2]
        pour_times = [4.0, 4.0, 0.0] # how long to pour in seconds
        
        for i in range(len(order)):
            try:
                success, message = await self.pour_bottle(order[i], pour_times[i])
                if not success:
                    break
            except Exception as err:  # report the problem rather than leave the caller hanging
                self.get_logger().error(f'Place_bottle raised an exception: {err!r}')
                success, message = False, f'Unexpected error: {err}' 
                return response

        try:
            success, message = await self.mix()
        except Exception as err:  # report the problem rather than leave the caller hanging
            self.get_logger().error(f'Place_bottle raised an exception: {err!r}')
            success, message = False, f'Unexpected error: {err}' 
            return response

        if success:
            self.get_logger().info(message)
        else:
            self.get_logger().error(message)       

        response.success = success
        response.message = message
        return response

    async def make_shirley_temple_callback(self, request, response):
        """
        Handle a request to perform the pick-and-place task.
        # 0 1 2 3
        Bottle order: PINK BLUE RED YELLOW
        Juice order: sprite, grapefruit, grenadine, orange juice

        Args
        ----
            request (Trigger.Request): Incoming request to start the task.
            response (Trigger.Response): Response to populate with the result.

        Returns
        -------
            Trigger.Response: Indicates whether the requested operations succeeded.

        """
        await self.update_positions()
        await self.reset_scene()

        order = [0, 2]
        pour_times = [8.0, 0.0] # how long to pour in seconds
        
        for i in range(len(order)):
            try:
                success, message = await self.pour_bottle(order[i], pour_times[i])
                if not success:
                    break
            except Exception as err:  # report the problem rather than leave the caller hanging
                self.get_logger().error(f'Place_bottle raised an exception: {err!r}')
                success, message = False, f'Unexpected error: {err}' 
                return response

        if success:
            self.get_logger().info(message)
        else:
            self.get_logger().error(message)       

        response.success = success
        response.message = message
        return response

    async def make_citrus_fizz_callback(self, request, response):
        """
        Handle a request to perform the pick-and-place task.
        # 0 1 2 3
        Bottle order: PINK BLUE RED YELLOW
        Juice order: sprite, grapefruit, grenadine, orange juice

        Args
        ----
            request (Trigger.Request): Incoming request to start the task.
            response (Trigger.Response): Response to populate with the result.

        Returns
        -------
            Trigger.Response: Indicates whether the requested operations succeeded.

        """
        await self.update_positions()
        await self.reset_scene()

        order = [0, 1, 3]
        pour_times = [2.0, 2.0, 2.0] # how long to pour in seconds
        
        for i in range(len(order)):
            try:
                success, message = await self.pour_bottle(order[i], pour_times[i])
                if not success:
                    break
            except Exception as err:  # report the problem rather than leave the caller hanging
                self.get_logger().error(f'Place_bottle raised an exception: {err!r}')
                success, message = False, f'Unexpected error: {err}' 
                return response
            
        try:
            success, message = await self.mix()
        except Exception as err:  # report the problem rather than leave the caller hanging
            self.get_logger().error(f'Place_bottle raised an exception: {err!r}')
            success, message = False, f'Unexpected error: {err}' 
            return response
        
        if success:
            self.get_logger().info(message)
        else:
            self.get_logger().error(message)       

        response.success = success
        response.message = message
        return response

    async def make_gray_drink_callback(self, request, response):
        """
        Handle a request to perform the pick-and-place task.
        # 0 1 2 3
        Bottle order: PINK BLUE RED YELLOW
        Juice order: sprite, grapefruit, grenadine, orange juice

        Args
        ----
            request (Trigger.Request): Incoming request to start the task.
            response (Trigger.Response): Response to populate with the result.

        Returns
        -------
            Trigger.Response: Indicates whether the requested operations succeeded.

        """
        await self.update_positions()
        await self.reset_scene()

        order = [0] # gray bottle is 0
        pour_times = [1.0] # how long to pour in seconds
        
        for i in range(len(order)):
            try:
                success, message = await self.pour_bottle(order[i], pour_times[i])
                if not success:
                    break
            except Exception as err:  # report the problem rather than leave the caller hanging
                self.get_logger().error(f'Place_bottle raised an exception: {err!r}')
                success, message = False, f'Unexpected error: {err}' 
                return response
            
        try:
            success, message = await self.mix()
        except Exception as err:  # report the problem rather than leave the caller hanging
            self.get_logger().error(f'Place_bottle raised an exception: {err!r}')
            success, message = False, f'Unexpected error: {err}' 
            return response
        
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
    node = PourNode()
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
