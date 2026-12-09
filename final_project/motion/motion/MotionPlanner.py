from geometry_msgs.msg import Pose, PoseStamped, Quaternion

from moveit_msgs.action import ExecuteTrajectory, MoveGroup

from moveit_msgs.msg import BoundingVolume, Constraints, JointConstraint

from moveit_msgs.msg import MoveItErrorCodes, OrientationConstraint, PositionConstraint

from moveit_msgs.srv import GetCartesianPath

from rclpy.action import ActionClient

from rclpy.callback_groups import MutuallyExclusiveCallbackGroup

from rclpy.node import Node

from sensor_msgs.msg import JointState

from shape_msgs.msg import SolidPrimitive

import numpy as np


class MotionPlanner():
    """Plan and execute paths using MoveGroup actions and messages."""

    def __init__(self, node: Node):
        """Initialize class with a ROS node and set up clients."""
        self.node = node

        self._cbgroup = MutuallyExclusiveCallbackGroup()

        self._client = ActionClient(node, MoveGroup, 'move_action')
        self._cli_traj = ActionClient(node, ExecuteTrajectory, 'execute_trajectory')
        self.cart = self.node.create_client(GetCartesianPath, '/compute_cartesian_path')

    def execute_plan(self, plan):
        """
        Send the robot to the target pose.

        Args: plan: A future object, the planned trajectory.

        Returns: A future containing whether the action server accepted the goal.

        """
        goal = ExecuteTrajectory.Goal()
        # BEGIN_CITATION [6]
        goal.trajectory = plan.solution  # trajectory
        # END_CITATION
        return self._cli_traj.send_goal_async(goal)

    def plan_cartesian(self, waypoints, start_config: JointState, speed, execute_later: bool):
        """
        Plan a cartesian path through waypoints.

        Args: waypoints: A list of waypoints.
            start_config: A JointState starting position.
            execute_later: If True, only a path is created. If False, the path is executed.

        Returns: A future object path if execute_later is True, no return if False.

        """
        self.cartreq = GetCartesianPath.Request()
        self.cartreq.header.frame_id = 'base'
        self.cartreq.group_name = 'fer_arm'
        self.cartreq.link_name = 'fer_hand_tcp'
        self.cartreq.waypoints = waypoints  # list
        self.cartreq.max_step = 0.01
        # BEGIN_CITATION [6]
        self.cartreq.max_velocity_scaling_factor = speed
        self.cartreq.max_acceleration_scaling_factor = 0.1
        self.cartreq.jump_threshold = 0.0
        self.cartreq.avoid_collisions = True
        self.cartreq.start_state.is_diff = True
        # END_CITATION
        if start_config is not None:
            self.cartreq.start_state.joint_state = start_config

        self.node.get_logger().info(f"Carteisan start config: {start_config}")

        path = self.cart.call_async(self.cartreq)

        if execute_later:
            return path  # future obj
        else:
            # BEGIN_CITATION [4]
            def _execute_when_ready(future):
                res = future.result()
                if (res is not None):
                    self.execute_plan(res.solution)
            path.add_done_callback(_execute_when_ready)
            # END_CITATION

    def plan_joints(self, start_joint: JointState, goal_joint: JointState, execute_later: bool):
        """
        Plan a path from a starting joint configuration to a goal joint configuration.

        Args: start_joint: A JointState starting position.
            goal_joint: A JointState goal position.
            execute_later: If True, only a path is created. If False, the path is executed.

        Returns: A future object that completes once the server receives the goal.

        """
        goal = MoveGroup.Goal()
        goal.request.group_name = 'fer_arm'
        # BEGIN_CITATION [6]
        goal.request.max_velocity_scaling_factor = 0.1
        goal.request.max_acceleration_scaling_factor = 0.1
        goal.request.start_state.is_diff = True
        # END_CITATION
        if start_joint is not None:
            goal.request.start_state.joint_state = start_joint

        constraint = Constraints()

        for name, position in zip(goal_joint.name, goal_joint.position):
            joint_constraint = JointConstraint()
            joint_constraint.joint_name = name
            joint_constraint.position = position
            joint_constraint.tolerance_above = 0.01
            joint_constraint.tolerance_below = 0.01
            joint_constraint.weight = 10.0
            constraint.joint_constraints.append(joint_constraint)

        goal.request.goal_constraints.append(constraint)
        goal.planning_options.plan_only = execute_later

        return self._client.send_goal_async(goal)

    def plan_pose(self, start_config: JointState, goal_config: PoseStamped, parallel: bool, speed: float=0.1, pouring: bool=False, execute_later: bool=True):
        """
        Plan a path from a starting pose to a goal pose.

        Args: start_joint: A JointState starting position.
            goal_joint: A PoseStamped goal position.
            execute_later: If True, only a path is created. If False, the path is executed.

        Returns: A future object that completes once the server receives the goal.

        """
        goal = MoveGroup.Goal()
        goal.request.group_name = 'fer_manipulator'
        # BEGIN_CITATION [6]
        goal.request.start_state.is_diff = True
        goal.request.max_velocity_scaling_factor = speed
        goal.request.max_acceleration_scaling_factor = 0.1
        # END_CITATION
        if start_config is not None:
            goal.request.start_state.joint_state = start_config

        sphere = SolidPrimitive(type=SolidPrimitive.SPHERE, dimensions=[0.01])
        goal_pose = Pose()
        goal_pose.position = goal_config.pose.position
        goal_pose.orientation.w = 1.0

        constraint = Constraints()
        path_constraint = Constraints()

        # position is not specified
        if (goal_config.pose.position.x == 0.0 and goal_config.pose.position.y == 0.0
                and goal_config.pose.position.z == 0.0):
            goal_pose.position = goal_config.pose.position
        else:
            pc = PositionConstraint(
                # BEGIN_CITATION [6]
                link_name='fer_hand_tcp',
                # END_CITATION
                constraint_region=BoundingVolume(primitives=[sphere], primitive_poses=[goal_pose]),
                weight=1.0
            )
            pc.header.frame_id = goal_config.header.frame_id
            constraint.position_constraints.append(pc)

        # orientation is not specified
        if (goal_config.pose.orientation.x == 0.0 and goal_config.pose.orientation.y == 0.0 and
                goal_config.pose.orientation.z == 0.0 and goal_config.pose.orientation.w == 0.0):
            goal_pose.orientation = Quaternion(x=0.0, y=0.0, z=0.0, w=1.0)  # identity
        else:
            oc = OrientationConstraint(
                # BEGIN_CITATION [6]
                link_name='fer_hand_tcp',
                # END_CITATION
                orientation=goal_config.pose.orientation,
                absolute_x_axis_tolerance=0.01,
                absolute_y_axis_tolerance=0.01,
                absolute_z_axis_tolerance=0.01,
                weight=1.0
            )
            oc.header.frame_id = goal_config.header.frame_id
            constraint.orientation_constraints.append(oc)

        # constrain pathing to in front of robot
        # center_pose = Pose()
        # center_pose.position.x = 0.46
        # center_pose.position.y = 0
        # center_pose.position.z = 0.46
        # center_pose.orientation.w = 1.0
        # general_path_box = SolidPrimitive(type=SolidPrimitive.BOX, dimensions=[1.2,1.2,1.2])
        # general_pc = PositionConstraint(
        #     link_name='fer_hand_tcp',
        #     constraint_region=BoundingVolume(primitives=[general_path_box], primitive_poses=[center_pose]),
        #     weight=10.0
        # )
        # path_constraint.position_constraints.append(general_pc)


        if parallel:
            poc = OrientationConstraint(
                link_name = 'fer_hand_tcp',
                orientation=goal_config.pose.orientation,
                absolute_x_axis_tolerance = 2*np.pi,
                absolute_y_axis_tolerance = np.pi/3,
                absolute_z_axis_tolerance = np.pi/3,
                weight = 10000.0
            )
            poc.header.frame_id = goal_config.header.frame_id
            path_constraint.orientation_constraints.append(poc)
            goal.request.allowed_planning_time = 10.0

        path_box = SolidPrimitive(type=SolidPrimitive.BOX, dimensions=[0.2,0.2,0.2])
        if pouring:
            ppc = PositionConstraint(
                # BEGIN_CITATION [6]
                link_name='fer_hand_tcp',
                # END_CITATION
                constraint_region=BoundingVolume(primitives=[path_box], primitive_poses=[goal_pose]),
                weight=1.0
            )
            pouring_oc = OrientationConstraint(
                link_name = 'fer_hand_tcp',
                orientation=goal_config.pose.orientation,
                absolute_x_axis_tolerance = 3*np.pi/4,
                absolute_y_axis_tolerance = 3*np.pi/4,
                absolute_z_axis_tolerance = 3*np.pi/4,
                weight = 10000.0
            )
            ppc.header.frame_id = goal_config.header.frame_id
            path_constraint.position_constraints.append(ppc)
            path_constraint.orientation_constraints.append(pouring_oc)
            goal.request.allowed_planning_time = 10.0


        goal.request.goal_constraints.append(constraint)
        goal.request.path_constraints = path_constraint
        goal.planning_options.plan_only = execute_later

        return self._client.send_goal_async(goal)

    # BEGIN_CITATION

    async def execute_trajectory(self, traj):
        goal = ExecuteTrajectory.Goal()
        goal.trajectory = traj

        goal_handle = await self._cli_traj.send_goal_async(goal)

        if not goal_handle.accepted:
            return False

        resp = await goal_handle.get_result_async()
        return resp.result.error_code.val == MoveItErrorCodes.SUCCESS

    # END_CITATION

    def plan_named_config(self, start_config: JointState, named_config: str, execute_later: bool):
        """
        Plan a path from a starting joint configuration to a named configuration.

        Args: start_joint: A JointState starting position.
            named_config: A named goal position.
            execute_later: If True, only a path is returned. If False, the path is executed.

        Returns: A future object that completes once the server receives the goal.

        """
        # named config might not work
        goal = MoveGroup.Goal()
        goal.request.group_name = 'fer_arm'
        # BEGIN_CITATION [6]
        goal.request.start_state.is_diff = True
        goal.request.max_velocity_scaling_factor = 0.1
        goal.request.max_acceleration_scaling_factor = 0.1
        # END_CITATION
        if start_config is not None:
            goal.request.start_state.joint_state = start_config

        constraint = Constraints()
        named_joint_constraint = JointConstraint()
        named_joint_constraint.joint_name = named_config

        constraint.joint_constraints.append(named_joint_constraint)
        goal.request.goal_constraints.append(constraint)
        goal.planning_options.plan_only = execute_later

        return self._client.send_goal_async(goal)
