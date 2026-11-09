from rclpy.node import Node
from rclpy.action import ActionClient
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from sensor_msgs.msg import JointState

from geometry_msgs.msg import Pose, PoseStamped, Quaternion

from shape_msgs.msg import SolidPrimitive

from moveit_msgs.msg import Constraints, PositionConstraint, JointConstraint, OrientationConstraint,BoundingVolume
from moveit_msgs.action import MoveGroup, ExecuteTrajectory
from moveit_msgs.srv import GetCartesianPath


class MotionPlanner():
    def __init__(self, node: Node):
        self.node = node

        self._cbgroup = MutuallyExclusiveCallbackGroup()

        self.node._client = ActionClient(node, MoveGroup, "move_action")
        self.node._cli_traj = ActionClient(node, ExecuteTrajectory, "execute_trajectory")
        self.cart = self.node.create_client(GetCartesianPath, "/compute_cartesian_path")

        self.cartreq = GetCartesianPath.Request()

    def execute_plan(self, plan):
        goal = ExecuteTrajectory.Goal()
        goal.trajectory = plan.result.planned_trajectory # plan is a future obj
        return self.node._cli_traj.send_goal_async(goal)

    def plan_cartesian(self, waypoints, start_config: JointState, execute_later: bool):
        self.cartreq.group_name = "fer_arm"
        self.cartreq.waypoints = waypoints
        self.cartreq.max_step = 0.01
        if start_config is not None:
            self.cartreq.start_state.joint_state = start_config
        
        path = self.cart.call_async(self.cartreq)


        if execute_later:
            return path # future obj
        else:
            self.execute_plan(path)

    def plan_joints(self, start_joint: JointState, goal_joint: JointState, execute_later: bool):
        goal = MoveGroup.Goal()
        goal.request.group_name = "fer_arm"

        if start_joint is not None:
            goal.request.start_state.joint_state = start_joint

        constraint = Constraints()

        for name, position in zip(goal_joint.name, goal_joint.position):
            joint_constraint = JointConstraint()
            joint_constraint.joint_name = name
            joint_constraint.position = position
            joint_constraint.tolerance_above = 0.01
            joint_constraint.tolerance_below = 0.01
            joint_constraint.weight = 1.0
            constraint.joint_constraints.append(joint_constraint)

        goal.request.goal_constraints.append(constraint)
        goal.planning_options.plan_only = execute_later

        return self.node._client.send_goal_async(goal)

    def plan_pose(self, start_config: JointState, goal_config: PoseStamped, execute_later: bool):
        goal = MoveGroup.Goal()
        goal.request.group_name = "fer_arm"
        if start_config is not None:
            goal.request.start_state.joint_state = start_config

        sphere = SolidPrimitive(type=SolidPrimitive.SPHERE, dimensions=[0.01])
        goal_pose = Pose()
        goal_pose.position = goal_config.pose.position
        goal_pose.orientation.w = 1.0

        constraint = Constraints()

        # position is not specified
        if goal_config.pose.position.x == 0.0 and goal_config.pose.position.y == 0.0 and goal_config.pose.position.z == 0.0:
            goal_pose.position = goal_config.pose.position
        else:
            pc = PositionConstraint(
                link_name="fer_hand_tcp", constraint_region=BoundingVolume(primitives=[sphere],
                                                                            primitive_poses=[goal_pose]),
                weight=1.0
            )
<<<<<<< HEAD
            pc.header.frame_id = "base"
=======
            pc.header.frame_id = goal_config.header.frame_id
>>>>>>> 3590333 (Fixed planning constraints and reference frames)
            constraint.position_constraints.append(pc)
        
        # orientation is not specified
        if goal_config.pose.orientation.x == 0.0 and goal_config.pose.orientation.y == 0.0 and goal_config.pose.orientation.z == 0.0 and goal_config.pose.orientation.w == 0.0:
            goal_pose.orientation = Quaternion(x=0.0, y=0.0, z=0.0, w=1.0) # identity
        else:
            oc = OrientationConstraint(
                link_name="fer_hand_tcp",
                orientation=goal_config.pose.orientation,
                absolute_x_axis_tolerance=0.01,
                absolute_y_axis_tolerance=0.01,
                absolute_z_axis_tolerance=0.01,
                weight=1.0
            )
<<<<<<< HEAD
            oc.header.frame_id = "base"
=======
            oc.header.frame_id = goal_config.header.frame_id
>>>>>>> 3590333 (Fixed planning constraints and reference frames)
            constraint.orientation_constraints.append(oc)

        goal.request.goal_constraints.append(constraint)
        goal.planning_options.plan_only = execute_later

        return self.node._client.send_goal_async(goal)

    def plan_named_config(self, start_config: JointState, named_config: str, execute_later: bool):
        goal = MoveGroup.Goal()
        goal.request.group_name = "fer_arm"
        if start_config is not None:
            goal.request.start_state.joint_state = start_config

        constraint = Constraints()
        named_joint_constraint = JointConstraint()
        named_joint_constraint.joint_name = named_config

        constraint.joint_constraints.append(named_joint_constraint)
        goal.request.goal_constraints.append(constraint)
        goal.planning_options.plan_only = execute_later

        return self.node._client.send_goal_async(goal)



