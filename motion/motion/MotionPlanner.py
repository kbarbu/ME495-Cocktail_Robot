import rclpy
from rclpy.node import Node
from rclpy.action import ActionServer, ActionClient
from rclpy.service import ServiceClient
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.executors import ExternalShutdownException
from sensor_msgs.msg import JointState

from geometry_msgs.msg import Pose, PoseStamped

from shape_msgs.msg import SolidPrimitive

from moveit_msgs.msg import Constraints, PositionConstraint, JointConstraint, OrientationConstraint,BoundingVolume
from moveit_msgs.action import MoveGroup
from moveit_msgs.srv import GetCartesianPath

class MotionPlanner():
    def __init__(self, node: Node):
        self.node = node

        self._cbgroup = MutuallyExclusiveCallbackGroup()

        self.node._client = ActionClient(node, MoveGroup, "move_action")
        self.cart = self.node.create_client(GetCartesianPath, "/compute_cartesian_path")

        self.cartreq = GetCartesianPath.Request()

    def plan_cartesian(self, waypoints):
        self.cartreq.group_name = "fer_arm"
        self.cartreq.waypoints = waypoints
        return self.cart.call_async(self.cartreq)

    def plan_joints(self, goal_joint: JointState, start_joint: JointState):
        goal = MoveGroup.Goal()
        goal.request.group_name = "fer_arm"

        if start_joint:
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

        return self.node._client.send_goal_async(goal)

    def plan_pose(self, start_config: PoseStamped, goal_config: PoseStamped):
        goal = MoveGroup.Goal()
        goal.request.group_name = "fer_arm"
        if start_config:
            goal.request.start_state.joint_state = start_config

        sphere = SolidPrimitive(type=SolidPrimitive.SPHERE, dimensions=[0.01])
        goal_pose = Pose(position=goal_config.pose.position)

        pc = PositionConstraint(
            link_name="fer_manipulator", constraint_region=BoundingVolume(primitives=[sphere], 
                                                                          primitive_poses=[goal_pose]),
            weight=1.0
        )
        pc.header.frame_id = "world"

        oc = OrientationConstraint(
            link_name="fer_manipulator", orientation=goal_config.pose.orientation,
            absolute_x_axis_tolerance=0.01,
            absolute_y_axis_tolerance=0.01,
            absolute_z_axis_tolerance=0.01,
            weight=1.0
        )
        oc.header.frame_id = "world"

        constraint = Constraints()
        constraint.position_constraints.append(pc)
        constraint.orientation_constraints.append(oc)
        goal.request.goal_constraints.append(constraint)

        return self.node._client.send_goal_async(goal)
