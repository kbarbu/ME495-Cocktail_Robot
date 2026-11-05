import rclpy
from rclpy.node import Node
from rclpy.action import ActionServer, ActionClient
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.executors import ExternalShutdownException
from sensor_msgs.msg import JointState

from geometry_msgs.msg import Pose, PoseStamped

from shape_msgs.msg import SolidPrimitive

from moveit_msgs.msg import Constraints, PositionConstraint, OrientationConstraint,BoundingVolume
from moveit_msgs.action import MoveGroup

class MotionPlanner():
    def __init__(self, node: Node):
        self.node = node

        self._cbgroup = MutuallyExclusiveCallbackGroup()

        self.node._client = ActionClient(node, MoveGroup, "move_action")


    def plan1(self, goal_config: PoseStamped):
        goal = MoveGroup.Goal()
        goal.request.group_name = "fer_arm"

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
