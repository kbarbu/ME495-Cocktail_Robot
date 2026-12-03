from builtin_interfaces.msg import Duration
from geometry_msgs.msg import Pose, PoseStamped
from moveit_msgs.msg import MoveItErrorCodes, PositionIKRequest
from moveit_msgs.msg import RobotState as RS
from moveit_msgs.srv import GetPositionFK, GetPositionIK
import rclpy
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Header
import tf2_ros
from tf2_ros.buffer import Buffer
from tf2_ros.transform_listener import TransformListener


class RobotState:
    """Tracks the franka arm's joints and poses and calculates IK and FK through services."""

    def __init__(self, node: Node):
        """
        Set up the class with the subscriber and tf listener.

        Args:
        ----
        node (rclpy.node.Node): the shared user node

        """
        self.node = node
        self.cbgroup = MutuallyExclusiveCallbackGroup()
        self.ik = self.node.create_client(GetPositionIK,
                                          '/compute_ik', callback_group=self.cbgroup)
        self.fk = self.node.create_client(GetPositionFK,
                                          '/compute_fk', callback_group=self.cbgroup)
        self.joint_states = self.node.create_subscription(
            JointState, '/joint_states', self.joint_state_callback, 10)
        self.joints = None

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self.node)

        self.base_link = 'base'
        self.ee_link = 'fer_hand_tcp'
        self.group = 'fer_arm'

    def get_ee_location(self):
        """
        Look up the end effector position.

        Returns
        -------
        geometry_msgs/Pose or None

        """
        try:
            tf = self.tf_buffer.lookup_transform(self.base_link, self.ee_link, rclpy.time.Time())
        except (tf2_ros.LookupException, tf2_ros.ConnectivityException,
                tf2_ros.ExtrapolationException):
            return None

        pose = Pose()
        pose.position.x = tf.transform.translation.x
        pose.position.y = tf.transform.translation.y
        pose.position.z = tf.transform.translation.z
        pose.orientation = tf.transform.rotation
        return pose

    def joint_state_callback(self, msg):
        """
        Save latest joint state.

        Args:
        ----
        msg (sensor_msgs/JointState): message from callback

        """
        self.joints = msg

    def get_joint_config(self):
        """
        Get the joint state.

        Returns
        -------
        self.joints (sensor_msgs/JointState)

        """
        return self.joints

    async def inverse_kin(self, pose=None, joints=None, collisons=True, objects=None):
        """
        Inverse kinematics.

        Calculates the joint states to be at the end-effector pose.

        Args:
        ----
        pose (geometry_msgs/Pose): pose for the end-effector goal
        joints (sensor_msgs/JointState): current joint states
        collisons (bool): to avoid collisions or not
        objects (moveit_msgs/AttachedCollisionObject[]): objects attached to the robot

        Returns
        -------
        response.solution.joint_state (sensor_msgs/JointState) or None if inverse_kin fails

        """
        if pose is None:
            pose = self.get_ee_location()
        if joints is None:
            joints = self.get_joint_config()
        if not self.ik.wait_for_service(timeout_sec=1.0):
            raise RuntimeError(f'Timeout waiting for service {self.ik.service_name}.')

        stamp = PoseStamped()
        stamp.header.frame_id = self.base_link
        stamp.pose = pose

        state = RS()
        state.joint_state = joints
        if objects is None:
            state.attached_collision_objects = []
        else:
            state.attached_collision_objects = objects
        state.is_diff = True

        ik_request = PositionIKRequest()
        ik_request.group_name = self.group
        ik_request.ik_link_name = self.ee_link
        ik_request.robot_state = state
        ik_request.pose_stamped = stamp
        ik_request.avoid_collisions = collisons
        ik_request.timeout = Duration(sec=1)

        response = await self.ik.call_async(GetPositionIK.Request(ik_request=ik_request))
        if response.error_code.val != MoveItErrorCodes.SUCCESS:
            return None

        return response.solution.joint_state

    async def forward_kin(self, joints=None, link=None):
        """
        Forward kinematics.

        Calculates where the link needs to be given a set of joint angles.

        Args:
        ----
        joints (sensor_msgs/JointState): initial joint angles to use
        link (str): name of the link to get the pose of

        Returns
        -------
        geometry_msgs/Pose of the link or None if forward_kin fails

        """
        if joints is None:
            joints = self.get_joint_config()
        if link is None:
            link = self.ee_link
        if not self.fk.wait_for_service(timeout_sec=1.0):
            raise RuntimeError(f'Timeout waiting for service {self.fk.service_name}.')

        header = Header()
        header.frame_id = self.base_link
        fk_link_names = [link]
        robot_state = RS()
        robot_state.joint_state = joints

        response = await self.fk.call_async(
            GetPositionFK.Request(header=header, fk_link_names=fk_link_names,
                                  robot_state=robot_state))
        if response.error_code.val != MoveItErrorCodes.SUCCESS:
            return None

        return response.pose_stamped[0].pose
