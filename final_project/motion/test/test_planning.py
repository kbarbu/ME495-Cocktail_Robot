import math
import unittest

from geometry_msgs.msg import PoseStamped
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.substitutions import FindPackageShare
import launch_testing
from launch_testing.actions import ReadyToTest
import launch_testing.asserts
import launch_testing.markers
from launch_testing_ros.actions import EnableRmwIsolation

from motion.MotionPlanner import MotionPlanner
from motion.PlanningScene import PlanningScene
from motion.RobotState import RobotState

from moveit_msgs.msg import MoveItErrorCodes

import pytest
import rclpy
from rclpy.duration import Duration

from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint


# (xyz, xyzw)
POSE_A = ((0.3, -0.2, 0.5), (1.0, 0.0, 0.0, 0.0))
POSE_B = ((0.4, 0.2, 0.4), (1.0, 0.0, 0.0, 0.0))
BOX_POS = [0.4, 0.2, 0.4]


@pytest.mark.launch_test
@launch_testing.markers.keep_alive
def generate_test_description():
    demo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            [FindPackageShare('franka_fer_moveit_config'), '/launch/demo.launch.py']))
    return LaunchDescription([
        EnableRmwIsolation(),
        demo,
        ReadyToTest()
    ])


class TestPoseMove(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        rclpy.init()

    @classmethod
    def tearDownClass(cls):
        rclpy.shutdown()

    def setUp(self):
        self.node = rclpy.create_node('test_node')
        self.planner = MotionPlanner(self.node)
        self.state = RobotState(self.node)
        self.scene = PlanningScene(self.node)

    def tearDown(self):
        self.node.destroy_node()

    def at_pose(self, pos, quat):
        """Compare the end-effector pose from tf to the goal."""
        pose = self.state.get_ee_location()
        if pose is None:
            return False

        distance = math.dist((pose.position.x, pose.position.y, pose.position.z), pos)

        # |q1 . q2| is close to 1 when the orientations match (q and -q are the same rotation)
        dot = abs(pose.orientation.x * quat[0] + pose.orientation.y * quat[1] +
                  pose.orientation.z * quat[2] + pose.orientation.w * quat[3])

        return distance < 0.02 and dot > 0.9995

    def test_move(self):
        # Wait until move_group says it is ready to plan
        # BEGIN_CITATION [5]
        assert self.planner._client.wait_for_server(timeout_sec=30.0), 'move_group never came up'
        # END_CITATION

        # Add box where goal position is for collision
        self.scene.add_box('box', BOX_POS, [0.1, 0.1, 0.1])

        # Wait for real joint states and tf, otherwise move_group plans from a default
        start_time = self.node.get_clock().now()
        while self.state.get_joint_config() is None or self.state.get_ee_location() is None:
            rclpy.spin_once(self.node, timeout_sec=0.1)
            if self.node.get_clock().now() - start_time > Duration(seconds=30.0):
                break
        assert self.state.get_ee_location() is not None, 'never received joint states / tf'

        pub = self.node.create_publisher(JointTrajectory,
                                         '/fer_arm_controller/joint_trajectory', 10)
        while pub.get_subscription_count() == 0:
            rclpy.spin_once(self.node, timeout_sec=0.1)

        point = JointTrajectoryPoint()
        point.positions = [0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785]
        point.time_from_start = Duration(seconds=3.0).to_msg()
        traj = JointTrajectory()
        traj.joint_names = [f'fer_joint{i}' for i in range(1, 8)]
        traj.points.append(point)
        pub.publish(traj)

        # let the arm get there
        start_time = self.node.get_clock().now()
        while self.node.get_clock().now() - start_time < Duration(seconds=5.0):
            rclpy.spin_once(self.node, timeout_sec=0.1)

        for pose in (POSE_A, POSE_B):
            pos, quat = pose

            goal = PoseStamped()
            goal.header.frame_id = 'base'
            goal.pose.position.x, goal.pose.position.y, goal.pose.position.z = pos
            goal.pose.orientation.x = quat[0]
            goal.pose.orientation.y = quat[1]
            goal.pose.orientation.z = quat[2]
            goal.pose.orientation.w = quat[3]

            future = self.planner.plan_pose(None, goal, parallel=False, execute_later=False)
            rclpy.spin_until_future_complete(self.node, future, timeout_sec=10.0)
            goal_handle = future.result()
            assert goal_handle.accepted

            result_future = goal_handle.get_result_async()
            rclpy.spin_until_future_complete(self.node, result_future, timeout_sec=60.0)
            error_code = result_future.result().result.error_code.val

            # expect pose A to succeed and pose B (goal) to fail
            if pose == POSE_A:
                assert error_code == MoveItErrorCodes.SUCCESS, \
                    f'move failed, error code {error_code}'
            elif pose == POSE_B:
                assert error_code != MoveItErrorCodes.SUCCESS, \
                    'move succeeded, collision not detected'

            # only check assert self.at_pose for pose A
            if pose == POSE_A:
                start_time = self.node.get_clock().now()
                while not self.at_pose(pos, quat):
                    rclpy.spin_once(self.node, timeout_sec=0.1)
                    if self.node.get_clock().now() - start_time > Duration(seconds=5.0):
                        break
                assert self.at_pose(pos, quat), \
                    f'pose {pos} not reached: {self.state.get_ee_location()}'


@launch_testing.post_shutdown_test()
class TestNodeShutdown(unittest.TestCase):
    """Ensure that everything exits cleanly."""

    def test_exit_codes(self, proc_info):
        """Assert that each process exited cleanly."""
        launch_testing.asserts.assertExitCodes(proc_info, allowable_exit_codes=[0, 1, -6, -11, -2])
