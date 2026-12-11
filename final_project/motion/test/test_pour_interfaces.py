# BEGIN_CITATION [23]
"""
Check how detected bottle and cup positions reach the pouring code.

The tests use simulated detections and mocked motion calls. They do not
start a ROS node or send commands to the robot.
"""

import asyncio
from functools import partial
import math
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

from geometry_msgs.msg import PoseStamped
from motion.pour import Pour
from motion.pour_node import PourNode
import pytest
from std_srvs.srv import Trigger


@pytest.fixture
def pour_context():
    """
    Provide detections and motion stand-ins without constructing a ROS node.

    :returns: A stand-in pour node and its mutable detection dictionary.
    """
    detections = {
        'Bottle_Pink': (0.30, 0.10, 0.16),
        'Bottle_Blue': (0.40, 0.20, 0.17),
        'Bottle_Red': (0.50, 0.30, 0.18),
        'Bottle_Yellow': (0.60, 0.40, 0.19),
        'Cup': (0.45, 0.05, 0.08),
    }
    node = SimpleNamespace(
        det=Mock(),
        get_logger=Mock(),
        bottle_x_offset=0.02,
        bottle_y_offset=0.01,
        bottle_z_pos=0.12,
        grasp_orientation=(1.0, 0.0, 0.0, 0.0),
        wait_until=AsyncMock(return_value=True),
        reset_scene=AsyncMock(),
        check_reachable=AsyncMock(return_value=True),
        open_gripper=AsyncMock(return_value=True),
        move_to_pose_cartesian=AsyncMock(return_value=True),
        robot_state=Mock(),
        pour_bottle=AsyncMock(return_value=(True, 'Poured.')),
    )
    node.det.get_positions.return_value = detections
    node.update_positions = partial(PourNode.update_positions, node)
    node.make_pose = partial(PourNode.make_pose, node)
    return node, detections


@pytest.mark.parametrize(('bottle_index', 'expected_x', 'expected_y'), [
    (0, 0.28, 0.05),
    (1, 0.38, 0.15),
    (2, 0.48, 0.25),
    (3, 0.58, 0.35),
])
def test_bottle_detection_reaches_motion_request(
    pour_context, bottle_index, expected_x, expected_y
):
    """
    Verify the selected detection becomes the base-frame approach target.

    :param pour_context: Stand-in pour node and detector output for the test.
    :param bottle_index: Index of the selected bottle.
    :param expected_x: Expected approach x position in base-frame meters.
    :param expected_y: Expected approach y position in base-frame meters.
    """
    node, detections = pour_context
    asyncio.run(node.update_positions())
    success, message = asyncio.run(PourNode.run_bottle_set(node, bottle_index))

    assert success, message
    node.move_to_pose_cartesian.assert_awaited_once()
    pose = node.move_to_pose_cartesian.await_args.args[0]
    assert pose.header.frame_id == 'base'
    position = pose.pose.position
    assert (position.x, position.y, position.z) == pytest.approx(
        (expected_x, expected_y, 0.12)
    )
    assert node.cup_position == list(detections['Cup'])


@pytest.mark.parametrize('missing_detection', ['Bottle_Blue', 'Cup'])
def test_missing_detection_stops_before_motion(pour_context, missing_detection):
    """
    Check that a missing detection stops the Paloma request before motion.

    :param pour_context: Stand-in pour node and detector output for the test.
    :param missing_detection: Object name to remove from the detector output.
    """
    node, detections = pour_context
    del detections[missing_detection]

    # The current service callback propagates the error from the detector handoff.
    with pytest.raises(KeyError) as error:
        asyncio.run(PourNode.make_paloma_callback(
            node, Trigger.Request(), Trigger.Response()
        ))

    assert error.value.args == (missing_detection,)
    node.reset_scene.assert_not_awaited()
    node.pour_bottle.assert_not_awaited()
    node.move_to_pose_cartesian.assert_not_awaited()


def test_pour_setup_applies_cup_offsets():
    """Verify the pouring library offsets the cup and returns a base-frame pose."""
    offsets = {'x_offset': -0.08, 'y_offset': -0.20, 'z_offset': 0.25}
    node = Mock()
    node.get_parameter.side_effect = lambda name: SimpleNamespace(value=offsets[name])
    cup = PoseStamped()
    cup.header.frame_id = 'base'
    cup.pose.position.x = 0.50
    cup.pose.position.y = 0.10
    cup.pose.position.z = 0.05

    goal = Pour(node).pour_setup(cup)

    assert goal.header.frame_id == 'base'
    position = goal.pose.position
    assert (position.x, position.y, position.z) == pytest.approx((0.42, -0.10, 0.30))
    orientation = goal.pose.orientation
    assert (orientation.x, orientation.y, orientation.z, orientation.w) == pytest.approx(
        (0.0, math.sqrt(0.5), 0.0, math.sqrt(0.5))
    )


# END_CITATION [23]
