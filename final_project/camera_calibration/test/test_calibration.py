"""Numerical regression checks independent of the physical robot and camera."""

import json
from types import SimpleNamespace

import cv2
import numpy as np
import pyrealsense2 as sdk
import pytest
from scipy.spatial.transform import Rotation
from tf2_ros import Buffer
from geometry_msgs.msg import TransformStamped

from camera_calibration.cli import lookup
from camera_calibration.transforms import (
    evaluate, fixed_camera, inverse, maximum_spread, point, transform,
)
from camera_calibration.vision import ColorModel, detect, detector_for, estimate_pose, tag_corners


def pose(angles, xyz):
    return transform(Rotation.from_euler('xyz', angles, degrees=True).as_matrix(), xyz)


def test_rotated_composition_and_inverse():
    base_gripper = pose([0, 0, 90], [1, 2, 3])
    gripper_tag = pose([90, 0, 0], [1, 0, 0])
    base_tag = base_gripper @ gripper_tag
    np.testing.assert_allclose(point(base_tag, [0, 1, 0]), [1, 3, 4], atol=1e-12)
    np.testing.assert_allclose(point(inverse(base_tag), [1, 3, 4]), [0, 1, 0], atol=1e-12)
    np.testing.assert_allclose(base_tag @ inverse(base_tag), np.eye(4), atol=1e-12)


def observations():
    base_camera = pose([13, 21, 72], [-0.2, 0.1, 0.8])
    gripper_tag = pose([75, 12, 0], [0.04, 0.01, 0.03])
    samples = []
    for index in range(4):
        robot = pose([3 * index, 8 * index, 12 * index], [0.2, 0.1 * index, 0.4])
        camera_tag = inverse(base_camera) @ robot @ gripper_tag
        recovered = fixed_camera(robot, gripper_tag, camera_tag)
        np.testing.assert_allclose(recovered, base_camera, atol=1e-12)
        samples.append({'T_base_gripper': robot, 'T_camera_tag': camera_tag,
                        'T_base_camera': recovered})
    return base_camera, gripper_tag, samples


def test_distinct_poses_and_held_out_point():
    expected, mount, samples = observations()
    result = evaluate(samples, mount, 0.045, 0.01, 3)
    assert result['status'] == 'checks_passed_lab_review_required'
    assert result['holdout_point']['error_m'] < 1e-12
    assert evaluate(samples[:3], mount, 0.045, 0.01, 3)['status'] == 'insufficient_poses'
    np.testing.assert_allclose(result['T_base_camera'], expected, atol=1e-12)


def test_shifted_and_rotated_holdout_fails_consistency():
    _, mount, samples = observations()
    samples[-1]['T_camera_tag'] = pose([0, 0, 20], [0.05, 0, 0]) @ samples[-1]['T_camera_tag']
    samples[-1]['T_base_camera'] = fixed_camera(samples[-1]['T_base_gripper'], mount,
                                                 samples[-1]['T_camera_tag'])
    result = evaluate(samples, mount, 0.045, 0.01, 3)
    assert result['status'] == 'inconsistent'
    assert result['holdout_point']['error_m'] > 0.01
    assert 'preview_xyzw' not in result
    assert maximum_spread([np.eye(4), pose([0, 0, 90], [0, 0, 1])]) == pytest.approx([1, 90])


def test_detect_one_rendered_tag():
    # BEGIN_CITATION [18]
    family = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    image = np.full((480, 640, 3), 255, dtype=np.uint8)
    marker = cv2.aruco.generateImageMarker(family, 17, 80)
    # END_CITATION [18]
    image[100:180, 200:280] = marker[:, :, None]
    pixels, edge = detect(detector_for('36h11'), image, 17)
    assert pixels.shape == (4, 2)
    assert 78 < edge < 81
    with pytest.raises(ValueError, match='found 0'):
        detect(detector_for('36h11'), image, 18)


@pytest.mark.parametrize('distortion', [
    sdk.distortion.none, sdk.distortion.brown_conrady,
    sdk.distortion.modified_brown_conrady, sdk.distortion.inverse_brown_conrady,
])
def test_pose_with_native_distortion(distortion):
    intrinsics = sdk.intrinsics()
    intrinsics.width, intrinsics.height = 1280, 720
    intrinsics.fx, intrinsics.fy = 840, 825
    intrinsics.ppx, intrinsics.ppy = 615, 355
    intrinsics.model = distortion
    intrinsics.coeffs = [0.14, -0.08, 0.005, -0.003, 0.01]
    model = ColorModel(sdk, intrinsics)
    expected = pose([156, -22, 14], [0.12, 0.05, 0.6])
    corners = tag_corners(0.055)
    pixels = model.project(corners @ expected[:3, :3].T + expected[:3, 3])
    found, error = estimate_pose(model, pixels, 0.055, 1.0)
    assert error < 0.01
    np.testing.assert_allclose(found, expected, atol=0.001)


def test_tf_uses_requested_frame_and_interpolates_image_stamp(monkeypatch):
    monkeypatch.setattr("camera_calibration.cli.rclpy.ok", lambda: True)
    buffer = Buffer()
    for seconds, x in [(10, 0.2), (12, 0.6)]:
        sample = TransformStamped()
        sample.header.frame_id = 'front/base'
        sample.child_frame_id = 'front/fer_hand_tcp'
        sample.header.stamp.sec = seconds
        sample.transform.translation.x = x
        sample.transform.rotation.w = 1.0
        buffer.set_transform(sample, 'test')
    args = SimpleNamespace(base='front/base', gripper='front/fer_hand_tcp')
    result = lookup(None, buffer, args, 11_000_000_000)
    assert result[0, 3] == pytest.approx(0.4)


@pytest.mark.parametrize('moving', [False, True])
def test_stationary_burst_pairs_timestamps_and_rejects_motion(monkeypatch, moving):
    from camera_calibration import cli

    start = 100_000_000_000
    offset = 18_600_000_000
    timestamps = iter(start + 120_000_000 + i * 33_000_000 for i in range(12))
    model = SimpleNamespace()
    args = SimpleNamespace(max_translation_m=0.01, max_rotation_deg=3)
    queried = []

    def read(_):
        stamp = next(timestamps)
        return None, stamp, sdk.timestamp_domain.global_time, stamp + 20_000_000

    def fake_lookup(node, buffer, args, stamp):
        queried.append(stamp)
        robot = np.eye(4)
        if moving and len(queried) == 14:
            robot[0, 3] = 0.002
        return robot

    monkeypatch.setattr(cli.time, 'time_ns', lambda: start)
    monkeypatch.setattr(cli.rclpy, 'spin_once', lambda *args, **kwargs: None)
    monkeypatch.setattr(cli, 'read_color', read)
    monkeypatch.setattr(cli, 'observe', lambda *args: (np.zeros((4, 2)), 55, np.eye(4), 0.1))
    monkeypatch.setattr(cli, 'lookup', fake_lookup)
    if moving:
        with pytest.raises(ValueError, match='Robot moved'):
            cli.burst(args, None, model, None, sdk, None, None, offset)
    else:
        samples, jitter, robot_spread, tag_spread = cli.burst(args, None, model, None, sdk, None, None, offset)
        assert [sample['image_stamp_ns'] + offset for sample in samples] == queried[:12]
        assert [sample['tf_query_stamp_ns'] for sample in samples] == queried[:12]
        assert queried[-2:] == [queried[0] - 100_000_000, queried[11] + 100_000_000]
        assert jitter == 0
        assert robot_spread == tag_spread == [0.0, 0.0]


def test_standard41_detection_border_and_corner_order():
    pytest.importorskip('apriltag')
    # Exact 9 by 9 pattern of the printed tag, with 20 pixels per cell.
    rows = [
        '000010011', '000000000', '001111101', '101101100', '001111100',
        '101000100', '001111101', '000000001', '010001100',
    ]
    pattern = np.array([[int(cell) * 255 for cell in row] for row in rows], dtype=np.uint8)
    pattern = cv2.resize(pattern, (180, 180), interpolation=cv2.INTER_NEAREST)
    image = np.full((320, 320, 3), 255, dtype=np.uint8)
    image[60:240, 60:240] = pattern[:, :, None]
    detector = detector_for('tagStandard41h12')
    corners, edge = detect(detector, image, 152)
    np.testing.assert_allclose(corners, [[100, 100], [200, 100], [200, 200], [100, 200]], atol=1)
    assert edge == pytest.approx(100, abs=1)
    rotated_corners, _ = detect(detector, cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE), 152)
    expected = np.column_stack((320 - corners[:, 1], corners[:, 0]))
    np.testing.assert_allclose(rotated_corners, expected, atol=1)


def unknown_mount_observations(single_axis=False):
    """Make six poses with a fixed camera and an off-center, rotated tag."""
    camera = pose([13, -36, 72], [-0.25, 0.11, 0.82])
    mount = pose([75, 12, -8], [0.031, -0.00635, 0.018])
    samples = []
    angles = [[0, 0, 0], [22, 0, 3], [3, 29, -7], [-20, 10, 14],
              [13, -25, -10], [-28, -23, 18]]
    for index, rpy in enumerate(angles):
        if single_axis:
            rpy = [0, 0, index * 15]
        robot = pose(rpy, [0.2 + 0.01 * index, 0.045 * index, 0.4])
        tag = inverse(camera) @ robot @ mount
        samples.append({'T_base_gripper': robot.tolist(), 'T_camera_tag': tag.tolist()})
    return camera, mount, samples


def test_unknown_mount_recovers_both_transforms_and_holds_out_last_pose():
    from camera_calibration.mount_fit import evaluate_unknown_mount

    camera, mount, samples = unknown_mount_observations()
    result = evaluate_unknown_mount(samples, 0.01905, 0.01, 3)
    assert result['status'] == 'checks_passed_lab_review_required'
    assert result['holdout_pose_number'] == 6
    np.testing.assert_allclose(result['T_base_camera'], camera, atol=1e-10)
    np.testing.assert_allclose(result['T_gripper_tag'], mount, atol=1e-10)
    assert result['holdout_point']['error_m'] < 1e-10

    # A shifted holdout must fail without changing either fitted transform.
    samples[-1]['T_camera_tag'][0][3] += 0.03
    shifted = evaluate_unknown_mount(samples, 0.01905, 0.01, 3)
    assert shifted['status'] == 'inconsistent'
    assert shifted['holdout_point']['error_m'] > 0.01
    np.testing.assert_allclose(shifted['T_base_camera'], camera, atol=1e-10)
    np.testing.assert_allclose(shifted['T_gripper_tag'], mount, atol=1e-10)


def test_unknown_mount_requires_enough_poses_and_rotation_about_two_axes():
    from camera_calibration.mount_fit import evaluate_unknown_mount

    _, _, samples = unknown_mount_observations(single_axis=True)
    assert evaluate_unknown_mount(samples[:5], 0.01905, 0.01, 3)['status'] == 'insufficient_poses'
    assert evaluate_unknown_mount(samples, 0.01905, 0.01, 3)['status'] == 'need_more_wrist_rotation'


def test_ssh_clock_offset_uses_shortest_round_trip(monkeypatch):
    from camera_calibration import station_clock

    pairs = [(100, 120), (200, 204), (300, 312), (400, 414), (500, 516)]
    times = iter(value for pair in pairs for value in pair)
    replies = iter([110_000_010, 100_000_202, 100_000_306, 100_000_407, 100_000_508])
    writes = []
    probe = SimpleNamespace(stdin=SimpleNamespace(write=writes.append))
    monkeypatch.setattr(station_clock.time, 'time_ns', lambda: next(times))
    monkeypatch.setattr(station_clock, 'read_reply', lambda *args: str(next(replies)).encode())
    assert station_clock.clock_offset(probe) == (100_000_000, 4)
    assert writes == [b'time\n'] * 5


@pytest.mark.parametrize('key, expected', [(13, ''), (ord('q'), 'q')])
def test_preview_shows_tag_and_uses_window_keyboard(monkeypatch, key, expected):
    from camera_calibration import cli

    args = SimpleNamespace(id=152, min_edge_px=30)
    image = np.zeros((120, 180, 3), dtype=np.uint8)
    corners = np.array([[70, 70], [110, 70], [110, 110], [70, 110]])
    shown = []
    monkeypatch.setattr(cli.rclpy, 'ok', lambda: True)
    monkeypatch.setattr(cli.rclpy, 'spin_once', lambda *a, **k: None)
    monkeypatch.setattr(cli, 'read_color', lambda _: (image, 0, None, 0))
    monkeypatch.setattr(cli, 'detect', lambda *a: (corners, 40.0))
    monkeypatch.setattr(cli.cv2, 'imshow', lambda name, frame: shown.append((name, frame)))
    monkeypatch.setattr(cli.cv2, 'waitKey', lambda _: key)
    monkeypatch.setattr(cli.cv2, 'getWindowProperty', lambda *a: 1)
    assert cli.preview_action(args, None, None, None) == expected
    assert shown[0][0] == cli.PREVIEW_WINDOW
    assert shown[0][1][70, 70].tolist() == [0, 200, 0]


def test_repeat_comparison_preserves_nearby_pose_and_its_deltas():
    from camera_calibration.cli import repeat_comparison

    observations = [
        {'T_base_gripper': np.eye(4).tolist(), 'T_camera_tag': np.eye(4).tolist()},
        {'T_base_gripper': pose([15, 0, 0], [0, 0, 0]).tolist(),
         'T_camera_tag': np.eye(4).tolist()},
    ]
    result = repeat_comparison(observations, pose([1, 0, 0], [0.003, 0, 0]),
                               pose([2, 0, 0], [0.01, 0, 0]))
    assert result['reference_pose'] == 1
    assert result['pose_count'] == 2
    assert result['close_return']
    assert result['tcp_change_mm'] == pytest.approx(3)
    assert result['tag_change_mm'] == pytest.approx(10)
    assert repeat_comparison(observations, pose([0, 0, 0], [0.04, 0, 0]), np.eye(4)) is None


def test_depth_check_recovers_tilted_tag_center():
    from camera_calibration.depth_check import intersect_tag_plane

    x, y = np.meshgrid(np.linspace(-0.025, 0.025, 6), np.linspace(-0.02, 0.02, 6))
    xyz = np.column_stack((x.ravel(), y.ravel(), (1.48 + 0.4 * x + 0.2 * y).ravel()))
    xyz = np.vstack((xyz, [0, 0, 2.0]))
    depth, normal, rms = intersect_tag_plane(xyz, np.array([0, 0, 1]))
    assert depth == pytest.approx(1.48)
    assert np.dot(normal, [0, 0, 1]) < 0
    assert rms < 1e-12
    with pytest.raises(ValueError, match='too few'):
        intersect_tag_plane(xyz[:4], np.array([0, 0, 1]))


@pytest.mark.parametrize('solve_mount', [False, True])
def test_collect_saves_calibration_for_camera_point(tmp_path, monkeypatch, capsys, solve_mount):
    from camera_calibration import cli

    # The mount is rotated and off-center. Its offset must be included in
    # calibration so a downstream bottle point only needs the camera transform.
    _, mount, samples = unknown_mount_observations()
    bursts = iter(samples + [samples[-1]])
    actions = iter([''] * 7 + ['q'])
    output = tmp_path / 'calibration.json'
    args = SimpleNamespace(
        solve_mount=solve_mount, mount_xyz=mount[:3, 3],
        mount_quat=Rotation.from_matrix(mount[:3, :3]).as_quat(),
        fixed_confirmed=True, station_clock=None, base='base', gripper='fer_hand_tcp',
        camera_frame='calibration_color_optical_preview', family='tagStandard41h12',
        id=152, size=0.05644, size_provisional=False, min_edge_px=30, max_error_px=1.0,
        max_translation_m=0.010, max_rotation_deg=3.0, output=output, preview=False,
        record_repeats=True,
    )

    def stationary_burst(*args):
        return [next(bursts)] * 12, 0, [0, 0], [0, 0]

    monkeypatch.setattr(cli.rclpy, 'ok', lambda: True)
    monkeypatch.setattr('builtins.input', lambda prompt: next(actions))
    monkeypatch.setattr(cli, 'burst', stationary_burst)
    assert cli.collect(args, None, None, None, sdk, {}, None, None, None) == 0

    report = json.loads(output.read_text())
    assert report['units']['translation'] == 'm'
    assert report['base_frame'] == 'base'
    assert report['tag_side_m'] == 0.05644
    assert len(report['observations']) == 6
    assert len(report['observations'][0]['samples']) == 12
    assert report['repeatability_checks'][0]['reference_pose'] == 6
    result = report['result']
    assert result['status'] == 'checks_passed_lab_review_required'
    base_to_camera = np.array(result['T_base_camera'])
    np.testing.assert_allclose(
        point(base_to_camera, [0.10, -0.05, 0.70]),
        [-0.15075040, -0.25176737, 1.42147642],
        atol=1e-8,
    )
    np.testing.assert_allclose(
        Rotation.from_quat(result['preview_xyzw']).as_matrix(), base_to_camera[:3, :3],
        atol=1e-12,
    )
    assert 'static_transform_publisher' in capsys.readouterr().out
