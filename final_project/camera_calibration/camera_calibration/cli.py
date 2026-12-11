# BEGIN_CITATION [1]
"""
Run RealSense checks and calibrate the fixed camera for the drink-making robot.

In collect mode, the fixed_camera_calibration node subscribes to /tf and
/tf_static through a TF listener to look up the gripper pose in the robot base
frame at each image timestamp. The CLI creates no application publishers,
services, actions, or ROS parameters. Camera and calibration settings are
command-line arguments.
"""

import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
import shlex
import sys
from tempfile import NamedTemporaryFile
import time

import cv2
import numpy as np
import rclpy
from rclpy.duration import Duration
from rclpy.time import Time
from scipy.spatial.transform import Rotation
from tf2_ros import Buffer, TransformException, TransformListener

from .depth_check import run_depth_check
from .mount_fit import evaluate_unknown_mount
from .station_clock import clock_offset, read_reply, start_clock_probe
from .transforms import average, evaluate, fixed_camera, maximum_spread, separation, transform
from .vision import ColorModel, detect, detector_for, estimate_pose, FAMILIES, Standard41Detector


def positive(value):
    """
    Convert a command-line value to a finite positive number.

    :param value: Command-line text to convert.
    """
    number = float(value)
    if not np.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError('expected a number greater than zero')
    return number


def arguments():
    """Read tag measurements, mounting method, and the specific chosen robot frames."""
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest='mode', required=True)
    for mode in ('detect', 'collect', 'depth-check'):
        command = modes.add_parser(mode)
        command.add_argument('--serial', required=True, help='RealSense serial number')
        command.add_argument('--family', choices=FAMILIES, default='36h11')
        command.add_argument('--id', type=int, required=True)
        command.add_argument(
            '--size', type=positive, required=True,
            help='Distance between detection corners along one side, in m',
        )
        command.add_argument('--width', type=int, default=1280)
        command.add_argument('--height', type=int, default=720)
        command.add_argument('--fps', type=int, default=30)
        command.add_argument('--min-edge-px', type=positive, default=30)
        command.add_argument('--max-error-px', type=positive, default=1.0)
    modes.choices['detect'].add_argument('--frames', type=int, default=60)
    modes.choices['detect'].add_argument(
        '--image', type=Path, help='Save an annotated PNG, or a raw frame if no tag is detected',
    )

    depth_check = modes.choices['depth-check']
    depth_check.add_argument('--frames', type=int, default=30)

    collect = modes.choices['collect']
    collect.add_argument('--preview', action='store_true',
                         help='Show live RGB and use Enter/Q in the preview window')
    collect.add_argument('--base', required=True)
    collect.add_argument('--gripper', required=True)
    collect.add_argument('--camera-frame', default='calibration_color_optical_preview')
    collect.add_argument('--mount-xyz', nargs=3, type=float, metavar='M')
    collect.add_argument('--mount-quat', nargs=4, type=float, metavar='XYZW')
    collect.add_argument('--station-clock', metavar='USER@HOST',
                         help='Measure the TF publisher clock over a read-only SSH connection')
    collect.add_argument('--solve-mount', action='store_true',
                         help='Fit the rigid gripper-to-tag transform from several poses')
    collect.add_argument('--record-repeats', action='store_true',
                         help='Save near-repeat poses separately for a repeatability check')
    collect.add_argument('--size-provisional', action='store_true',
                         help='Mark an approximate tag size and suppress the TF preview command')
    collect.add_argument('--fixed-confirmed', action='store_true', required=True)
    collect.add_argument('--max-translation-m', type=positive, default=0.010)
    collect.add_argument('--max-rotation-deg', type=positive, default=3.0)
    collect.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()

    detector = detector_for(args.family)
    if min(args.width, args.height, args.fps, getattr(args, 'frames', 1)) < 1:
        parser.error('stream dimensions, fps and frame count must be positive')
    if isinstance(detector, Standard41Detector):
        tag_count = detector.tag_count
    else:
        tag_count = len(detector.getDictionary().bytesList)
    if not 0 <= args.id < tag_count:
        parser.error('ID is outside the selected tag family')
    if args.mode == 'collect':
        frames = [args.base, args.gripper, args.camera_frame]
        if len(set(frames)) != 3 or any(not f or f.startswith('/') or
                                        any(c.isspace() for c in f) for f in frames):
            parser.error('choose three distinct nonempty TF names without leading slash or spaces')
        if args.solve_mount:
            if args.mount_xyz is not None or args.mount_quat is not None:
                parser.error('--solve-mount cannot be combined with manual mounting measurements')
        else:
            if args.mount_xyz is None or args.mount_quat is None:
                parser.error('choose --solve-mount or provide both --mount-xyz and --mount-quat')
            if (not np.isfinite(args.mount_xyz + args.mount_quat).all()
                    or abs(np.linalg.norm(args.mount_quat) - 1) > 0.001):
                parser.error('mount must be finite and its XYZW quaternion must have unit length')
    return args, detector


def read_color(pipeline):
    """
    Read a color frame and record its RealSense and computer receive times.

    :param pipeline: Running RealSense pipeline.
    """
    frame = pipeline.wait_for_frames(3000).get_color_frame()
    received_ns = time.time_ns()
    if not frame:
        raise RuntimeError('RealSense frameset contained no color frame')
    image = np.asanyarray(frame.get_data()).copy()
    stamp_ns = round(frame.get_timestamp() * 1_000_000)
    return image, stamp_ns, frame.get_frame_timestamp_domain(), received_ns


def observe(args, detector, model, image):
    """
    Apply resolution and reprojection gates after detecting four corners.

    :param args: Parsed command-line settings.
    :param detector: AprilTag detector.
    :param model: Camera projection model.
    :param image: Color frame at capture resolution.
    """
    pixels, edge = detect(detector, image, args.id)
    if edge < args.min_edge_px:
        raise ValueError(f'shortest edge {edge:.1f} px is below {args.min_edge_px:g} px')
    pose, error = estimate_pose(model, pixels, args.size, args.max_error_px)
    return pixels, edge, pose, error


def detection_check(args, detector, model, pipeline):
    """
    Report detection rate, tag size in pixels, and fixed-view corner jitter.

    :param args: Parsed command-line settings.
    :param detector: AprilTag detector.
    :param model: Camera projection model.
    :param pipeline: Running RealSense pipeline.
    """
    hits, edges, errors = [], [], []
    pose_count = 0
    jitter = float('inf')
    annotated = None
    for _ in range(args.frames):
        image, _, _, _ = read_color(pipeline)

        try:
            pixels, edge = detect(detector, image, args.id)
            hits.append(pixels)
            edges.append(edge)
            annotated = image
            polygon = np.rint(pixels).astype(np.int32)
            cv2.polylines(annotated, [polygon], True, (0, 255, 0), 2)

            for index, pixel in enumerate(polygon):
                cv2.putText(annotated, str(index), tuple(pixel + [4, -4]),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

            if edge < args.min_edge_px:
                continue
            _, error = estimate_pose(model, pixels, args.size, args.max_error_px)
            errors.append(error)
            pose_count += 1
        except ValueError:
            continue
    print(f'Four corners: {len(hits)}/{args.frames}; usable poses: {pose_count}/{args.frames}')

    if hits:
        jitter = np.max(np.linalg.norm(np.asarray(hits) - np.mean(hits, axis=0), axis=2))
        print(f'Minimum shortest edge: {min(edges):.1f} px; '
              f'maximum corner jitter: {jitter:.2f} px')
    if errors:
        print(f'Maximum reprojection RMS: {max(errors):.2f} px')
    if args.image:
        # Keep a raw frame for troubleshooting if the tag never decoded.
        preview = image if annotated is None else annotated
        # Reserve the filename first so an existing image is never overwritten.
        with args.image.open('xb') as destination:
            ok, encoded = cv2.imencode('.png', preview)
            if not ok:
                raise RuntimeError('Could not encode detection image')
            destination.write(encoded.tobytes())
        print(f'Saved {"raw" if annotated is None else "annotated"} frame to {args.image}')
    return 0 if pose_count / args.frames >= 0.90 and jitter <= 2.0 else 2


PREVIEW_WINDOW = 'RealSense calibration preview'


def preview_action(args, detector, pipeline, node):
    """
    Show the collector's color stream until the operator captures or quits.

    :param args: Parsed command-line settings.
    :param detector: AprilTag detector.
    :param pipeline: Running RealSense pipeline.
    :param node: ROS node that processes incoming transforms.
    """
    while rclpy.ok():
        rclpy.spin_once(node, timeout_sec=0)
        image, _, _, _ = read_color(pipeline)
        try:
            corners, edge = detect(detector, image, args.id)
            color = (0, 200, 0) if edge >= args.min_edge_px else (0, 180, 255)
            polygon = np.rint(corners).astype(np.int32)
            cv2.polylines(image, [polygon], True, color, 4)
            label = f'Tag {args.id} | shortest edge {edge:.1f} px'
        except ValueError:
            color = (80, 80, 255)
            label = f'Tag {args.id} not detected'

        # Scale only the displayed copy. Detection and calibration use full resolution.
        if image.shape[1] > 1200:
            scale = 1200 / image.shape[1]
            image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        cv2.rectangle(image, (0, 0), (image.shape[1], 66), (20, 20, 20), -1)
        cv2.putText(image, label, (12, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.64, color, 2)
        cv2.putText(image, 'Enter: capture when stopped   Q: finish', (12, 53),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.60, (255, 255, 255), 1)
        cv2.imshow(PREVIEW_WINDOW, image)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == ord('Q') or key == 27:
            return 'q'
        if cv2.getWindowProperty(PREVIEW_WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            return 'q'
        if key == 10 or key == 13:
            return ''
    return 'q'


def lookup(node, buffer, args, stamp_ns):
    """
    Look up the stored gripper pose at the time the camera captured the image.

    :param node: ROS node that processes incoming transforms.
    :param buffer: Recent transforms from ROS.
    :param args: Parsed command-line settings.
    :param stamp_ns: Image time in the robot clock, in nanoseconds.
    """
    deadline = time.monotonic() + 1.0
    while rclpy.ok():
        try:
            # TF returns the gripper pose in base coordinates at the image time.
            robot_pose_time = Time(nanoseconds=stamp_ns)
            msg = buffer.lookup_transform(args.base, args.gripper, robot_pose_time)
            translation = msg.transform.translation
            quaternion = msg.transform.rotation
            xyz_m = [translation.x, translation.y, translation.z]
            xyzw = [quaternion.x, quaternion.y, quaternion.z, quaternion.w]
            rotation = Rotation.from_quat(xyzw).as_matrix()
            return transform(rotation, xyz_m)

        except TransformException as error:
            if time.monotonic() >= deadline:
                raise ValueError(
                    f'TF unavailable at color timestamp {stamp_ns}: {error}'
                ) from error
            rclpy.spin_once(node, timeout_sec=0.025)
    raise KeyboardInterrupt


def burst(args, detector, model, pipeline, sdk, node, buffer, offset_ns=0):
    """
    Pair each of 12 fresh frames with TF and check stationarity around the burst.

    :param args: Parsed command-line settings.
    :param detector: AprilTag detector.
    :param model: Camera projection model.
    :param pipeline: Running RealSense pipeline.
    :param sdk: RealSense Python library.
    :param node: ROS node that processes incoming transforms.
    :param buffer: Recent transforms from ROS.
    :param offset_ns: Station clock minus laptop clock, in nanoseconds.
    """
    # Only use fresh frames after the operator signals that the robot is stopped.
    stationary_since = time.time_ns()
    samples = []
    allowed = (sdk.timestamp_domain.global_time, sdk.timestamp_domain.system_time)
    deadline = time.monotonic() + 8.0
    while len(samples) < 12:
        if time.monotonic() >= deadline:
            raise ValueError('Timed out collecting 12 fresh synchronized frames')
        # Drain TF while waiting, including the queue accumulated at the input prompt.
        for _ in range(5):
            rclpy.spin_once(node, timeout_sec=0)
        image, stamp, domain, received = read_color(pipeline)
        if domain not in allowed or not -20_000_000 <= received - stamp <= 200_000_000:
            raise ValueError('Color timestamp is outside host clock window; warm up and retry')
        if stamp < stationary_since + 100_000_000 or (
                samples and stamp <= samples[-1]['image_stamp_ns']):
            continue
        pixels, edge, camera_to_tag, error = observe(args, detector, model, image)
        # Translate the laptop's image timestamp into the TF publisher's clock.
        robot_pose_time_ns = stamp + offset_ns
        base_to_gripper = lookup(node, buffer, args, robot_pose_time_ns)
        samples.append({
            'image_stamp_ns': stamp, 'tf_query_stamp_ns': robot_pose_time_ns,
            'received_stamp_ns': received,
            'timestamp_domain': str(domain), 'corners_px': pixels.tolist(),
            'shortest_edge_px': edge, 'reprojection_rms_px': error,
            'T_camera_tag': camera_to_tag.tolist(), 'T_base_gripper': base_to_gripper.tolist(),
        })

    # Check robot motion just before and after the sampled images as well.
    robot_poses = [np.asarray(item['T_base_gripper']) for item in samples]
    for stamp in (samples[0]['tf_query_stamp_ns'] - 100_000_000,
                  samples[-1]['tf_query_stamp_ns'] + 100_000_000):
        robot_poses.append(lookup(node, buffer, args, stamp))
    travel, rotation = maximum_spread(robot_poses)
    if travel > 0.001 or rotation > 0.5:
        raise ValueError(f'Robot moved during capture ({travel:.4f} m, {rotation:.2f} deg)')
    # A steady robot should also produce steady image corners and tag poses.
    pixels = np.array([item['corners_px'] for item in samples])
    jitter = float(np.max(np.linalg.norm(pixels - pixels.mean(axis=0), axis=2)))
    if jitter > 2.0:
        raise ValueError(f'Corners moved {jitter:.2f} px during stationary capture')
    tag_poses = [np.asarray(item['T_camera_tag']) for item in samples]
    distance, angle = maximum_spread(tag_poses)
    if distance > args.max_translation_m or angle > args.max_rotation_deg:
        raise ValueError(f'Tag pose unstable during capture ({distance:.4f} m, {angle:.2f} deg)')
    return samples, jitter, [travel, rotation], [distance, angle]


def save_report(path, report):
    """
    Replace the session file atomically after each accepted observation.

    :param path: Destination JSON path.
    :param report: Calibration session data to write.
    """
    with NamedTemporaryFile('w', dir=path.parent, delete=False) as temporary:
        temp_path = Path(temporary.name)
        try:
            json.dump(report, temporary, indent=2, allow_nan=False)
            temporary.write('\n')
            temporary.flush()
            temp_path.replace(path)
        finally:
            temp_path.unlink(missing_ok=True)


def repeat_comparison(observations, robot, tag):
    """
    Compare a return capture with the nearest accepted robot pose.

    :param observations: Accepted calibration observations.
    :param robot: Current gripper pose in the robot base frame.
    :param tag: Current tag pose in the camera frame.
    """
    matches = []
    for index, old in enumerate(observations, start=1):
        distance, angle = separation(robot, np.asarray(old['T_base_gripper']))
        if distance < 0.03 and angle < 10:
            matches.append((distance / 0.03 + angle / 10, index, distance, angle))
    if not matches:
        return None

    _, index, distance, angle = min(matches)
    old_tag = np.asarray(observations[index - 1]['T_camera_tag'])
    tag_distance, tag_angle = separation(tag, old_tag)
    return {
        'status': 'repeat_saved',
        'reference_pose': index, 'pose_count': len(observations),
        'close_return': distance <= 0.005 and angle <= 2,
        'tcp_change_mm': distance * 1000, 'tcp_change_deg': angle,
        'tag_change_mm': tag_distance * 1000, 'tag_change_deg': tag_angle,
    }


def capture_observation(args, detector, model, pipeline, sdk, node, buffer, probe):
    """
    Check timing and summarize one stationary capture for the report.

    :param args: Parsed command-line settings.
    :param detector: AprilTag detector.
    :param model: Camera projection model.
    :param pipeline: Running RealSense pipeline.
    :param sdk: RealSense Python library.
    :param node: ROS node that processes incoming transforms.
    :param buffer: Recent transforms from ROS.
    :param probe: Optional connection to query the station clock.
    """
    # Measure the station clock on both sides of the burst to catch drift.
    offset, round_trip = clock_offset(probe) if probe is not None else (0, 0)
    samples, jitter, robot_spread, tag_spread = burst(
        args, detector, model, pipeline, sdk, node, buffer, offset)
    end_offset, end_round_trip = clock_offset(probe) if probe is not None else (0, 0)
    if abs(end_offset - offset) > 15_000_000:
        raise ValueError('Station clock offset changed during capture; retry once stable')

    # Reduce each burst to one robot pose and one tag pose for mount fitting.
    robot = average([np.asarray(item['T_base_gripper']) for item in samples])
    tag = average([np.asarray(item['T_camera_tag']) for item in samples])
    observation = {
        'station_minus_laptop_ns': offset,
        'station_minus_laptop_after_ns': end_offset,
        'clock_round_trip_ns': [round_trip, end_round_trip],
        'corner_jitter_px': jitter, 'robot_spread_m_deg': robot_spread,
        'tag_spread_m_deg': tag_spread, 'samples': samples,
        'T_base_gripper': robot.tolist(), 'T_camera_tag': tag.tolist(),
    }
    return observation, robot, tag


def check_calibration(args, observations, gripper_tag):
    """
    Use the chosen mount method and check the result against the last pose.

    :param args: Parsed command-line settings.
    :param observations: Accepted calibration observations.
    :param gripper_tag: Measured tag pose in the gripper frame.
    """
    tag_size_m = args.size
    translation_limit = args.max_translation_m
    rotation_limit = args.max_rotation_deg
    if args.solve_mount:
        return evaluate_unknown_mount(observations, tag_size_m, translation_limit, rotation_limit)

    # With a measured mount, solve each synchronized frame before averaging.
    observation = observations[-1]
    camera_estimates = []
    for sample in observation['samples']:
        base_to_gripper = np.asarray(sample['T_base_gripper'])
        camera_to_tag = np.asarray(sample['T_camera_tag'])
        base_to_camera = fixed_camera(base_to_gripper, gripper_tag, camera_to_tag)
        camera_estimates.append(base_to_camera)
    observation['T_base_camera'] = average(camera_estimates).tolist()
    return evaluate(observations, gripper_tag, tag_size_m, translation_limit, rotation_limit)


def collect(args, detector, model, pipeline, sdk, camera_info, node, buffer, probe):
    """
    Record independent stationary observations and evaluate a held-out pose.

    :param args: Parsed command-line settings.
    :param detector: AprilTag detector.
    :param model: Camera projection model.
    :param pipeline: Running RealSense pipeline.
    :param sdk: RealSense Python library.
    :param camera_info: Camera settings and intrinsics for the report.
    :param node: ROS node that processes incoming transforms.
    :param buffer: Recent transforms from ROS.
    :param probe: Optional connection to query the station clock.
    """
    gripper_tag = None
    if not args.solve_mount:
        gripper_tag = transform(Rotation.from_quat(args.mount_quat).as_matrix(), args.mount_xyz)
    observations = []
    report = {
        'convention': 'T_parent_child maps child coordinates into parent',
        'units': {'translation': 'm', 'spread_rotation': 'deg', 'timestamp': 'Unix ns'},
        'mount_confirmed_fixed_by_operator': args.fixed_confirmed,
        'station_clock_ssh': args.station_clock,
        'base_frame': args.base, 'gripper_frame': args.gripper,
        'camera_optical_frame': args.camera_frame, 'tag_frame': f'apriltag_{args.id}',
        'tag_family': args.family, 'tag_id': args.id, 'tag_side_m': args.size,
        'tag_size_provisional': args.size_provisional, 'color_stream': camera_info,
        'mount_method': 'fit_from_poses' if args.solve_mount else 'measured',
        'limits': {'shortest_edge_px': args.min_edge_px, 'reprojection_px': args.max_error_px,
                   'translation_m': args.max_translation_m, 'rotation_deg': args.max_rotation_deg},
        'observations': observations, 'rejected_captures': [],
        'repeatability_checks': [],
        'result': {'status': 'insufficient_poses', 'pose_count': 0},
    }
    if gripper_tag is not None:
        report['T_gripper_tag'] = gripper_tag.tolist()
    # Reserve a new report so a previous calibration cannot be overwritten.
    with args.output.open('x') as destination:
        json.dump(report, destination, indent=2)
    if args.preview:
        cv2.namedWindow(PREVIEW_WINDOW, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(PREVIEW_WINDOW, 960, 540)
        print('Click the preview window. Enter captures a stationary pose. Q finishes.')
    while rclpy.ok():
        try:
            if args.preview:
                action = preview_action(args, detector, pipeline, node)
            else:
                action = input('Enter to capture a stationary pose; q to finish: ').strip().lower()
        except EOFError:
            break
        if action == 'q':
            break
        if action:
            continue
        try:
            observation, robot, tag = capture_observation(
                args, detector, model, pipeline, sdk, node, buffer, probe)
            # A near repeat measures repeatability and stays out of the fit.
            repeat = repeat_comparison(observations, robot, tag)
            if repeat is not None:
                if not args.record_repeats:
                    raise ValueError('Pose too similar to an accepted pose (need 3 cm or 10 deg)')
                repeat['observation'] = observation
                report['repeatability_checks'].append(repeat)
                save_report(args.output, report)
                print(json.dumps({key: value for key, value in repeat.items()
                                  if key != 'observation'}, indent=2))
                continue

            observations.append(observation)
            result = check_calibration(args, observations, gripper_tag)
            if args.size_provisional and result['status'] == 'checks_passed_lab_review_required':
                result['status'] = 'checks_passed_size_provisional'
                result.pop('preview_xyzw')
            report['result'] = result
            print(json.dumps(report['result'], indent=2))
        except (ValueError, cv2.error) as error:
            print(f'Capture rejected: {error}')
            report['rejected_captures'].append({'time_ns': time.time_ns(), 'reason': str(error)})
        save_report(args.output, report)
    if report['result']['status'] != 'checks_passed_lab_review_required':
        return 2

    # Print an opt-in visualization command using a separate child frame.
    result = report['result']
    xyz = np.asarray(result['T_base_camera'])[:3, 3]
    command = ['ros2', 'run', 'tf2_ros', 'static_transform_publisher']
    for name, number in zip(('x', 'y', 'z', 'qx', 'qy', 'qz', 'qw'),
                            [*xyz, *result['preview_xyzw']]):
        command.extend([f'--{name}', f'{number:.10f}'])
    command.extend(['--frame-id', args.base, '--child-frame-id', args.camera_frame])
    print('After lab review, preview in TF with:')
    print(shlex.join(command))
    return 0


def main():
    """Open the selected RealSense and run the requested operation."""
    try:
        args, detector = arguments()
        if getattr(args, 'preview', False) and not (
                os.environ.get('DISPLAY') or os.environ.get('WAYLAND_DISPLAY')):
            raise RuntimeError('--preview needs a desktop session on the camera laptop')
        import pyrealsense2 as sdk

        context = sdk.context()
        devices = context.query_devices()
        serials = [device.get_info(sdk.camera_info.serial_number) for device in devices]
        if args.serial not in serials:
            detected = ', '.join(serials) if serials else 'none'
            raise RuntimeError(
                f'RealSense serial {args.serial} is unavailable (detected: {detected})'
            )
        pipeline = sdk.pipeline(context)
        config = sdk.config()
        config.enable_device(args.serial)
        config.enable_stream(sdk.stream.color, args.width, args.height, sdk.format.bgr8, args.fps)
        if args.mode == 'depth-check':
            config.enable_stream(sdk.stream.depth, 848, 480, sdk.format.z16, args.fps)
        profile = pipeline.start(config)
        try:
            stream = profile.get_stream(sdk.stream.color).as_video_stream_profile()
            intrinsics = stream.get_intrinsics()
            model = ColorModel(sdk, intrinsics)
            information = {
                'serial': args.serial, 'width': intrinsics.width, 'height': intrinsics.height,
                'fps': stream.fps(), 'K': model.matrix.tolist(),
                'distortion_model': str(intrinsics.model), 'coefficients': list(intrinsics.coeffs),
            }
            print(json.dumps(information, indent=2), flush=True)
            if args.mode == 'depth-check':
                return run_depth_check(args, detector, model, pipeline, sdk)
            if args.mode == 'detect':
                return detection_check(args, detector, model, pipeline)
            with rclpy.init(args=[]):
                node = rclpy.create_node('fixed_camera_calibration')
                try:
                    buffer = Buffer(cache_time=Duration(seconds=10))
                    listener = TransformListener(buffer, node, spin_thread=False)
                    try:
                        connection = (start_clock_probe(args.station_clock)
                                      if args.station_clock else nullcontext())
                        with connection as probe:
                            try:
                                if probe is not None:
                                    if read_reply(probe, 60) != b'ready':
                                        raise ValueError('Unexpected reply from station clock')
                                    offset, delay = clock_offset(probe)
                                    print(f'Station clock offset: {offset / 1e9:+.3f} s '
                                          f'(round trip {delay / 1e6:.1f} ms)')
                                return collect(args, detector, model, pipeline, sdk, information,
                                               node, buffer, probe)
                            finally:
                                if probe is not None:
                                    probe.terminate()
                    finally:
                        listener.unregister()
                finally:
                    node.destroy_node()
        finally:
            pipeline.stop()
            if getattr(args, 'preview', False):
                cv2.destroyAllWindows()
    except (ImportError, OSError, RuntimeError, ValueError, cv2.error) as error:
        print(f'Calibration stopped: {error}', file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


# END_CITATION [1]
