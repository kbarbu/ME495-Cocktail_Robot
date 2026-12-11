# BEGIN_CITATION [1]
"""
Compare a stationary AprilTag's color and depth measurements.

The calibrate depth-check command calls this diagnostic directly. It uses
RealSense frames and prints a JSON summary to the terminal. It has no ROS API.
"""

from collections import Counter
import json

import cv2
import numpy as np

from .vision import detect, estimate_pose


def intersect_tag_plane(points, center_ray):
    """
    Fit the tag surface and find where the camera ray meets it.

    :param points: Interior depth points in the color camera frame, in meters.
    :param center_ray: Ray through the tag center, scaled so its z component is 1.
    :returns: The center depth in meters, the camera-facing unit normal, and
        the root-mean-square distance of the points from the plane in meters.
    :raises ValueError: If the points do not describe a usable tag surface.
    """
    if len(points) < 12:
        raise ValueError('too few stereo points inside the tag')
    # Drop points whose depth is well outside the tag's local patch.
    median_depth = np.median(points[:, 2])
    points = points[np.abs(points[:, 2] - median_depth) < 0.05]
    if len(points) < 12:
        raise ValueError('too few stereo points on a common surface')

    center = points.mean(axis=0)
    _, spread, directions = np.linalg.svd(points - center, full_matrices=False)

    if spread[1] / np.sqrt(len(points)) < 0.003:
        raise ValueError('stereo samples do not span the tag face')
    normal = directions[-1]

    if normal @ center > 0:
        normal = -normal
    incidence = normal @ center_ray

    if abs(incidence) < 0.1:
        raise ValueError('stereo surface is nearly edge-on')
    depth = float((normal @ center) / incidence)
    rms = float(np.sqrt(np.mean(((points - center) @ normal)**2)))

    if depth <= 0 or rms > 0.008:
        raise ValueError('stereo points do not describe a clean tag surface')
    return depth, normal, rms


def read_tag_surface(sdk, pointcloud, depth, color, corners, model):
    """
    Fit the tag surface from depth points inside its color image outline.

    :param sdk: RealSense Python library.
    :param pointcloud: RealSense point-cloud object used to map depth to color.
    :param depth: Depth frame from the synchronized frame set.
    :param color: Color frame from the synchronized frame set.
    :param corners: Four detected tag corners in color image pixels.
    :param model: Color camera projection model.
    :returns: The center depth in meters, the camera-facing unit normal, and
        the root-mean-square distance of the points from the plane in meters.
    :raises ValueError: If the depth points do not describe a usable tag surface.
    """
    # Map the depth points into the color image using the SDK's camera model.
    pointcloud.map_to(color)
    cloud = pointcloud.calculate(depth)
    vertices = np.asarray(cloud.get_vertices()).view(np.float32).reshape(-1, 3)
    uv = np.asarray(cloud.get_texture_coordinates()).view(np.float32).reshape(-1, 2)
    uv = uv * [color.get_width(), color.get_height()]
    if not np.isfinite(uv).all():
        valid = np.isfinite(uv).all(axis=1)
        uv, vertices = uv[valid], vertices[valid]

    # Keep the middle of the face so edges do not mix with the background.
    # BEGIN_CITATION [19]
    square = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])
    mapping = cv2.getPerspectiveTransform(np.float32(corners), square)
    grid = cv2.perspectiveTransform(uv[None, :, :], mapping)[0]
    # END_CITATION [19]
    inside = np.all((grid > 0.18) & (grid < 0.82), axis=1) & (vertices[:, 2] > 0)
    xyz = vertices[inside]
    extrinsics = depth.profile.get_extrinsics_to(color.profile)
    rotation = np.array(extrinsics.rotation).reshape(3, 3, order='F')
    xyz = xyz @ rotation.T + extrinsics.translation

    # BEGIN_CITATION [19]
    center_pixel = cv2.perspectiveTransform(
        np.float32([[[0.5, 0.5]]]), np.linalg.inv(mapping))[0, 0]
    # END_CITATION [19]
    ray = np.r_[model.normalized(center_pixel[None, :])[0], 1.0]
    return intersect_tag_plane(xyz, ray)


def run_depth_check(args, detector, model, pipeline, sdk):
    """
    Measure tag depth from color and stereo frames and print a JSON summary.

    :param args: Command-line settings for the tag, frame count, and thresholds.
    :param detector: AprilTag detector.
    :param model: Color camera projection model.
    :param pipeline: Running RealSense pipeline with color and depth enabled.
    :param sdk: RealSense Python library.
    :returns: Exit code 0 if at least one paired measurement succeeded, or 2 otherwise.
    """
    pointcloud = sdk.pointcloud()
    stereo_z = []
    rgb_z = []
    differences = []
    angles = []
    plane_errors = []
    rejected = Counter()
    # Let both cameras settle before comparing the synchronized framesets.
    for _ in range(15):
        pipeline.wait_for_frames(3000)
    for _ in range(args.frames):
        frames = pipeline.wait_for_frames(3000)
        color = frames.get_color_frame()
        depth = frames.get_depth_frame()
        if not color or not depth:
            rejected['camera frameset missing color or depth'] += 1
            continue
        try:
            corners, edge = detect(detector, np.asanyarray(color.get_data()), args.id)
            if edge < args.min_edge_px:
                raise ValueError('tag below minimum edge length')
        except ValueError as error:
            rejected[str(error)] += 1
            continue

        surface = None
        try:
            surface = read_tag_surface(sdk, pointcloud, depth, color, corners, model)
            stereo_z.append(surface[0])
            plane_errors.append(surface[2])
        except ValueError as error:
            rejected[str(error)] += 1
        try:
            rgb_pose, _ = estimate_pose(model, corners, args.size, args.max_error_px)
        except ValueError as error:
            rejected[str(error)] += 1
            continue
        rgb_z.append(float(rgb_pose[2, 3]))
        if surface is not None:
            z, normal, _ = surface
            differences.append(float(rgb_pose[2, 3] - z))
            cosine = np.clip(rgb_pose[:3, 2] @ normal, -1, 1)
            angles.append(float(np.degrees(np.arccos(cosine))))

    summary = {
        'frame_count': args.frames, 'stereo_surface_count': len(stereo_z),
        'rgb_pose_count': len(rgb_z), 'paired_count': len(differences),
        'rejection_reasons': dict(rejected),
    }
    if stereo_z:
        summary['stereo_center_z_m'] = float(np.median(stereo_z))
        summary['stereo_center_z_spread_mm'] = float(np.ptp(stereo_z) * 1000)
        summary['stereo_plane_rms_mm'] = float(np.median(plane_errors) * 1000)
    if rgb_z:
        summary['rgb_center_z_m'] = float(np.median(rgb_z))
        summary['rgb_center_z_spread_mm'] = float(np.ptp(rgb_z) * 1000)
    if differences:
        summary['rgb_minus_stereo_z_median_mm'] = float(np.median(differences) * 1000)
        summary['rgb_stereo_normal_angle_median_deg'] = float(np.median(angles))
    print(json.dumps(summary, indent=2))
    return 0 if differences else 2


# END_CITATION [1]
