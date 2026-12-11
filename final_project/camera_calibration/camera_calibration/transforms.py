# BEGIN_CITATION [1]
"""
Compute rigid transforms for the fixed-camera calibration.

A transform named T_parent_child maps child coordinates into parent
coordinates. Translations are in meters and axes are right-handed. This
module has no ROS interface.
"""

from itertools import combinations

import numpy as np
from scipy.spatial.transform import Rotation


def transform(rotation, translation):
    """
    Build a homogeneous transform from a rotation and translation.

    :param rotation: 3 by 3 rotation matrix.
    :param translation: Three-component translation in meters.
    :returns: A 4 by 4 homogeneous transform.
    """
    matrix = np.eye(4)
    matrix[:3, :3] = rotation
    matrix[:3, 3] = translation
    return matrix


def inverse(matrix):
    """
    Invert a rigid transform using the transpose of its rotation.

    :param matrix: Rigid transform to invert.
    :returns: The transform that maps points in the opposite direction.
    """
    rotation = matrix[:3, :3].T
    return transform(rotation, -rotation @ matrix[:3, 3])


def point(matrix, xyz):
    """
    Convert a point from the child frame to the parent frame.

    :param matrix: Transform from child to parent.
    :param xyz: Point in child coordinates, in meters.
    :returns: The point in parent coordinates, in meters.
    """
    return matrix[:3, :3] @ xyz + matrix[:3, 3]


def separation(first, second):
    """
    Measure the difference between two poses.

    :param first: First rigid transform.
    :param second: Second rigid transform in the same frame.
    :returns: Translation distance in meters and relative rotation angle in degrees.
    """
    distance = np.linalg.norm(first[:3, 3] - second[:3, 3])
    relative = first[:3, :3].T @ second[:3, :3]
    return float(distance), float(np.degrees(Rotation.from_matrix(relative).magnitude()))


def maximum_spread(matrices):
    """
    Measure the largest pairwise disagreements.

    :param matrices: Rigid transforms in the same frame.
    :returns: Maximum translation distance in meters and rotation angle in degrees.
    """
    distances = [separation(a, b) for a, b in combinations(matrices, 2)]
    return np.max(distances, axis=0).tolist() if distances else [0.0, 0.0]


def average(matrices):
    """
    Average translations and rotations for a set of poses.

    :param matrices: Nonempty collection of transforms in the same frame.
    :returns: The mean rigid transform.
    """
    matrices = np.asarray(matrices)
    rotation = Rotation.from_matrix(matrices[:, :3, :3]).mean().as_matrix()
    return transform(rotation, matrices[:, :3, 3].mean(axis=0))


def fixed_camera(base_gripper, gripper_tag, camera_tag):
    """
    Compose the transform from the camera optical frame to the robot base.

    :param base_gripper: Gripper pose in the robot base frame.
    :param gripper_tag: Tag pose in the gripper frame.
    :param camera_tag: Tag pose in the camera frame.
    :returns: The camera pose in the robot base frame.
    """
    # Read right to left. Convert a camera point to tag, then gripper, then base.
    tag_to_camera = inverse(camera_tag)
    base_to_tag = base_gripper @ gripper_tag
    base_to_camera = base_to_tag @ tag_to_camera
    return base_to_camera


def known_point(base_camera, base_tag, camera_tag, tag_point):
    """
    Compare camera and robot estimates of the same known point.

    :param base_camera: Camera pose in the robot base frame.
    :param base_tag: Tag pose in the robot base frame from robot measurements.
    :param camera_tag: Tag pose in the camera frame.
    :param tag_point: Point in tag coordinates, in meters.
    :returns: A record of the point in each frame and the distance error in meters.
    """
    camera_xyz = point(camera_tag, tag_point)
    estimated = point(base_camera, camera_xyz)
    expected = point(base_tag, tag_point)
    return {
        'tag_xyz_m': tag_point.tolist(),
        'camera_xyz_m': camera_xyz.tolist(),
        'estimated_base_xyz_m': estimated.tolist(),
        'expected_base_xyz_m': expected.tolist(),
        'error_m': float(np.linalg.norm(estimated - expected)),
    }


def evaluate(observations, gripper_tag, size, translation_limit, rotation_limit):
    """
    Fit the camera pose and validate it using the final observation.

    :param observations: Records containing the estimated camera pose and paired gripper and tag
        poses.
    :param gripper_tag: Measured tag pose in the gripper frame.
    :param size: Tag side length in meters.
    :param translation_limit: Maximum accepted translation or point error in meters.
    :param rotation_limit: Maximum accepted angular disagreement in degrees.
    :returns: The validation status, pose spread, and fitted transform when enough poses are
        available.
    """
    estimates = [np.asarray(item['T_base_camera']) for item in observations]
    result = {'pose_count': len(estimates), 'status': 'insufficient_poses'}
    if not estimates:
        return result
    distance, degrees = maximum_spread(estimates)
    result.update(max_pairwise_translation_m=distance, max_pairwise_rotation_deg=degrees)
    if len(estimates) < 4:
        return result

    # The last pose cannot improve the estimate it is used to check.
    fitted = average(estimates[:-1])
    holdout = observations[-1]
    # Check the decoded upper-right corner by mapping it to base two ways.
    base_to_tag = np.asarray(holdout['T_base_gripper']) @ gripper_tag
    camera_to_tag = np.asarray(holdout['T_camera_tag'])
    corner_in_tag = np.array([size / 2, size / 2, 0.0])
    point_check = known_point(fitted, base_to_tag, camera_to_tag, corner_in_tag)
    consistent = (distance <= translation_limit and degrees <= rotation_limit
                  and point_check['error_m'] <= translation_limit)
    result.update(
        status='checks_passed_lab_review_required' if consistent else 'inconsistent',
        T_base_camera=fitted.tolist(),
        holdout_point=point_check,
    )
    if consistent:
        result['preview_xyzw'] = Rotation.from_matrix(fitted[:3, :3]).as_quat().tolist()
    return result


# END_CITATION [1]
