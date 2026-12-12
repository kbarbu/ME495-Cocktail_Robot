# BEGIN_CITATION [1]
"""
Estimate the fixed camera pose and unknown tag mount for the drink-making robot.

The calibration CLI calls this module with paired gripper and tag poses. The
module performs the fit and validation locally and has no ROS interface.
"""

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from .transforms import fixed_camera, inverse, known_point, maximum_spread, separation, transform


MIN_POSES = 6


def evaluate_unknown_mount(observations, size, translation_limit, rotation_limit):
    """
    Fit the camera and tag mount on five or more poses and verify the last pose.

    :param observations: Paired gripper poses in the base frame and tag poses in
        the camera frame. The last observation is reserved for validation.
    :param size: Tag side length between detection corners, in meters.
    :param translation_limit: Maximum accepted translation or point error in meters.
    :param rotation_limit: Maximum accepted orientation error in degrees.
    :returns: The fit status, plus the transforms and validation errors if the
        solver produced a finite result.
    """
    result = {'pose_count': len(observations), 'status': 'insufficient_poses'}
    if len(observations) < MIN_POSES:
        return result

    robots = [np.asarray(item['T_base_gripper']) for item in observations]
    tags = [np.asarray(item['T_camera_tag']) for item in observations]
    # Check that the training poses rotate about at least two independent axes.
    first_rotation = robots[0][:3, :3]
    relative_rotations = [first_rotation.T @ pose[:3, :3] for pose in robots[:-1]]
    rotation_vectors = Rotation.from_matrix(relative_rotations).as_rotvec(degrees=True)
    rotation_spread = np.linalg.svd(rotation_vectors, compute_uv=False)
    result['training_rotation_singular_values_deg'] = rotation_spread.tolist()
    if rotation_spread[1] < 10:
        result['status'] = 'need_more_wrist_rotation'
        return result

    # BEGIN_CITATION [16]
    # OpenCV calibrateRobotWorldHandEye input and output frame conventions.
    # G M = C A. OpenCV solves A X = Z G, where X = inverse(M) and Z = inverse(C).
    # G maps gripper coordinates into base and A maps tag coordinates into camera.
    try:
        # BEGIN_CITATION [20]
        # Shah's robot-world/hand-eye method, selected by the OpenCV flag below.
        tag_gripper_rotation, tag_gripper_xyz, camera_base_rotation, camera_base_xyz = (
            cv2.calibrateRobotWorldHandEye(
                [pose[:3, :3] for pose in tags[:-1]], [pose[:3, 3:4] for pose in tags[:-1]],
                [pose[:3, :3] for pose in robots[:-1]], [pose[:3, 3:4] for pose in robots[:-1]],
                method=cv2.CALIB_ROBOT_WORLD_HAND_EYE_SHAH,
            )
        )
        # END_CITATION [20]
    except cv2.error as error:
        result.update(status='mount_fit_failed', reason=str(error))
        return result
    gripper_tag = inverse(transform(tag_gripper_rotation, tag_gripper_xyz.ravel()))
    base_camera = inverse(transform(camera_base_rotation, camera_base_xyz.ravel()))
    # END_CITATION [16]
    if not np.isfinite(gripper_tag).all() or not np.isfinite(base_camera).all():
        result.update(status='mount_fit_failed', reason='Nonfinite transform')
        return result

    estimates = [fixed_camera(robot, gripper_tag, tag) for robot, tag in zip(robots, tags)]
    distance, degrees = maximum_spread(estimates)
    residuals = [separation(base_camera, estimate) for estimate in estimates]
    max_distance, max_degrees = np.max(residuals, axis=0).tolist()
    check = known_point(base_camera, robots[-1] @ gripper_tag, tags[-1],
                        np.array([size / 2, size / 2, 0.0]))
    passed = (max(distance, max_distance, check['error_m']) <= translation_limit
              and max(degrees, max_degrees) <= rotation_limit)
    result.update(
        status='checks_passed_lab_review_required' if passed else 'inconsistent',
        training_pose_count=len(robots) - 1, holdout_pose_number=len(robots),
        T_gripper_tag=gripper_tag.tolist(), T_base_camera=base_camera.tolist(),
        T_base_camera_per_pose=[estimate.tolist() for estimate in estimates],
        max_pairwise_translation_m=distance, max_pairwise_rotation_deg=degrees,
        max_fit_translation_m=max_distance, max_fit_rotation_deg=max_degrees,
        holdout_camera_residual_m_deg=list(residuals[-1]), holdout_point=check,
    )
    if passed:
        result['preview_xyzw'] = Rotation.from_matrix(base_camera[:3, :3]).as_quat().tolist()
    return result


# END_CITATION [1]
