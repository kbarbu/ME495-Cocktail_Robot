# BEGIN_CITATION [1]
"""
Detect AprilTag corners and estimate tag poses in RealSense color axes.

The calibration tools use the tag detector and the RealSense camera model
to turn image corners into camera-frame poses. This module has no ROS
interface.
"""

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .transforms import separation, transform


def tag_corners(size):
    """
    Return IPPE square corners, starting at the decoded tag top left.

    :param size: Tag side length between detection corners, in meters.
    :returns: Four 3D corners in tag coordinates, in meters.
    """
    # BEGIN_CITATION [17]
    # Keep the object points in the order OpenCV requires for IPPE_SQUARE.
    half = size / 2
    return np.array([[-half, half, 0], [half, half, 0],
                     [half, -half, 0], [-half, -half, 0]])
    # END_CITATION [17]


STANDARD41 = 'tagStandard41h12'
FAMILIES = ('16h5', '25h9', '36h10', '36h11', STANDARD41)


class Standard41Detector:
    """Adapt the reference Standard41 detector to the OpenCV corner order."""

    def __init__(self):
        """
        Initialize the detector with the Standard41 family.

        :raises RuntimeError: If the Ubuntu AprilTag binding is unavailable.
        """
        try:
            from apriltag import apriltag
        except ImportError as error:
            raise RuntimeError('tagStandard41h12 needs Ubuntu python3-apriltag') from error
        self.detector = apriltag(STANDARD41)
        self.tag_count = 2115

    def corners(self, gray, tag_id):
        """
        Find exact matches for the requested tag ID.

        :param gray: Grayscale camera image.
        :param tag_id: Decoded tag ID to match.
        :returns: A list of matching corner arrays ordered clockwise from the decoded top left.
        """
        matches = []
        for detection in self.detector.detect(gray):
            if detection['id'] == tag_id and detection['hamming'] == 0:
                matches.append(detection['lb-rb-rt-lt'][::-1].copy())
        return matches


def detector_for(family):
    """
    Create a detector for the requested AprilTag family.

    :param family: One of the supported AprilTag family names.
    :returns: The Standard41 wrapper or an OpenCV marker detector.
    """
    if family == STANDARD41:
        return Standard41Detector()
    # BEGIN_CITATION [18]
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, 'DICT_APRILTAG_' + family))
    parameters = cv2.aruco.DetectorParameters()
    parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    return cv2.aruco.ArucoDetector(dictionary, parameters)
    # END_CITATION [18]


def detect(detector, image, tag_id):
    """
    Return one matching tag detection and its shortest edge.

    :param detector: AprilTag detector.
    :param image: Color image in OpenCV BGR order.
    :param tag_id: Decoded tag ID to match.
    :returns: Four corner pixels and the shortest edge length in pixels.
    :raises ValueError: If there is no matching tag or more than one match.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if isinstance(detector, Standard41Detector):
        matches = detector.corners(gray, tag_id)
    else:
        # BEGIN_CITATION [18]
        corners, ids, _ = detector.detectMarkers(gray)
        # END_CITATION [18]
        matches = []
        if ids is not None:
            for index, detected_id in enumerate(ids.ravel()):
                if detected_id == tag_id:
                    matches.append(corners[index])
    if len(matches) != 1:
        raise ValueError(f'Expected one detection of tag {tag_id}, found {len(matches)}')
    pixels = matches[0].reshape(4, 2).astype(float)
    edges = np.linalg.norm(np.roll(pixels, -1, axis=0) - pixels, axis=1)
    return pixels, float(edges.min())


class ColorModel:
    """Project and unproject points using the native RealSense color model."""

    def __init__(self, sdk, intrinsics):
        """
        Store and validate the RealSense color camera intrinsics.

        :param sdk: RealSense Python library.
        :param intrinsics: Color stream intrinsics reported by RealSense.
        :raises ValueError: If the camera intrinsics or distortion model are unsupported.
        """
        self.sdk = sdk
        self.intrinsics = intrinsics
        self.matrix = np.array([[intrinsics.fx, 0, intrinsics.ppx],
                                [0, intrinsics.fy, intrinsics.ppy], [0, 0, 1]])
        if not np.isfinite(self.matrix).all() or min(intrinsics.fx, intrinsics.fy) <= 0:
            raise ValueError('Invalid RealSense color intrinsics')
        self.inverse_brown = intrinsics.model == sdk.distortion.inverse_brown_conrady
        if intrinsics.model not in (sdk.distortion.none, sdk.distortion.brown_conrady,
                                    sdk.distortion.modified_brown_conrady,
                                    sdk.distortion.inverse_brown_conrady):
            raise ValueError(f'Unsupported color distortion model {intrinsics.model}')

    def project(self, xyz):
        """
        Project camera-frame points into native color image pixels.

        :param xyz: An array of 3D points in the color optical frame.
        :returns: An array of color image pixel coordinates.
        """
        if self.inverse_brown:
            pixels = []
            for ray in xyz[:, :2] / xyz[:, 2:]:
                seed = ray * self.matrix.diagonal()[:2] + self.matrix[:2, 2]
                # Invert the SDK's deprojection for this model.

                def residual(pixel):
                    """Measure the normalized ray error for this pixel."""
                    return self.deproject(pixel) - ray
                pixels.append(least_squares(residual, seed, diff_step=0.001).x)
            return np.asarray(pixels)
        return np.asarray([self.sdk.rs2_project_point_to_pixel(self.intrinsics, p.tolist())
                           for p in xyz])

    def deproject(self, pixel):
        """
        Get a normalized color ray using the inverse Brown model.

        :param pixel: One color image pixel.
        :returns: The x and y components of a ray with z equal to one.
        """
        return np.asarray(self.sdk.rs2_deproject_pixel_to_point(
            self.intrinsics, pixel.tolist(), 1.0))[:2]

    def normalized(self, pixels):
        """
        Remove native lens distortion from the detected corners.

        :param pixels: An array of native color image pixels.
        :returns: Normalized ray coordinates with the z component implicit.
        :raises ValueError: If a pixel cannot be mapped to a normalized ray.
        """
        if self.inverse_brown:
            return np.asarray([self.deproject(pixel) for pixel in pixels])
        rays = []
        for pixel in pixels:
            seed = (pixel - self.matrix[:2, 2]) / self.matrix.diagonal()[:2]

            def residual(ray):
                """Measure the image error for this candidate ray."""
                return self.project(np.array([[ray[0], ray[1], 1.0]]))[0] - pixel

            fit = least_squares(residual, seed, jac='3-point', diff_step=0.001)
            if np.linalg.norm(fit.fun) > 0.05:
                raise ValueError('Could not undistort color corners')
            rays.append(fit.x)
        return np.asarray(rays)


def estimate_pose(model, pixels, size, max_error):
    """
    Estimate the tag pose and reject ambiguous planar solutions.

    :param model: RealSense color camera model.
    :param pixels: Four detected corner pixels in decoded corner order.
    :param size: Tag side length between detection corners, in meters.
    :param max_error: Maximum accepted reprojection error in pixels.
    :returns: The camera-frame tag transform and root-mean-square reprojection error in pixels.
    :raises ValueError: If the estimate is ambiguous, invalid, or exceeds the error limit.
    """
    # BEGIN_CITATION [17]
    # IPPE needs the physical detection square and undistorted image rays.
    tag_size_m = size
    corners = tag_corners(tag_size_m)
    normalized = model.normalized(pixels)
    _, rotations, translations, _ = cv2.solvePnPGeneric(
        corners, normalized, np.eye(3), None, flags=cv2.SOLVEPNP_IPPE_SQUARE)
    # END_CITATION [17]
    # Score candidates in native image pixels using the RealSense lens model.

    def residual(parameters):
        """Measure the corner reprojection error for this candidate pose."""
        xyz = Rotation.from_rotvec(parameters[:3]).apply(corners) + parameters[3:]
        return (model.project(xyz) - pixels).ravel()

    candidates = []
    for rotation, translation in zip(rotations, translations):
        if not np.isfinite(rotation).all() or not np.isfinite(translation).all():
            continue
        initial = np.r_[rotation.ravel(), translation.ravel()]
        # Keep the two IPPE branches distinct when checking planar ambiguity.
        rotation_matrix = Rotation.from_rotvec(initial[:3]).as_matrix()
        xyz = corners @ rotation_matrix.T + initial[3:]
        if np.min(xyz[:, 2]) > 0 and rotation_matrix[:, 2] @ initial[3:] < 0:
            rms = np.sqrt(np.mean(np.sum(residual(initial).reshape(4, 2)**2, axis=1)))
            candidates.append((float(rms), transform(rotation_matrix, initial[3:]), initial))
    candidates.sort(key=lambda candidate: candidate[0])
    if not candidates:
        raise ValueError('No front-facing tag pose in front of the camera')
    error, pose, initial = candidates[0]
    if len(candidates) > 1:
        other_error, other_pose, _ = candidates[1]
        distance, angle = separation(pose, other_pose)
        if other_error - error < 0.20 and (distance > 0.005 or angle > 4.0):
            raise ValueError('Planar pose ambiguous; use a more oblique view')
    # Refine the selected pose, then recheck visibility and reprojection error.
    fitted = least_squares(residual, initial, jac='3-point', diff_step=0.001)
    error = float(np.sqrt(np.mean(np.sum(fitted.fun.reshape(4, 2)**2, axis=1))))
    rotation_matrix = Rotation.from_rotvec(fitted.x[:3]).as_matrix()
    xyz = corners @ rotation_matrix.T + fitted.x[3:]
    if (error > max_error or np.min(xyz[:, 2]) <= 0
            or rotation_matrix[:, 2] @ fitted.x[3:] >= 0):
        raise ValueError(f'Invalid pose or high reprojection error ({error:.2f} px)')
    return transform(rotation_matrix, fitted.x[3:]), error


# END_CITATION [1]
