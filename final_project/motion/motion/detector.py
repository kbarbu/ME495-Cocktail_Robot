"""
Locate objects with a RealSense camera and YOLO in the robot base frame.

YOLO finds each object in the color image. The pixel is then converted to a 3D
point using the aligned depth image and the camera-to-base transform from
calibration.json. Positions are collected over several frames and 'averaged', so
single-frame noise does not matter.

How each object is located:
    Cup: a smoothed ellipse is fitted to the rim, and its depth is read from a
        plane fitted along the rim.
    Bottle: the blue painter's tape marks the point to measure. The color of the
        tape band at the bottom of the bottle gives its name.
    Anything else: the center of its YOLO box.

Usage:
    from motion.detector import Detector

    det = Detector()
    positions = det.get_positions()
    # {'Cup': (0.47, 0.10, 0.08), 'Bottle_Pink': (0.28, 0.42, 0.13), ...}
    det.close()

Positions are (x, y, z) in meters in the robot base frame.

"""

from collections import Counter
import json
from pathlib import Path
import time

import cv2 as cv
import numpy as np
import pyrealsense2 as rs
from ultralytics import YOLO

HERE = Path(__file__).parent
# blue painter's tape, HSV (low, high)
BLUE = ((95, 70, 50), (130, 255, 255))
# Tape band at the bottom of each bottle
# OpenCV HSV (hue 0-179, sat 0-255, val 0-255), low and high.
# Pink (H 177-178  S 140-165  V 180-200)
# Red (H 1-4  S 180-220  V 150-175)
# Yellow (H 31-32  S 105-120  V 140-165)
# Blue (H 106-110  S 150-175  V 105-130)
# Gray has no range: a bottle with no band is Gray.
BAND_COLORS = {
    'Pink': ((168, 100, 120), (179, 255, 255)),
    'Red': ((0, 120, 100), (9, 255, 255)),
    'Yellow': ((22, 70, 100), (42, 255, 255)),
    'Blue': ((100, 100, 50), (125, 255, 255)),
}
# The band is in the bottom part of the bottle's box:
BAND_TOP, BAND_BOTTOM = 0.13, 0.04
# m: bottles further apart than this in x are different bottles
BOTTLE_SPACING = 0.08
# frames an object must be seen in to be reported
MIN_SAMPLES = 20
# how far edge points may stray from the fitted rim ellipse (fraction of its radius)
MAX_RESIDUAL = 0.15


def median_depth(depth_m, u, v, half=5):
    """
    Median of the valid depths in a small window around a pixel.

    Args:
    ----
    depth_m (np.ndarray): depth image in meters, shape (H, W). 0 means no reading.
    u (int): pixel column of the window center.
    v (int): pixel row of the window center.
    half (int): half-width of the square window, in pixels.

    Returns
    -------
    float: median depth in meters, or 0.0 if the window has no valid depth.

    """
    patch = depth_m[max(v - half, 0):v + half + 1, max(u - half, 0):u + half + 1]
    valid = patch[patch > 0]
    return float(np.median(valid)) if valid.size else 0.0


def tape_center(img, x1, y1, x2, y2):
    """
    Find the blue painter's tape inside a bottle's YOLO box.

    Args:
    ----
    img (np.ndarray): full BGR color image.
    x1 (float): left edge of the YOLO box, in pixels.
    y1 (float): top edge of the YOLO box, in pixels.
    x2 (float): right edge of the YOLO box, in pixels.
    y2 (float): bottom edge of the YOLO box, in pixels.

    Returns
    -------
    tuple: ((u, v), (x, y, w, h)), the tape center and its bounding rect or None.

    """
    x1 = max(int(x1), 0)
    y1 = max(int(y1), 0)
    hsv = cv.cvtColor(img[y1:int(y2), x1:int(x2)], cv.COLOR_BGR2HSV)
    mask = cv.inRange(hsv, np.array(BLUE[0]), np.array(BLUE[1]))
    mask = cv.morphologyEx(mask, cv.MORPH_OPEN, np.ones((3, 3), np.uint8))
    cs, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    best = None
    for c in cs:
        x, y, w, h = cv.boundingRect(c)
        if (
            w * h > 100
            and 1.5 < w / h < 2.7
            and cv.contourArea(c) > 0.7 * w * h
            and (best is None or w * h > best[2] * best[3])
        ):
            best = (x, y, w, h)
    if best is None:
        return None
    rect = (x1 + best[0], y1 + best[1], best[2], best[3])
    return (rect[0] + rect[2] // 2, rect[1] + rect[3] // 2), rect


def band_roi(x1, y1, x2, y2):
    """
    Pixel rect of the strip at the bottom of a bottle's box where the band is.

    Args:
    ----
    x1 (float): left edge of the YOLO box, in pixels.
    y1 (float): top edge of the YOLO box, in pixels.
    x2 (float): right edge of the YOLO box, in pixels.
    y2 (float): bottom edge of the YOLO box, in pixels.

    Returns
    -------
    tuple: (left, top, right, bottom) of the strip, in full-image pixels.

    """
    x1, y1, x2, y2 = max(int(x1), 0), max(int(y1), 0), int(x2), int(y2)
    bh = y2 - y1
    return x1, max(int(y2 - BAND_TOP * bh), 0), x2, max(int(y2 - BAND_BOTTOM * bh), 0)


def band_color(img, x1, y1, x2, y2):
    """
    Color name of the tape band.

    Args:
    ----
    img (np.ndarray): full BGR color image.
    x1 (float): left edge of the YOLO box, in pixels.
    y1 (float): top edge of the YOLO box, in pixels.
    x2 (float): right edge of the YOLO box, in pixels.
    y2 (float): bottom edge of the YOLO box, in pixels.

    Returns
    -------
    str: 'Pink', 'Red', 'Yellow', or 'Blue' or 'Gray' if none is found.

    """
    bx1, by1, bx2, by2 = band_roi(x1, y1, x2, y2)
    bw = bx2 - bx1
    roi = img[by1:by2, bx1:bx2]
    if roi.size == 0:
        return 'Gray'
    hsv = cv.cvtColor(roi, cv.COLOR_BGR2HSV)
    best, best_area = 'Gray', 0
    for name, (lo, hi) in BAND_COLORS.items():
        mask = cv.inRange(hsv, np.array(lo), np.array(hi))
        # bridge gaps in the band
        mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, np.ones((1, 9), np.uint8))
        n, _, stats, _ = cv.connectedComponentsWithStats(mask)
        for i in range(1, n):
            x, y, w, h, area = stats[i]
            if w >= 0.45 * bw and w >= 2 * h and area > best_area:
                best, best_area = name, area
    return best


def norm(ell):
    """
    Make axis 1 the longer one, so the axes and angle do not swap between frames.

    Args:
    ----
    ell (tuple): ellipse as ((cx, cy), (a, b), angle)

    Returns
    -------
    tuple: The same ellipse as with a >= b and angle in [0, 180).

    """
    (cx, cy), (a, b), ang = ell
    if a < b:
        a, b, ang = b, a, ang + 90
    return (cx, cy), (a, b), ang % 180


def ellipse_residual(pts, ell):
    """
    Mean distance of edge points from an ellipse, as a fraction of its radius.

    Args:
    ----
    pts (np.ndarray): contour points in pixels.
    ell (tuple): ellipse as ((cx, cy), (a, b), angle).

    Returns
    -------
    float: 0.0 means every point lies exactly on the ellipse.

    """
    (cx, cy), (a, b), ang = ell
    t = np.deg2rad(ang)
    d = pts.reshape(-1, 2).astype(np.float32) - (cx, cy)
    xr = d[:, 0] * np.cos(t) + d[:, 1] * np.sin(t)
    yr = -d[:, 0] * np.sin(t) + d[:, 1] * np.cos(t)
    return float(np.mean(np.abs(np.sqrt((xr / (a / 2)) ** 2 + (yr / (b / 2)) ** 2) - 1)))


def cup_rim(img, x1, y1, x2, y2, prev=None):
    """
    Find the cup's rim ellipse in the upper half of its YOLO box.

    Args:
    ----
    img (np.ndarray): full BGR color image.
    x1 (float): left edge of the YOLO box, in pixels.
    y1 (float): top edge of the YOLO box, in pixels.
    x2 (float): right edge of the YOLO box, in pixels.
    y2 (float): bottom edge of the YOLO box, in pixels.
    prev (tuple): last frame's rim ellipse in full-image pixels, or None.

    Returns
    -------
    tuple: ((u, v), (axis1, axis2), angle).

    """
    x1, y1, x2, y2 = max(int(x1), 0), max(int(y1), 0), int(x2), int(y2)
    bw = x2 - x1
    # the rim is in the upper half of the box
    roi = img[y1:y1 + (y2 - y1) // 2, x1:x2]
    if roi.size == 0:
        return None
    gray = cv.GaussianBlur(cv.cvtColor(roi, cv.COLOR_BGR2GRAY), (5, 5), 0)
    edges = cv.dilate(cv.Canny(gray, 20, 100), np.ones((3, 3), np.uint8))
    cs, _ = cv.findContours(edges, cv.RETR_LIST, cv.CHAIN_APPROX_NONE)
    best = None
    for c in cs:
        if len(c) < 20:
            continue
        ell = norm(cv.fitEllipse(c))
        (cx, cy), (a, b), ang = ell
        # wrong size or too flat to be the rim
        if not 0.6 * bw < a < 1.05 * bw or b / a < 0.25:
            continue
        if not (0 <= cx < roi.shape[1] and 0 <= cy < roi.shape[0]):
            continue
        score = ellipse_residual(c, ell)
        # edge points do not follow an ellipse: not the rim
        if score > MAX_RESIDUAL:
            continue
        full = ((cx + x1, cy + y1), (a, b), ang)
        # stay with the rim we were already tracking
        if prev is not None:
            score += np.hypot(full[0][0] - prev[0][0], full[0][1] - prev[0][1]) / bw
        if best is None or score < best[0]:
            best = (score, full)
    return None if best is None else best[1]


# BEGIN_CITATION [30]
class RimTracker:
    """Keeps the last good rim and smooths it, so one bad frame does not make it jitter."""

    def __init__(self, alpha=0.15, max_missed=15):
        """
        Set up an empty tracker.

        Args:
        ----
        alpha (float): smoothing factor in (0, 1]. Lower is steadier but slower
            to follow the cup.
        max_missed (int): number of consecutive frames without a rim before the
            held rim is dropped.

        """
        self.alpha = alpha
        self.max_missed = max_missed
        self.state = None
        self.missed = 0

    def update(self, img, box):
        """
        Look for the rim in this frame and blend it into the tracked one.

        Args:
        ----
        img (np.ndarray): full BGR color image.
        box (tuple): the cup's YOLO box as (x1, y1, x2, y2), in pixels.

        Returns
        -------
        tuple: the smoothed rim ellipse ((u, v), (axis1, axis2), angle), or None.

        """
        meas = cup_rim(img, *box, prev=self.state)
        if meas is None:
            # hold the last rim for a few frames
            self.missed += 1
            if self.missed > self.max_missed:
                self.state = None
            return self.state
        self.missed = 0
        s, k = self.state, self.alpha
        if s is None or np.hypot(meas[0][0] - s[0][0],
                                 meas[0][1] - s[0][1]) > 0.5 * (box[2] - box[0]):
            # first sighting, or the cup moved
            self.state = meas
        else:
            dang = (meas[2] - s[2] + 90) % 180 - 90
            self.state = ((s[0][0] + k * (meas[0][0] - s[0][0]),
                           s[0][1] + k * (meas[0][1] - s[0][1])),
                          (s[1][0] + k * (meas[1][0] - s[1][0]),
                           s[1][1] + k * (meas[1][1] - s[1][1])),
                          (s[2] + k * dang) % 180)
        return self.state


def rim_depth(depth_m, ellipse):
    """
    Depth in meters at the center of the rim, or 0.0.

    Args:
    ----
    depth_m (np.ndarray): depth image in meters, shape (H, W). 0 means no reading.
    ellipse (tuple): rim as ((u, v), (axis1, axis2), angle), in pixels and degrees.

    Returns
    -------
    float: depth in meters at the rim center, or 0.0.

    """
    (u, v), (a, b), ang = ellipse
    hh, ww = depth_m.shape
    pts = []
    # outlines just inside, on, and just outside the rim
    for s in (0.9, 1.0, 1.1):
        pts += cv.ellipse2Poly((int(u), int(v)), (int(a * s / 2), int(b * s / 2)),
                               int(ang), 0, 360, 5).tolist()
    uv = np.array([p for p in pts if 0 <= p[0] < ww and 0 <= p[1] < hh])
    if len(uv) == 0:
        return 0.0
    z = depth_m[uv[:, 1], uv[:, 0]]
    ok = z > 0
    uv, z = uv[ok], z[ok]
    if len(z) < 12:
        return 0.0
    # z = p*du + q*dv + c
    A = np.column_stack([uv[:, 0] - u, uv[:, 1] - v, np.ones(len(z))])
    # drop what is far off (background through the cup)
    keep = np.abs(z - np.median(z)) < 0.03
    # refit without the points that do not sit on the plane
    for _ in range(3):
        if keep.sum() < 12:
            return 0.0
        coef = np.linalg.lstsq(A[keep], z[keep], rcond=None)[0]
        res = np.abs(A @ coef - z)
        keep = res < max(0.004, 2.5 * np.median(res[keep]))
    # the plane's depth at the rim center
    return float(coef[2])


def robust_xyz(points, trim=0.3):
    """
    Per-axis mean after dropping the lowest and highest `trim` fraction of samples.

    Steadier than a median (which snaps to the sensor's 1 mm steps) and still
    ignores outliers.

    Args:
    ----
    points (list): samples, each an (x, y, z) sequence.
    trim (float): fraction to drop from each end, per axis.

    Returns
    -------
    tuple: (x, y, z) as floats.

    """
    a = np.sort(np.array(points), axis=0)
    k = int(len(a) * trim)
    return tuple(float(v) for v in a[k:len(a) - k].mean(axis=0))
    # END_CITATION [30]


class Detector:
    """Finds the cup and bottles with a RealSense and YOLO, in the robot frame."""

    def __init__(self, weights=None, calibration=None, conf=0.65, show=False):
        """
        Load the model and calibration, and start the RealSense pipeline.

        Args:
        ----
        weights (str): path to the YOLO weights file.
        calibration (str): path to a JSON file with the 4x4 camera-to-base transform, 'Tbc'.
        conf (float): minimum YOLO confidence for a detection.
        show (bool): if True, open a window with the annotated frames.

        """
        weights = Path(weights) if weights else HERE / 'models' / 'best.pt'
        calibration = Path(calibration) if calibration else HERE / 'models' / 'calibration.json'
        self.model = YOLO(str(weights))
        # camera -> base from calibration
        self.Tbc = np.array(json.loads(calibration.read_text())['Tbc'])
        self.conf = conf
        self.show = show
        self.rim_tracker = RimTracker()
        # smooth each pixel's depth over space and over recent frames
        self.spatial = rs.spatial_filter()
        self.temporal = rs.temporal_filter()

        # BEGIN_CITATION [24]
        self.pipe = rs.pipeline()
        config = rs.config()
        config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
        config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
        profile = self.pipe.start(config)
        self.depth_scale = profile.get_device().first_depth_sensor().get_depth_scale()
        # depth aligned to color
        self.align = rs.align(rs.stream.color)

    def close(self):
        """Stop the camera pipeline and close any debug windows."""
        self.pipe.stop()
        cv.destroyAllWindows()
        # END_CITATION [24]

    def one_frame(self):
        """
        Detect objects in a single camera frame.

        Returns
        -------
        list: (name, xyz, band) tuples.

        """
        aligned = self.align.process(self.pipe.wait_for_frames())
        color, depth = aligned.get_color_frame(), aligned.get_depth_frame()
        if not color or not depth:
            return []
        depth = self.temporal.process(self.spatial.process(depth))
        img = np.asanyarray(color.get_data())
        depth_m = np.asanyarray(depth.get_data()) * self.depth_scale
        intr = color.profile.as_video_stream_profile().intrinsics
        h, w = img.shape[:2]

        r = self.model.predict(img, conf=self.conf, verbose=False)[0]
        annotated = r.plot() if self.show else None
        out = []
        for box, c in zip(r.boxes.xyxy, r.boxes.cls):
            x1, y1, x2, y2 = box.tolist()
            name = self.model.names[int(c)]
            z = None
            band = None
            if name == 'Bottle':
                if self.show:
                    bx1, by1, bx2, by2 = band_roi(x1, y1, x2, y2)
                    cv.rectangle(annotated, (bx1, by1), (bx2, by2), (255, 0, 255), 1)
                found = tape_center(img, x1, y1, x2, y2)
                if found is None:
                    continue
                (u, v), (tx, ty, tw, th) = found
                band = band_color(img, x1, y1, x2, y2)
                if self.show:
                    cv.rectangle(annotated, (tx, ty), (tx + tw, ty + th), (0, 255, 0), 2)
                    cv.putText(annotated, band, (int(x1), int(y2) + 16),
                               cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
            elif name == 'Cup':
                rim = self.rim_tracker.update(img, (x1, y1, x2, y2))
                if rim is None:
                    continue
                u = int(np.clip(rim[0][0], 0, w - 1))
                v = int(np.clip(rim[0][1], 0, h - 1))
                z = rim_depth(depth_m, rim)
                if self.show:
                    cv.ellipse(annotated, rim, (0, 255, 0), 2)
            else:
                u = int(np.clip((x1 + x2) / 2, 0, w - 1))
                v = int(np.clip((y1 + y2) / 2, 0, h - 1))
            if not z:
                z = median_depth(depth_m, u, v)
            if z == 0.0:
                continue
            X, Y, Z = rs.rs2_deproject_pixel_to_point(intr, [u, v], z)
            xyz = (self.Tbc @ np.array([X, Y, Z, 1.0]))[:3]
            out.append((name, xyz, band))
            if self.show:
                cv.circle(annotated, (u, v), 5, (0, 0, 255), -1)
                cv.putText(annotated, '%.2f, %.2f, %.2f' % tuple(xyz), (u + 8, v + 4),
                           cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
        if self.show:
            cv.imshow('detector', annotated)
            cv.waitKey(1)
        return out

    def get_positions(self, seconds=15.0, min_samples=MIN_SAMPLES):
        """
        Watch for a while and return each object's position.

        Args:
        ----
        seconds (float): how long to collect frames.
        min_samples (int): number of frames an object must appear in to be reported.

        Returns
        -------
        dict: name -> (x, y, z) in meters, in the robot base frame.

        """
        # start each call fresh, in case the cup was moved since the last one
        self.rim_tracker = RimTracker()
        samples = []
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            samples += self.one_frame()

        by_name, bottles = {}, []
        for name, xyz, band in samples:
            if name == 'Bottle':
                bottles.append((xyz, band))
            else:
                by_name.setdefault(name, []).append(xyz)
        result = {n: robust_xyz(p) for n, p in by_name.items() if len(p) >= min_samples}

        # split the bottle detections into bottles wherever x jumps by > BOTTLE_SPACING
        bottles.sort(key=lambda s: s[0][0])
        groups = []
        for s in bottles:
            if groups and s[0][0] - groups[-1][-1][0][0] <= BOTTLE_SPACING:
                groups[-1].append(s)
            else:
                groups.append([s])
        groups = [g for g in groups if len(g) >= min_samples]

        # name each bottle by the band color it was seen with most often (so a few misread frames
        # do not matter), giving each color to only one bottle
        votes = [Counter(band for _, band in g) for g in groups]
        pairs = sorted(((n, gi, color) for gi, v in enumerate(votes) for color, n in v.items()),
                       reverse=True)
        label = {}
        for _, gi, color in pairs:
            if gi not in label and color not in label.values():
                label[gi] = color
        for gi, g in enumerate(groups):
            color = label.get(gi, f'Unknown{gi + 1}')
            result[f'Bottle_{color}'] = robust_xyz([p for p, _ in g])
        return result


if __name__ == '__main__':
    det = Detector(show=True)
    try:
        while True:
            print({k: tuple(round(v, 4) for v in p) for k, p in det.get_positions(1.0).items()})
    except KeyboardInterrupt:
        pass
    finally:
        det.close()
