"""
detector.py: find the cup and bottles with the RealSense + YOLO and return their
positions in the robot BASE frame (meters).

    from motion.detector import Detector

    det = Detector()
    positions = det.get_positions()
    # {"Cup": (0.47, 0.10, 0.08), "Bottle_1": (0.28, 0.42, 0.13), ...}
    det.close()
"""
import json
import time
from pathlib import Path

import cv2 as cv
import numpy as np
import pyrealsense2 as rs
from ultralytics import YOLO

from ament_index_python.packages import get_package_share_directory

HERE = Path(__file__).parent
# blue painter's tape, HSV (low, high)
BLUE = ((95, 70, 50), (130, 255, 255))
# m: bottles further apart than this in x are different bottles
BOTTLE_SPACING = 0.10
# frames an object must be seen in to be reported
MIN_SAMPLES = 10
# how far edge points may stray from the fitted rim ellipse (fraction of its radius)
MAX_RESIDUAL = 0.15


def median_depth(depth_m, u, v, half=5):
    """Median of the valid depths in a small window around (u, v). 0.0 if none."""
    patch = depth_m[max(v - half, 0):v + half + 1, max(u - half, 0):u + half + 1]
    valid = patch[patch > 0]
    return float(np.median(valid)) if valid.size else 0.0


def tape_center(img, x1, y1, x2, y2):
    """Center (u, v) and rect (x, y, w, h) of the biggest block-shaped blue patch in the box, or None."""
    x1, y1 = max(int(x1), 0), max(int(y1), 0)
    hsv = cv.cvtColor(img[y1:int(y2), x1:int(x2)], cv.COLOR_BGR2HSV)
    mask = cv.inRange(hsv, np.array(BLUE[0]), np.array(BLUE[1]))
    mask = cv.morphologyEx(mask, cv.MORPH_OPEN, np.ones((3, 3), np.uint8))
    cs, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    best = None
    # tape face is 1.5 x 1 in: wider than tall, and mostly filled
    for c in cs:
        x, y, w, h = cv.boundingRect(c)
        if w * h > 100 and 1.1 < w / h < 2.2 and cv.contourArea(c) > 0.7 * w * h \
                and (best is None or w * h > best[2] * best[3]):
            best = (x, y, w, h)
    if best is None:
        return None
    rect = (x1 + best[0], y1 + best[1], best[2], best[3])
    return (rect[0] + rect[2] // 2, rect[1] + rect[3] // 2), rect


def _norm(ell):
    """Make axis 1 the long one, so the axes and angle do not swap between frames."""
    (cx, cy), (a, b), ang = ell
    if a < b:
        a, b, ang = b, a, ang + 90
    return (cx, cy), (a, b), ang % 180


def ellipse_residual(pts, ell):
    """Mean distance of edge points from the ellipse, as a fraction of its radius. 0 = perfect."""
    (cx, cy), (a, b), ang = ell
    t = np.deg2rad(ang)
    d = pts.reshape(-1, 2).astype(np.float32) - (cx, cy)
    xr = d[:, 0] * np.cos(t) + d[:, 1] * np.sin(t)
    yr = -d[:, 0] * np.sin(t) + d[:, 1] * np.cos(t)
    return float(np.mean(np.abs(np.sqrt((xr / (a / 2)) ** 2 + (yr / (b / 2)) ** 2) - 1)))


def cup_rim(img, x1, y1, x2, y2, prev=None):
    """Best-fitting rim ellipse ((u, v), (axis1, axis2), angle) in full-image pixels, or None.
    Prefers one near `prev` (last frame's rim) so it does not switch between contours."""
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
        ell = _norm(cv.fitEllipse(c))
        (cx, cy), (a, b), ang = ell
        if not 0.6 * bw < a < 1.05 * bw or b / a < 0.25:
            continue   # wrong size or too flat to be the rim
        if not (0 <= cx < roi.shape[1] and 0 <= cy < roi.shape[0]):
            continue
        score = ellipse_residual(c, ell)
        if score > MAX_RESIDUAL:
            continue   # edge points do not follow an ellipse: not the rim
        full = ((cx + x1, cy + y1), (a, b), ang)
        if prev is not None:   # stay with the rim we were already tracking
            score += np.hypot(full[0][0] - prev[0][0], full[0][1] - prev[0][1]) / bw
        if best is None or score < best[0]:
            best = (score, full)
    return None if best is None else best[1]


class RimTracker:
    """Keeps the last good rim and smooths it, so one bad frame does not make it jump."""

    def __init__(self, alpha=0.25, max_missed=15):
        # lower alpha = steadier but slower to follow
        self.alpha, self.max_missed = alpha, max_missed
        self.state, self.missed = None, 0

    def update(self, img, box):
        meas = cup_rim(img, *box, prev=self.state)
        if meas is None:
            # hold the last rim for a few frames
            self.missed += 1
            if self.missed > self.max_missed:
                self.state = None
            return self.state
        self.missed = 0
        s, k = self.state, self.alpha
        if s is None or np.hypot(meas[0][0] - s[0][0], meas[0][1] - s[0][1]) > 0.5 * (box[2] - box[0]):
            # first sighting, or the cup really moved
            self.state = meas
        else:
            dang = (meas[2] - s[2] + 90) % 180 - 90
            self.state = ((s[0][0] + k * (meas[0][0] - s[0][0]), s[0][1] + k * (meas[0][1] - s[0][1])),
                          (s[1][0] + k * (meas[1][0] - s[1][0]), s[1][1] + k * (meas[1][1] - s[1][1])),
                          (s[2] + k * dang) % 180)
        return self.state


def rim_depth(depth_m, ellipse):
    """
    Depth (m) at the center of the rim, or 0.0. The rim is solid but the clear cup is not, so
    a plane is fitted through the depths in a thin band along the rim outline and read at the
    center. That way it does not matter which parts of the rim happen to have depth this frame
    (the near edge of the rim is closer than the far edge, so a plain median would shift).
    """
    (u, v), (a, b), ang = ellipse
    hh, ww = depth_m.shape
    pts = []
    for s in (0.9, 1.0, 1.1):   # outlines just inside, on, and just outside the rim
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
    A = np.column_stack([uv[:, 0] - u, uv[:, 1] - v, np.ones(len(z))])   # z = p*du + q*dv + c
    keep = np.abs(z - np.median(z)) < 0.03    # drop what is far off (background through the cup)
    for _ in range(3):   # refit without the points that do not sit on the plane
        if keep.sum() < 12:
            return 0.0
        coef = np.linalg.lstsq(A[keep], z[keep], rcond=None)[0]
        res = np.abs(A @ coef - z)
        keep = res < max(0.004, 2.5 * np.median(res[keep]))
    return float(coef[2])   # the plane's depth at the rim center


def _robust_xyz(points, trim=0.2):
    """Per-axis mean after dropping the lowest and highest `trim` fraction of the samples.
    Steadier than a median (which snaps to the sensor's 1 mm steps) and still ignores outliers."""
    a = np.sort(np.array(points), axis=0)
    k = int(len(a) * trim)
    return tuple(float(v) for v in a[k:len(a) - k].mean(axis=0))


class Detector:
    def __init__(self, weights=None, calibration=None, conf=0.65, show=False):
        """weights / calibration: file paths; default is best.pt and calibration.json next to this file."""
        weights = Path(weights) if weights else HERE / "models" / "best.pt"
        calibration = Path(calibration) if calibration else HERE / "models" / "calibration.json"
        self.model = YOLO(str(weights))
        # camera -> base from calibration
        self.Tbc = np.array(json.loads(calibration.read_text())["Tbc"])
        self.conf = conf
        self.show = show
        self.rim_tracker = RimTracker()
        # RealSense depth filters: smooth each pixel's depth over space and over recent frames
        self.spatial = rs.spatial_filter()
        self.temporal = rs.temporal_filter()

        self.pipe = rs.pipeline()
        config = rs.config()
        config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
        config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
        profile = self.pipe.start(config)
        self.depth_scale = profile.get_device().first_depth_sensor().get_depth_scale()
        # depth aligned to color
        self.align = rs.align(rs.stream.color)

    def close(self):
        self.pipe.stop()
        cv.destroyAllWindows()

    def _one_frame(self):
        """Detections in one frame: a list of (class name, xyz in base frame)."""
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
            if name == "Bottle":
                found = tape_center(img, x1, y1, x2, y2)
                if found is None:
                    continue
                (u, v), (tx, ty, tw, th) = found
                if self.show:
                    cv.rectangle(annotated, (tx, ty), (tx + tw, ty + th), (0, 255, 0), 2)
            elif name == "Cup":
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
            out.append((name, xyz))
            if self.show:
                cv.circle(annotated, (u, v), 5, (0, 0, 255), -1)
                cv.putText(annotated, "%.2f, %.2f, %.2f" % tuple(xyz), (u + 8, v + 4),
                           cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
        if self.show:
            cv.imshow("detector", annotated)
            cv.waitKey(1)
        return out

    def get_positions(self, seconds=15.0, min_samples=MIN_SAMPLES):
        """
        Watch for `seconds`, then return {name: (x, y, z)} in the base frame, in meters.
        Each position is the median over all frames. Objects seen in fewer than
        `min_samples` frames are left out. Bottles are Bottle_1, Bottle_2, ... by increasing x.
        """
        # start each call fresh, in case the cup was moved since the last one
        self.rim_tracker = RimTracker()
        samples = []
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            samples += self._one_frame()

        by_name = {}
        for name, xyz in samples:
            by_name.setdefault(name, []).append(xyz)

        result = {}
        for name, pts in by_name.items():
            if name != "Bottle":
                if len(pts) >= min_samples:
                    result[name] = _robust_xyz(pts)
                continue
            # split into bottles wherever x jumps by > BOTTLE_SPACING
            pts.sort(key=lambda p: p[0])
            groups = [[pts[0]]]
            for p in pts[1:]:
                if p[0] - groups[-1][-1][0] > BOTTLE_SPACING:
                    groups.append([p])
                else:
                    groups[-1].append(p)
            groups = [g for g in groups if len(g) >= min_samples]
            for i, g in enumerate(groups, 1):
                result[f"Bottle_{i}"] = _robust_xyz(g)
        return result


d = None


def detect_objects(seconds=1.0):
    """One-call version: opens the camera on first use, then returns the positions dict."""
    global d
    if d is None:
        d = Detector()
    return d.get_positions(seconds)


if __name__ == "__main__":
    det = Detector(show=True)
    try:
        while True:
            print({k: tuple(round(v, 4) for v in p) for k, p in det.get_positions(1.0).items()})
    except KeyboardInterrupt:
        pass
    finally:
        det.close()