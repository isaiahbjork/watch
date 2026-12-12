"""AprilTag tag36h11 detection with OpenCV's aruco module (Apache-2.0, no extra dependency).

Returns corners in the order OpenCV reports them (clockwise from the marker's own top-left). The calibration solve
tries all 4 cyclic orders, so a detector/print orientation mismatch or a tag mounted turned by 90 deg still fits.
"""
from __future__ import annotations

import cv2
import numpy as np

DICT = cv2.aruco.DICT_APRILTAG_36h11


class TagDetector:
    def __init__(self, tag_id: int | None = 0):
        self.tag_id = tag_id
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        params.minMarkerPerimeterRate = 0.01  # small tags far away: 1 % of the larger image side
        self._det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(DICT), params)

    def detect(self, bgr_or_gray) -> list[tuple[int, np.ndarray]]:
        """[(id, corners 4x2 float px)]; only tag_id unless it is None."""
        g = bgr_or_gray if bgr_or_gray.ndim == 2 else cv2.cvtColor(bgr_or_gray, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = self._det.detectMarkers(g)
        out = []
        if ids is None:
            return out
        for c, i in zip(corners, ids.reshape(-1)):
            if self.tag_id is None or int(i) == self.tag_id:
                out.append((int(i), c.reshape(4, 2).astype(float)))
        return out


def tag_image(tag_id: int = 0, px: int = 160) -> np.ndarray:
    """The black square of tag36h11 `tag_id` (8 x 8 cells), px x px, uint8 gray. For synthetic tests."""
    return cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(DICT), tag_id, px)
