import math
from typing import List, Tuple
import cv2
import numpy as np

class PerspectiveCorrector:

    def __init__(self):
        pass

    def detect_wheel_hubs(self, image: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        gray_blurred = cv2.medianBlur(gray, 5)
        h, w = gray.shape[:2]
        min_radius = int(min(h, w) * 0.1)
        max_radius = int(min(h, w) * 0.42)
        min_dist = float(w * 0.28)
        circles = cv2.HoughCircles(gray_blurred, cv2.HOUGH_GRADIENT, dp=1.2, minDist=min_dist, param1=50, param2=30, minRadius=min_radius, maxRadius=max_radius)
        if circles is not None:
            circles = np.uint16(np.around(circles))
            return circles[0, :]
        return np.array([], dtype=np.uint16)

    def rectify_perspective(self, image: np.ndarray) -> Tuple[np.ndarray, float]:
        hws = self.detect_wheel_hubs(image)
        if len(hws) < 2:
            return (image, 0.0)
        sorted_hws = sorted(hws, key=lambda c: c[0])
        w1, w2 = (sorted_hws[0], sorted_hws[-1])
        dx = float(int(w2[0]) - int(w1[0]))
        dy = float(int(w2[1]) - int(w1[1]))
        if dx == 0.0:
            return (image, 0.0)
        tilt_angle_deg = math.degrees(math.atan2(dy, dx))
        if abs(tilt_angle_deg) < 0.5 or abs(tilt_angle_deg) > 20.0:
            return (image, 0.0)
        center = (image.shape[1] // 2, image.shape[0] // 2)
        M = cv2.getRotationMatrix2D(center, tilt_angle_deg, 1.0)
        rectified = cv2.warpAffine(image, M, (image.shape[1], image.shape[0]), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        return (rectified, tilt_angle_deg)
