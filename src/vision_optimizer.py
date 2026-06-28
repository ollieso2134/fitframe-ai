from typing import Dict, List, Tuple, Union
import cv2
import numpy as np

class VisionOptimizer:

    def __init__(self, win_size: Tuple[int, int]=(5, 5)):
        self.win_size = win_size
        self.zero_zone = (-1, -1)
        self.criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

    def refine_subpixel_landmarks(self, image: np.ndarray, lm_dict: Dict[str, Union[List[float], Tuple[float, ...], np.ndarray]]) -> Dict[str, List[float]]:
        if not lm_dict:
            return {}
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape[:2]
        refined_lm: Dict[str, List[float]] = {}
        for key, pt in lm_dict.items():
            if not isinstance(pt, (list, tuple, np.ndarray)) or len(pt) < 2:
                continue
            x, y = (float(pt[0]), float(pt[1]))
            if x < 10.0 or x > w - 10.0 or y < 10.0 or (y > h - 10.0):
                refined_lm[key] = [x, y]
                continue
            corners = np.array([[[x, y]]], dtype=np.float32)
            try:
                subpix_corners = cv2.cornerSubPix(gray, corners, self.win_size, self.zero_zone, self.criteria)
                rx, ry = (float(subpix_corners[0, 0, 0]), float(subpix_corners[0, 0, 1]))
                if abs(rx - x) < 6.0 and abs(ry - y) < 6.0:
                    refined_lm[key] = [rx, ry]
                else:
                    refined_lm[key] = [x, y]
            except Exception:
                refined_lm[key] = [x, y]
        return refined_lm

    def smooth_pedal_stroke_trajectories(self, frames_data: List[Dict]) -> List[Dict]:
        if len(frames_data) < 10:
            return frames_data
        knee_y = [f['landmarks']['knee'][1] for f in frames_data if 'landmarks' in f and 'knee' in f['landmarks']]
        if len(knee_y) < 10:
            return frames_data
        window_length = min(11, len(knee_y) if len(knee_y) % 2 != 0 else len(knee_y) - 1)
        if window_length >= 5:
            try:
                from scipy.signal import savgol_filter
                knee_y_smooth = savgol_filter(knee_y, window_length, 3)
                idx_k = 0
                for f in frames_data:
                    if 'landmarks' in f and 'knee' in f['landmarks']:
                        f['landmarks']['knee'][1] = float(knee_y_smooth[idx_k])
                        idx_k += 1
            except Exception:
                pass
        return frames_data
