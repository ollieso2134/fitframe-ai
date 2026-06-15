import os
import time
from typing import Dict, List, Optional, Tuple
import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

class PoseDetectorMP:

    def __init__(self, model_path: str='src/models/pose_landmarker_heavy.task', model_complexity: int=2):
        if not os.path.exists(model_path):
            raise FileNotFoundError(f'MediaPipe Pose model asset not found at {model_path}.')
        base_options = python.BaseOptions(model_asset_path=model_path)
        options = vision.PoseLandmarkerOptions(base_options=base_options, running_mode=vision.RunningMode.VIDEO, num_poses=1, min_pose_detection_confidence=0.5, min_pose_presence_confidence=0.5, min_tracking_confidence=0.5, output_segmentation_masks=False)
        self.landmarker = vision.PoseLandmarker.create_from_options(options)

    def predict(self, image: np.ndarray, timestamp_ms: Optional[int]=None):
        if timestamp_ms is None:
            timestamp_ms = int(time.time() * 1000)
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
        detection_result = self.landmarker.detect_for_video(mp_image, int(timestamp_ms))
        return detection_result

    def get_landmarks_dict(self, results, image_shape: Tuple[int, ...]) -> Dict[str, List[float]]:
        if not results.pose_landmarks or len(results.pose_landmarks) == 0:
            return {}
        h, w = image_shape[:2]
        lm_dict: Dict[str, List[float]] = {}
        landmarks = results.pose_landmarks[0]
        mapping = {0: 'nose', 2: 'left_eye', 5: 'right_eye', 7: 'left_ear', 8: 'right_ear', 11: 'left_shoulder', 12: 'right_shoulder', 13: 'left_elbow', 14: 'right_elbow', 15: 'left_wrist', 16: 'right_wrist', 23: 'left_hip', 24: 'right_hip', 25: 'left_knee', 26: 'right_knee', 27: 'left_ankle', 28: 'right_ankle', 29: 'left_heel', 30: 'right_heel', 31: 'left_toe', 32: 'right_toe'}
        for idx, name in mapping.items():
            if idx < len(landmarks):
                lm = landmarks[idx]
                if lm.visibility > 0.5:
                    lm_dict[name] = [lm.x * w, lm.y * h]
        return lm_dict
