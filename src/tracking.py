from typing import Dict, List, Optional, Union
import numpy as np
import torch
from ultralytics import YOLO

class PoseDetector:

    def __init__(self, model_path: str='yolo11x-pose.pt', conf_thresh: float=0.4, device: Optional[str]=None):
        self.model_path = model_path
        self.conf_thresh = conf_thresh
        if device is None:
            if torch.cuda.is_available():
                self.device = 'cuda'
            elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                self.device = 'mps'
            else:
                self.device = 'cpu'
        else:
            self.device = device
        self.model = YOLO(model_path)
        self.model.to(self.device)

    def predict(self, image: np.ndarray):
        h, w = image.shape[:2]
        half_precision = self.device == 'cuda'
        results_initial = self.model(image, verbose=False, conf=0.35, device=self.device)
        if not results_initial or len(results_initial[0]) == 0 or results_initial[0].boxes is None or (len(results_initial[0].boxes) == 0):
            results = self.model(image, verbose=False, device=self.device)
            return results[0] if results else None
        boxes = results_initial[0].boxes
        best_box_idx = int(boxes.conf.argmax().cpu().numpy())
        xyxy = boxes.xyxy[best_box_idx].cpu().numpy()
        x1, y1, x2, y2 = map(int, xyxy)
        bw = x2 - x1
        bh = y2 - y1
        pad_x = int(bw * 0.12)
        pad_y = int(bh * 0.12)
        crop_x1 = max(0, x1 - pad_x)
        crop_y1 = max(0, y1 - pad_y)
        crop_x2 = min(w, x2 + pad_x)
        crop_y2 = min(h, y2 + pad_y)
        crop_img = image[crop_y1:crop_y2, crop_x1:crop_x2]
        if crop_img.size == 0:
            results = self.model(image, verbose=False, device=self.device)
            return results[0] if results else None
        results_crop = self.model(crop_img, verbose=False, device=self.device)
        if not results_crop or len(results_crop[0]) == 0 or results_crop[0].keypoints is None or (len(results_crop[0].keypoints) == 0):
            return results_initial[0]
        res = results_crop[0]
        try:
            kpts_data = res.keypoints.data.clone()
            kpts_data[..., 0] += crop_x1
            kpts_data[..., 1] += crop_y1
            res.keypoints.data = kpts_data
        except Exception:
            pass
        return res

    def get_landmarks_dict(self, results, image_shape: tuple) -> Dict[str, List[float]]:
        lm_dict: Dict[str, List[float]] = {}
        if results is None or results.keypoints is None or len(results.keypoints) == 0:
            return lm_dict
        kpts = results.keypoints.data[0].cpu().numpy()
        mapping = {0: 'nose', 1: 'left_eye', 2: 'right_eye', 3: 'left_ear', 4: 'right_ear', 5: 'left_shoulder', 6: 'right_shoulder', 7: 'left_elbow', 8: 'right_elbow', 9: 'left_wrist', 10: 'right_wrist', 11: 'left_hip', 12: 'right_hip', 13: 'left_knee', 14: 'right_knee', 15: 'left_ankle', 16: 'right_ankle'}
        for idx, name in mapping.items():
            if idx < len(kpts):
                x, y, conf = kpts[idx]
                if conf >= self.conf_thresh:
                    lm_dict[name] = [float(x), float(y)]
        for simple in ['shoulder', 'elbow', 'wrist', 'hip', 'knee', 'ankle']:
            left_key = f'left_{simple}'
            if left_key in lm_dict:
                lm_dict[simple] = lm_dict[left_key]
        return lm_dict
