import math
from typing import Dict, List, Optional, Tuple, Union
import numpy as np

class OneEuroFilter:

    def __init__(self, t0: float, x0: Union[List[float], Tuple[float, ...], np.ndarray], min_cutoff: float=1.0, beta: float=0.007, d_cutoff: float=1.0):
        self.t_prev = float(t0)
        self.x_prev = np.array(x0, dtype=float)
        self.dx_prev = np.zeros_like(self.x_prev, dtype=float)
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff

    def _alpha(self, cutoff: float, rate: float=30.0) -> float:
        rate = max(1.0, rate)
        tau = 1.0 / (2.0 * np.pi * cutoff)
        return 1.0 / (1.0 + tau * rate)

    def __call__(self, t: float, x: Union[List[float], Tuple[float, ...], np.ndarray]) -> np.ndarray:
        t_curr = float(t)
        t_e = t_curr - self.t_prev
        rate = 1.0 / t_e if t_e > 0.0001 else 30.0
        x_arr = np.array(x, dtype=float)
        a_d = self._alpha(self.d_cutoff, rate)
        dx = (x_arr - self.x_prev) / t_e if t_e > 0.0001 else np.zeros_like(x_arr)
        dx_hat = a_d * dx + (1.0 - a_d) * self.dx_prev
        cutoff = self.min_cutoff + self.beta * np.abs(dx_hat)
        a = self._alpha(cutoff, rate)
        x_hat = a * x_arr + (1.0 - a) * self.x_prev
        self.x_prev = x_hat
        self.dx_prev = dx_hat
        self.t_prev = t_curr
        return x_hat

def calculate_angle(a: Union[List[float], Tuple[float, ...], np.ndarray], b: Union[List[float], Tuple[float, ...], np.ndarray], c: Union[List[float], Tuple[float, ...], np.ndarray]) -> float:
    ax, ay = (float(a[0]), float(a[1]))
    bx, by = (float(b[0]), float(b[1]))
    cx, cy = (float(c[0]), float(c[1]))
    radians = math.atan2(cy - by, cx - bx) - math.atan2(ay - by, ax - bx)
    angle = abs(math.degrees(radians))
    if angle > 180.0:
        angle = 360.0 - angle
    return angle

def calculate_angle_horizontal(a: Union[List[float], Tuple[float, ...], np.ndarray], b: Union[List[float], Tuple[float, ...], np.ndarray]) -> float:
    dx = abs(float(b[0]) - float(a[0]))
    dy = abs(float(a[1]) - float(b[1]))
    if dx == 0.0:
        return 90.0
    return math.degrees(math.atan2(dy, dx))

def draw_angle_arc(image: np.ndarray, p1: Tuple[int, int], p2: Tuple[int, int], p3: Tuple[int, int], angle: float, color: Tuple[int, int, int]=(0, 255, 255), radius: int=30) -> None:
    if p1 == (0, 0) or p2 == (0, 0) or p3 == (0, 0):
        return
    v1 = (p1[0] - p2[0], p1[1] - p2[1])
    v2 = (p3[0] - p2[0], p3[1] - p2[1])
    ang1 = math.degrees(math.atan2(v1[1], v1[0]))
    ang2 = math.degrees(math.atan2(v2[1], v2[0]))
    if ang1 < 0:
        ang1 += 360.0
    if ang2 < 0:
        ang2 += 360.0
    diff = ang2 - ang1
    if diff < 0:
        diff += 360.0
    if diff > 180.0:
        start, end = (ang2, ang1)
    else:
        start, end = (ang1, ang2)
    import cv2
    cv2.ellipse(image, p2, (radius, radius), 0, start, end, color, 2, cv2.LINE_AA)
    text_x = int(p2[0] + radius * 1.5 * math.cos(math.radians((start + end) / 2.0)))
    text_y = int(p2[1] + radius * 1.5 * math.sin(math.radians((start + end) / 2.0)))
    cv2.putText(image, f'{int(round(angle))}', (text_x - 10, text_y + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

def detect_side(lm_dict: Dict[str, List[float]]) -> str:
    nose = lm_dict.get('nose')
    l_ear = lm_dict.get('left_ear')
    r_ear = lm_dict.get('right_ear')
    if nose is not None and l_ear is not None:
        return 'left' if nose[0] < l_ear[0] else 'right'
    if nose is not None and r_ear is not None:
        return 'left' if nose[0] < r_ear[0] else 'right'
    l_hip = lm_dict.get('left_hip')
    l_knee = lm_dict.get('left_knee')
    if l_hip is not None and l_knee is not None:
        return 'left' if l_knee[0] < l_hip[0] else 'right'
    return 'left'

def get_primary_landmarks(lm_dict: Dict[str, List[float]], facing_side: Optional[str]=None) -> Dict[str, Union[List[float], str]]:
    left_keys = ['left_shoulder', 'left_hip', 'left_knee', 'left_ankle', 'left_heel', 'left_toe']
    right_keys = ['right_shoulder', 'right_hip', 'right_knee', 'right_ankle', 'right_heel', 'right_toe']
    l_count = sum((1 for k in left_keys if k in lm_dict))
    r_count = sum((1 for k in right_keys if k in lm_dict))
    if facing_side is not None and facing_side in ['left', 'right']:
        prefix = f'{facing_side}_'
    else:
        prefix = 'left_' if l_count >= r_count else 'right_'
    unified: Dict[str, Union[List[float], str]] = {}
    for k, v in lm_dict.items():
        if k.startswith(prefix):
            unified[k.replace(prefix, '')] = v
        unified[k] = v
    unified['side'] = prefix.replace('_', '')
    return unified

def analyze_posture(lm: Dict[str, Union[List[float], str]]) -> Dict[str, float]:
    angles: Dict[str, float] = {}

    def valid(pt) -> bool:
        return pt is not None and isinstance(pt, (list, tuple, np.ndarray)) and (len(pt) >= 2) and (not (pt[0] == 0 and pt[1] == 0))
    if valid(lm.get('hip')) and valid(lm.get('knee')) and valid(lm.get('ankle')):
        angles['knee'] = calculate_angle(lm['hip'], lm['knee'], lm['ankle'])
    else:
        angles['knee'] = 0.0
    if valid(lm.get('shoulder')) and valid(lm.get('hip')) and valid(lm.get('knee')):
        angles['hip'] = calculate_angle(lm['shoulder'], lm['hip'], lm['knee'])
    else:
        angles['hip'] = 0.0
    if valid(lm.get('shoulder')) and valid(lm.get('elbow')) and valid(lm.get('wrist')):
        angles['elbow'] = calculate_angle(lm['shoulder'], lm['elbow'], lm['wrist'])
    else:
        angles['elbow'] = 0.0
    if valid(lm.get('shoulder')) and valid(lm.get('hip')):
        angles['back'] = calculate_angle_horizontal(lm['hip'], lm['shoulder'])
    else:
        angles['back'] = 0.0
    if valid(lm.get('elbow')) and valid(lm.get('shoulder')) and valid(lm.get('hip')):
        angles['arm_torso'] = calculate_angle(lm['elbow'], lm['shoulder'], lm['hip'])
    else:
        angles['arm_torso'] = 0.0
    ear_pt = lm.get('ear')
    if ear_pt is None and 'side' in lm:
        ear_pt = lm.get(f"{lm['side']}_ear")
    if valid(ear_pt) and valid(lm.get('shoulder')) and valid(lm.get('hip')):
        angles['neck'] = calculate_angle(lm['hip'], lm['shoulder'], ear_pt)
    else:
        angles['neck'] = 0.0
    if valid(lm.get('elbow')) and valid(lm.get('wrist')):
        angles['wrist_tilt'] = calculate_angle_horizontal(lm['elbow'], lm['wrist'])
    else:
        angles['wrist_tilt'] = 0.0
    if valid(lm.get('heel')) and valid(lm.get('toe')):
        angles['foot_angle'] = calculate_angle_horizontal(lm['heel'], lm['toe'])
    else:
        angles['foot_angle'] = 0.0
    return angles
DISCIPLINE_RANGES = {'road': {'knee_ext': (140, 148), 'knee_flex': (70, 110), 'hip_closed': (45, 55), 'back': (35, 50), 'arm_torso': (80, 100), 'neck': (20, 40), 'wrist_tilt': (-15, 15)}, 'triathlon': {'knee_ext': (142, 150), 'knee_flex': (65, 100), 'hip_closed': (35, 50), 'back': (10, 25), 'arm_torso': (85, 95), 'neck': (15, 35), 'wrist_tilt': (-10, 20)}}

def detect_discipline(angles: Dict[str, float]) -> str:
    back = angles.get('back', 0.0)
    if 0.0 < back < 28.0:
        return 'triathlon'
    return 'road'

def get_feedback(knee_angle: float, arm_avg: float, discipline: str='auto', symptom: Optional[str]=None, angles: Optional[Dict[str, float]]=None) -> Tuple[List[str], Dict[str, Union[str, float]], Dict[str, Union[str, float]], Dict[str, Union[str, float]], Dict[str, Union[str, float]]]:
    feedback_lines: List[str] = []
    saddle_adj: Dict[str, Union[str, float]] = {'direction': 'Maintain', 'value': 0.0}
    saddle_setback_adj: Dict[str, Union[str, float]] = {'direction': 'Maintain', 'value': 0.0}
    reach_adj: Dict[str, Union[str, float]] = {'direction': 'Maintain', 'value': 0.0}
    stack_adj: Dict[str, Union[str, float]] = {'direction': 'Maintain', 'value': 0.0}
    if angles is None:
        angles = {}
    disc_clean = discipline.lower() if discipline and discipline.lower() in ['road', 'triathlon'] else detect_discipline(angles)
    target_window = DISCIPLINE_RANGES.get(disc_clean, DISCIPLINE_RANGES['road'])
    target_min, target_max = target_window['knee_ext']
    if knee_angle > 0:
        if knee_angle < target_min:
            diff = min(3.0, (target_min - knee_angle) * 0.5)
            saddle_adj = {'direction': 'Raise', 'value': diff}
            feedback_lines.append(f'Knee Extension low ({knee_angle:.0f}° vs {target_min}-{target_max}° {disc_clean.capitalize()}). Raise Saddle {diff:.1f} cm.')
        elif knee_angle > target_max:
            diff = min(3.0, (knee_angle - target_max) * 0.5)
            saddle_adj = {'direction': 'Lower', 'value': diff}
            feedback_lines.append(f'Knee Extension high ({knee_angle:.0f}° vs {target_min}-{target_max}° {disc_clean.capitalize()}). Lower Saddle {diff:.1f} cm.')
    hip_angle = angles.get('hip_closed_min', angles.get('hip', 0.0))
    hip_min, hip_max = target_window['hip_closed']
    if hip_angle > 0:
        if hip_angle < hip_min:
            diff = min(3.0, (hip_min - hip_angle) * 0.3)
            saddle_setback_adj = {'direction': 'Move Saddle Back', 'value': diff}
            feedback_lines.append(f'Hip Angle closed ({hip_angle:.0f}° vs {hip_min}-{hip_max}°). Move Saddle Back {diff:.1f} cm to open hip angle.')
        elif hip_angle > hip_max and disc_clean == 'triathlon':
            diff = min(3.0, (hip_angle - hip_max) * 0.3)
            saddle_setback_adj = {'direction': 'Move Saddle Forward', 'value': diff}
            feedback_lines.append(f'Hip Angle open for TT stance ({hip_angle:.0f}°). Move Saddle Forward {diff:.1f} cm to steepen seat tube angle.')
    arm_angle = angles.get('arm_torso', arm_avg)
    arm_min, arm_max = target_window['arm_torso']
    if arm_angle > 0:
        if arm_angle < arm_min:
            diff = min(3.0, (arm_min - arm_angle) * 0.3)
            reach_adj = {'direction': 'Lengthen Stem Reach', 'value': diff}
            feedback_lines.append(f'Arm-Torso Angle tight ({arm_angle:.0f}° vs {arm_min}-{arm_max}°). Lengthen Stem Reach {diff:.1f} cm.')
        elif arm_angle > arm_max:
            diff = min(3.0, (arm_angle - arm_max) * 0.3)
            reach_adj = {'direction': 'Shorten Stem Reach', 'value': diff}
            feedback_lines.append(f'Arm-Torso Angle overextended ({arm_angle:.0f}° vs {arm_min}-{arm_max}°). Shorten Stem Reach {diff:.1f} cm.')
    back_angle = angles.get('back', 0.0)
    back_min, back_max = target_window['back']
    if back_angle > 0:
        if back_angle > back_max:
            diff = min(3.0, (back_angle - back_max) * 0.3)
            stack_adj = {'direction': 'Lower Stem Stack', 'value': diff}
            feedback_lines.append(f'Torso position upright ({back_angle:.0f}° vs {back_min}-{back_max}°). Lower Stem Stack {diff:.1f} cm for aero efficiency.')
        elif back_angle < back_min:
            diff = min(3.0, (back_min - back_angle) * 0.3)
            stack_adj = {'direction': 'Raise Stem Stack', 'value': diff}
            feedback_lines.append(f'Torso position overly aggressive ({back_angle:.0f}° vs {back_min}-{back_max}°). Raise Stem Stack {diff:.1f} cm for neck/lumbar relief.')
    if symptom:
        sym = symptom.lower()
        if sym in ['front_knee_pain', 'patellar']:
            feedback_lines.append('Symptom Alert (Front Knee Pain): Raise Saddle 0.5 cm or set Saddle back 0.5 cm to decrease anterior kneecap load.')
            if saddle_adj['value'] == 0:
                saddle_adj = {'direction': 'Raise', 'value': 0.5}
        elif sym in ['back_knee_pain', 'hamstring']:
            feedback_lines.append('Symptom Alert (Back Knee Pain): Lower Saddle 0.5 cm to eliminate hamstring overextension.')
            if saddle_adj['value'] == 0:
                saddle_adj = {'direction': 'Lower', 'value': 0.5}
        elif sym in ['lower_back_pain', 'back_pain']:
            feedback_lines.append('Symptom Alert (Lower Back Pain): Shorten Stem Reach by 1.0 cm or raise Handlebar Stack 0.5 cm to reduce lumbar spine strain.')
            reach_adj = {'direction': 'Shorten Reach', 'value': 1.0}
        elif sym in ['hand_numbness', 'wrist_pain']:
            feedback_lines.append('Symptom Alert (Hand Numbness): Raise Handlebar Stack 0.5 cm to decrease weight transfer onto hands.')
            stack_adj = {'direction': 'Raise Stack', 'value': 0.5}
    return (feedback_lines, saddle_adj, reach_adj, saddle_setback_adj, stack_adj)

class BikeCalibrator:

    def __init__(self):
        self.px_per_cm: Optional[float] = None

    def calibrate(self, p1: Tuple[int, int], p2: Tuple[int, int], ref_cm: float=62.2) -> Optional[float]:
        dist_px = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
        if ref_cm > 0:
            self.px_per_cm = dist_px / ref_cm
        return self.px_per_cm

    def measure_geometry(self, bb_pt: Tuple[int, int], saddle_pt: Tuple[int, int], handlebar_pt: Tuple[int, int]) -> Dict[str, float]:
        scale = self.px_per_cm if self.px_per_cm and self.px_per_cm > 0 else 1.0
        saddle_height_px = math.hypot(saddle_pt[0] - bb_pt[0], saddle_pt[1] - bb_pt[1])
        saddle_height_cm = saddle_height_px / scale
        stack_px = abs(bb_pt[1] - handlebar_pt[1])
        stack_cm = stack_px / scale
        reach_px = abs(handlebar_pt[0] - bb_pt[0])
        reach_cm = reach_px / scale
        return {'saddle_height': saddle_height_cm, 'stack': stack_cm, 'reach': reach_cm}
