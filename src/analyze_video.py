import argparse
import os
import sys
import pandas as pd
import numpy as np
import cv2
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src import ai_report, core, report
from src import tracking_mp as tracking

def main():
    parser = argparse.ArgumentParser(description='Fitframe AI (Video Kinematics Analysis)')
    parser.add_argument('--input', '-i', type=str, required=True, help='Path to input video file')
    parser.add_argument('--output_video', '-ov', type=str, help='Path to save output video file')
    parser.add_argument('--discipline', type=str, default='auto', choices=['auto', 'road', 'triathlon'], help='Rider posture profile')
    parser.add_argument('--symptom', type=str, help='Rider pain symptom (front_knee_pain, back_knee_pain, lower_back_pain, hand_numbness)')
    parser.add_argument('--api_key', type=str, help='Google Gemini API Key (or set GOOGLE_API_KEY env var)')
    args = parser.parse_args()
    cap = cv2.VideoCapture(args.input)
    if not cap.isOpened():
        print(f"Error: Could not open input video file at '{args.input}'.")
        sys.exit(1)
    fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out_dir = 'output'
    if args.output_video:
        out_dir = os.path.dirname(args.output_video) or 'output'
    os.makedirs(out_dir, exist_ok=True)
    out_writer = None
    if args.output_video:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out_writer = cv2.VideoWriter(args.output_video, fourcc, fps, (width, height))
    print('Initializing Fitframe AI Tracking (MediaPipe Tasks)...')
    model_path = os.path.abspath(os.path.join(os.path.dirname(__file__), 'models/pose_landmarker_heavy.task'))
    if not os.path.exists(model_path):
        model_path = 'src/models/pose_landmarker_heavy.task'
    detector = tracking.PoseDetectorMP(model_path=model_path, model_complexity=2)
    filter_keys = ['nose', 'left_eye', 'right_eye', 'left_ear', 'right_ear', 'left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow', 'left_wrist', 'right_wrist', 'left_hip', 'right_hip', 'left_knee', 'right_knee', 'left_ankle', 'right_ankle', 'left_heel', 'right_heel', 'left_toe', 'right_toe']
    filters = {k: core.OneEuroFilter(t0=0.0, x0=np.zeros(2)) for k in filter_keys}
    frames_data = []
    side_votes = {'left': 0, 'right': 0}
    locked_side = None
    FRAMES_TO_LOCK = 30
    frame_count = 0
    t_start = 0.0
    print(f"Analyzing video kinematics: '{args.input}'...")
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        t_curr = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        if t_start == 0.0:
            t_start = t_curr
        frame_count += 1
        ts_ms = int(cap.get(cv2.CAP_PROP_POS_MSEC))
        if frame_count > 1 and ts_ms <= 0:
            ts_ms = frame_count * 33
        results = detector.predict(frame, timestamp_ms=ts_ms)
        raw_lm = detector.get_landmarks_dict(results, frame.shape)
        clean_lm = {}
        for k, v in raw_lm.items():
            if k in filters:
                clean_lm[k] = filters[k](t_curr, np.array(v))
            else:
                clean_lm[k] = v
        if clean_lm:
            detected = core.detect_side(clean_lm)
            if locked_side is None:
                side_votes[detected] += 1
                if frame_count >= FRAMES_TO_LOCK:
                    locked_side = 'left' if side_votes['left'] >= side_votes['right'] else 'right'
                    print(f'Rider side locked: {locked_side.upper()}')
                current_side = detected
            else:
                current_side = locked_side
            unified_lm = core.get_primary_landmarks(clean_lm, current_side)
            angles = core.analyze_posture(unified_lm)
            frames_data.append({'frame_idx': int(cap.get(cv2.CAP_PROP_POS_FRAMES)), 'angles': angles, 'landmarks': unified_lm, 'clean_lm': clean_lm, 'side': current_side, 'frame_raw': frame.copy()})
            if 'ankle' in unified_lm and 'heel' in unified_lm and ('toe' in unified_lm):
                a = tuple(map(int, unified_lm['ankle']))
                h = tuple(map(int, unified_lm['heel']))
                t = tuple(map(int, unified_lm['toe']))
                pts = np.array([a, h, t], np.int32)
                cv2.polylines(frame, [pts], True, (0, 255, 255), 2)
                cv2.fillPoly(frame, [pts], (0, 100, 100))
            for k, v in clean_lm.items():
                draw_it = False
                if 'nose' in k or 'eye' in k:
                    draw_it = True
                elif current_side in k:
                    draw_it = True
                if draw_it:
                    try:
                        pt = tuple(map(int, v))
                        cv2.circle(frame, pt, 5, (0, 0, 255), -1)
                    except Exception:
                        pass
            main_skel = [('shoulder', 'elbow'), ('elbow', 'wrist'), ('shoulder', 'hip'), ('hip', 'knee'), ('knee', 'ankle')]
            for k1, k2 in main_skel:
                if k1 in unified_lm and k2 in unified_lm:
                    p1 = tuple(map(int, unified_lm[k1]))
                    p2 = tuple(map(int, unified_lm[k2]))
                    cv2.line(frame, p1, p2, (0, 255, 255), 4, cv2.LINE_AA)
            if 'knee' in angles and angles['knee'] > 0:
                p1 = tuple(map(int, unified_lm['hip']))
                p2 = tuple(map(int, unified_lm['knee']))
                p3 = tuple(map(int, unified_lm['ankle']))
                core.draw_angle_arc(frame, p1, p2, p3, angles['knee'], (0, 255, 0))
        if out_writer:
            out_writer.write(frame)
        try:
            cv2.imshow('Fitframe AI Video Analysis', frame)
            if cv2.waitKey(1) == ord('q'):
                break
        except Exception:
            pass
    cap.release()
    if out_writer:
        out_writer.release()
    try:
        cv2.destroyAllWindows()
    except Exception:
        pass
    if not frames_data:
        print('No valid tracking landmarks found in video.')
        sys.exit(1)
    df = pd.DataFrame([f['angles'] for f in frames_data])
    df['frame_idx'] = [f['frame_idx'] for f in frames_data]
    df = df[df['knee'] > 0]
    if df.empty:
        print('No active pedaling frames detected.')
        sys.exit(1)
    idx_bdc = df['knee'].idxmax()
    vals_bdc = df.loc[idx_bdc]
    idx_tdc = df['knee'].idxmin()
    vals_tdc = df.loc[idx_tdc]
    facing_right = frames_data[0]['side'] != 'left'
    best_x = -1000000000.0 if facing_right else 1000000000.0
    idx_front = 0
    target_k = 'toe'
    for i, f in enumerate(frames_data):
        if target_k in f['landmarks']:
            x = f['landmarks'][target_k][0]
            if facing_right:
                if x > best_x:
                    best_x = x
                    idx_front = i
            elif x < best_x:
                best_x = x
                idx_front = i
    vals_front = df.iloc[idx_front]
    stats = {'knee_ext_max': float(df['knee'].max()), 'knee_flex_min': float(df['knee'].min()), 'hip_closed_min': float(df['hip'].min()), 'back_avg': float(df['back'].mean()), 'back_range': float(df['back'].max() - df['back'].min()), 'arm_avg': float(df['arm_torso'].mean()), 'neck_avg': float(df['neck'].mean()), 'wrist_tilt_avg': float(df['wrist_tilt'].mean()), 'foot_angle_avg': float(df.get('foot_angle', pd.Series([0])).mean())}
    print('Generating Quad-View Snapshots (In-Memory)...')

    def render_snapshot(frame_data_idx: int, filename: str, title: str, overlay_metrics: dict) -> str:
        f_entry = frames_data[frame_data_idx]
        img = f_entry['frame_raw'].copy()
        lm = f_entry['landmarks']
        clean_lm = f_entry['clean_lm']
        if 'ankle' in lm and 'heel' in lm and ('toe' in lm):
            a = tuple(map(int, lm['ankle']))
            h = tuple(map(int, lm['heel']))
            t = tuple(map(int, lm['toe']))
            pts = np.array([a, h, t], np.int32)
            cv2.polylines(img, [pts], True, (0, 255, 255), 2)
            cv2.fillPoly(img, [pts], (0, 100, 100))
        skel = [('shoulder', 'elbow'), ('elbow', 'wrist'), ('shoulder', 'hip'), ('hip', 'knee'), ('knee', 'ankle')]
        for k1, k2 in skel:
            if k1 in lm and k2 in lm:
                p1, p2 = (tuple(map(int, lm[k1])), tuple(map(int, lm[k2])))
                cv2.line(img, p1, p2, (0, 255, 255), 4, cv2.LINE_AA)
        for k, v in clean_lm.items():
            if f_entry['side'] in k or 'nose' in k:
                try:
                    cv2.circle(img, tuple(map(int, v)), 6, (0, 0, 255), -1)
                except Exception:
                    pass
        cv2.putText(img, title, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3)
        y = 100
        for k, v in overlay_metrics.items():
            label = f'{k}: {v:.1f}'
            cv2.putText(img, label, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
            y += 40
        path = os.path.join(out_dir, filename)
        cv2.imwrite(path, img)
        return path
    snap_tdc = render_snapshot(df.index.get_loc(idx_tdc), 'quad_tdc.jpg', 'Top (TDC)', {'Knee Flex': vals_tdc['knee'], 'Hip Closed': vals_tdc['hip']})
    snap_bdc = render_snapshot(df.index.get_loc(idx_bdc), 'quad_bdc.jpg', 'Bottom (BDC)', {'Knee Ext': vals_bdc['knee'], 'Hip Open': vals_bdc['hip']})
    snap_front = render_snapshot(idx_front, 'quad_front.jpg', 'Front (Power)', {'Knee': vals_front['knee'], 'Foot Ang': vals_front.get('foot_angle', 0.0)})
    snap_over = render_snapshot(df.index.get_loc(idx_bdc), 'quad_overall.jpg', 'Overall Position', {'Back': stats['back_avg'], 'Neck': stats['neck_avg'], 'Foot (Avg)': stats['foot_angle_avg']})
    clinical_data = {'stats': stats}
    print('Generating AI Analysis (Gemini)...')
    ai_text = ai_report.generate_ai_analysis(stats, [], api_key=args.api_key, discipline=args.discipline, symptom=args.symptom)
    input_filename = os.path.splitext(os.path.basename(args.input))[0]
    pdf_report_path = os.path.join(out_dir, f'video report on {input_filename}.pdf')
    print(f"Generating Quad-View Fit Report to '{pdf_report_path}'...")
    report.generate_quad_report(snap_tdc, snap_bdc, snap_front, snap_over, clinical_data, pdf_report_path, ai_text)
    print('Video analysis complete.')
if __name__ == '__main__':
    main()
