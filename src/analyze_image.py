import argparse
import os
import sys
import cv2
import numpy as np
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src import ai_report, core, perspective_corrector, report, tracking, vision_optimizer

def main():
    parser = argparse.ArgumentParser(description='Fitframe AI (Image Analysis)')
    parser.add_argument('--input', '-i', type=str, required=True, help='Path to input image file')
    parser.add_argument('--output', '-o', type=str, help='Path to save annotated output image')
    parser.add_argument('--calibrate', action='store_true', help='Enable interactive scale calibration mode')
    parser.add_argument('--measure_bike', action='store_true', help='Enable bike frame geometry measurement mode')
    parser.add_argument('--model', type=str, default='yolo11x-pose.pt', help='Path to YOLO pose model weights (default: yolo11x-pose.pt)')
    parser.add_argument('--discipline', type=str, default='auto', choices=['auto', 'road', 'triathlon'], help='Rider stance profile')
    parser.add_argument('--symptom', type=str, help='Rider pain symptom (front_knee_pain, back_knee_pain, lower_back_pain, hand_numbness)')
    parser.add_argument('--rectify', action='store_true', help='Enable optical perspective tilt correction')
    parser.add_argument('--api_key', type=str, help='Google Gemini API Key (or set GOOGLE_API_KEY env var)')
    args = parser.parse_args()
    image = cv2.imread(args.input)
    if image is None:
        print(f"Error: Could not load image file at '{args.input}'.")
        sys.exit(1)
    calibrator = core.BikeCalibrator()
    if args.calibrate:
        print('--- CALIBRATION MODE ---')
        print('Please click two endpoints of a known reference object (e.g., 62.2cm wheel rim).')
        print('Press any key after selecting two points.')
        points = []

        def mouse_callback(event, x, y, flags, param):
            if event == cv2.EVENT_LBUTTONDOWN and len(points) < 2:
                points.append((x, y))
                cv2.circle(image, (x, y), 5, (0, 0, 255), -1)
                try:
                    cv2.imshow('Calibration', image)
                except Exception:
                    pass
                if len(points) == 2:
                    cv2.line(image, points[0], points[1], (0, 0, 255), 2)
                    try:
                        cv2.imshow('Calibration', image)
                    except Exception:
                        pass
        try:
            cv2.imshow('Calibration', image)
            cv2.setMouseCallback('Calibration', mouse_callback)
            cv2.waitKey(0)
            cv2.destroyWindow('Calibration')
        except Exception as e:
            print(f'Calibration window skipped / unavailable: {e}')
        if len(points) == 2:
            calibrator.calibrate(points[0], points[1], ref_cm=62.2)
            if calibrator.px_per_cm:
                print(f'Calibration successful: {calibrator.px_per_cm:.2f} px/cm')
        else:
            print('Calibration skipped (insufficient points selected).')
    if args.measure_bike:
        print('--- BIKE GEOMETRY MEASUREMENT MODE ---')
        print('Please click 3 points in order: 1. Bottom Bracket (BB), 2. Saddle, 3. Handlebar.')
        print('Press any key after selecting 3 points.')
        bike_pts = []
        labels = ['BB', 'Saddle', 'Handlebar']

        def bike_mouse_callback(event, x, y, flags, param):
            if event == cv2.EVENT_LBUTTONDOWN and len(bike_pts) < 3:
                bike_pts.append((x, y))
                idx = len(bike_pts) - 1
                cv2.circle(image, (x, y), 6, (255, 0, 0), -1)
                cv2.putText(image, labels[idx], (x + 10, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
                try:
                    cv2.imshow('Bike Measurement', image)
                except Exception:
                    pass
        try:
            cv2.imshow('Bike Measurement', image)
            cv2.setMouseCallback('Bike Measurement', bike_mouse_callback)
            cv2.waitKey(0)
            cv2.destroyWindow('Bike Measurement')
        except Exception as e:
            print(f'Bike measurement window skipped / unavailable: {e}')
        if len(bike_pts) == 3:
            geom = calibrator.measure_geometry(bike_pts[0], bike_pts[1], bike_pts[2])
            print(f"Bike Geometry: Saddle Height = {geom['saddle_height']:.1f} cm, Stack = {geom['stack']:.1f} cm, Reach = {geom['reach']:.1f} cm")
        else:
            print('Bike measurement skipped (insufficient points selected).')
    if args.rectify:
        corrector = perspective_corrector.PerspectiveCorrector()
        image, tilt_deg = corrector.rectify_perspective(image)
        if abs(tilt_deg) > 0.5:
            print(f'Camera tilt detected ({tilt_deg:.1f}°). Optical perspective rectified.')
    print(f'Loading Pose Tracking Engine ({args.model})...')
    detector = tracking.PoseDetector(model_path=args.model)
    results = detector.predict(image)
    if not results:
        print('No pose detected in image.')
        sys.exit(1)
    lm_dict = detector.get_landmarks_dict(results, image.shape)
    if not lm_dict:
        print('Pose detected, but keypoint extraction returned empty.')
        sys.exit(1)
    optimizer = vision_optimizer.VisionOptimizer()
    lm_dict = optimizer.refine_subpixel_landmarks(image, lm_dict)
    angles = core.analyze_posture(lm_dict)
    knee_angle = angles.get('knee', 0.0)
    hip_angle = angles.get('hip', 0.0)
    elbow_angle = angles.get('elbow', 0.0)
    feedback_lines, saddle_adj, reach_adj, saddle_setback_adj, stack_adj = core.get_feedback(knee_angle, elbow_angle, discipline=args.discipline, symptom=args.symptom, angles=angles)
    for k, v in lm_dict.items():
        if isinstance(v, (list, tuple, np.ndarray)) and len(v) >= 2:
            if v[0] == 0 and v[1] == 0:
                continue
            cv2.circle(image, (int(v[0]), int(v[1])), 6, (0, 255, 255), -1)
            cv2.putText(image, k, (int(v[0]) + 10, int(v[1])), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    skeleton = [('shoulder', 'elbow'), ('elbow', 'wrist'), ('shoulder', 'hip'), ('hip', 'knee'), ('knee', 'ankle'), ('ankle', 'foot')]
    for p1, p2 in skeleton:
        if p1 in lm_dict and p2 in lm_dict:
            pt1 = (int(lm_dict[p1][0]), int(lm_dict[p1][1]))
            pt2 = (int(lm_dict[p2][0]), int(lm_dict[p2][1]))
            if pt1 != (0, 0) and pt2 != (0, 0):
                cv2.line(image, pt1, pt2, (255, 255, 255), 2)
    overlay = image.copy()
    panel_h, panel_w = (320, 460)
    cv2.rectangle(overlay, (0, 0), (panel_w, panel_h), (0, 0, 0), -1)
    alpha = 0.65
    cv2.addWeighted(overlay, alpha, image, 1 - alpha, 0, image)
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.6
    color_text = (255, 255, 255)
    color_val = (0, 255, 255)
    thick = 1
    line_spacing = 30
    x_start = 20
    y_start = 40
    cv2.putText(image, 'Fitframe AI', (x_start, y_start), font, 0.75, (0, 255, 0), 2)
    y_start += 10
    cv2.putText(image, 'Knee Angle:', (x_start, y_start + line_spacing), font, font_scale, color_text, thick)
    cv2.putText(image, f'{int(round(knee_angle))} deg', (x_start + 120, y_start + line_spacing), font, font_scale, color_val, 2)
    cv2.putText(image, 'Hip Angle:', (x_start, y_start + 2 * line_spacing), font, font_scale, color_text, thick)
    cv2.putText(image, f'{int(round(hip_angle))} deg', (x_start + 120, y_start + 2 * line_spacing), font, font_scale, color_val, 2)
    cv2.putText(image, 'Elbow Angle:', (x_start, y_start + 3 * line_spacing), font, font_scale, color_text, thick)
    cv2.putText(image, f'{int(round(elbow_angle))} deg', (x_start + 125, y_start + 3 * line_spacing), font, font_scale, color_val, 2)
    y_feedback = y_start + 4 * line_spacing + 10
    cv2.putText(image, 'Adjustments:', (x_start, y_feedback), font, 0.7, (0, 255, 0), 2)
    y_feedback += 30
    if saddle_adj.get('value', 0.0) > 0:
        cv2.putText(image, f"Saddle Height: {saddle_adj['direction']} {saddle_adj['value']:.1f} cm", (x_start, y_feedback), font, 0.55, (0, 100, 255), 2)
        y_feedback += 25
    if saddle_setback_adj.get('value', 0.0) > 0:
        cv2.putText(image, f"Saddle Fore/Aft: {saddle_setback_adj['direction']} {saddle_setback_adj['value']:.1f} cm", (x_start, y_feedback), font, 0.55, (0, 100, 255), 2)
        y_feedback += 25
    if reach_adj.get('value', 0.0) > 0:
        cv2.putText(image, f"Stem Reach: {reach_adj['direction']} {reach_adj['value']:.1f} cm", (x_start, y_feedback), font, 0.55, (0, 100, 255), 2)
        y_feedback += 25
    if stack_adj.get('value', 0.0) > 0:
        cv2.putText(image, f"Stem Stack: {stack_adj['direction']} {stack_adj['value']:.1f} cm", (x_start, y_feedback), font, 0.55, (0, 100, 255), 2)
    output_img_path = args.output if args.output else 'output/analyzed_image.jpg'
    os.makedirs(os.path.dirname(output_img_path) or '.', exist_ok=True)
    cv2.imwrite(output_img_path, image)
    print(f"Annotated result image saved to '{output_img_path}'.")
    full_recs = feedback_lines.copy()
    if saddle_adj.get('value', 0.0) > 0:
        full_recs.append(f"Saddle Height: {saddle_adj['direction']} {saddle_adj['value']:.1f} cm")
    if saddle_setback_adj.get('value', 0.0) > 0:
        full_recs.append(f"Saddle Fore/Aft: {saddle_setback_adj['direction']} {saddle_setback_adj['value']:.1f} cm")
    if reach_adj.get('value', 0.0) > 0:
        full_recs.append(f"Stem Reach: {reach_adj['direction']} {reach_adj['value']:.1f} cm")
    if stack_adj.get('value', 0.0) > 0:
        full_recs.append(f"Handlebar Stack: {stack_adj['direction']} {stack_adj['value']:.1f} cm")
    print('Generating AI Analysis (Gemini)...')
    ai_text = ai_report.generate_ai_analysis(angles, full_recs, api_key=args.api_key, discipline=args.discipline, symptom=args.symptom)
    input_filename = os.path.splitext(os.path.basename(args.input))[0]
    out_dir = (os.path.dirname(args.output) if args.output else 'output') or 'output'
    os.makedirs(out_dir, exist_ok=True)
    report_path = os.path.join(out_dir, f'image report on {input_filename}.pdf')
    print(f"Generating PDF fit report to '{report_path}'...")
    try:
        report.generate_report(output_img_path, angles, full_recs, report_path, ai_text)
    except Exception as e:
        print(f'Warning: PDF generation encountered an error: {e}')
    if not args.output:
        try:
            cv2.imshow('Fitframe AI Result', image)
            cv2.waitKey(1000)
            cv2.destroyAllWindows()
        except Exception:
            pass
if __name__ == '__main__':
    main()
