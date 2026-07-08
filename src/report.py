from datetime import datetime
import os
from typing import Dict, List, Optional
from fpdf import FPDF

class BikeFitPDF(FPDF):

    def header(self):
        self.set_fill_color(15, 23, 42)
        self.rect(0, 0, 210, 22, 'F')
        self.set_font('Helvetica', 'B', 13)
        self.set_text_color(255, 255, 255)
        self.set_xy(12, 4)
        self.cell(0, 6, 'FITFRAME AI', 0, 1, 'L')
        self.set_font('Helvetica', '', 8.5)
        self.set_text_color(148, 163, 184)
        self.set_xy(12, 11.5)
        self.cell(0, 5, 'Biomechanical Kinematics & Fit Analysis Report', 0, 0, 'L')
        self.set_font('Helvetica', '', 8)
        self.set_xy(140, 11.5)
        self.cell(58, 5, f"Date: {datetime.now().strftime('%b %d, %Y %H:%M')}", 0, 0, 'R')
        self.set_y(26)

    def footer(self):
        self.set_y(-14)
        self.set_draw_color(226, 232, 240)
        self.line(10, 282, 200, 282)
        self.set_font('Helvetica', 'I', 8)
        self.set_text_color(100, 116, 139)
        self.cell(100, 8, 'Created with love and passion for cycling and engineering by Oliver', 0, 0, 'L')
        self.cell(90, 8, f'Page {self.page_no()}', 0, 0, 'R')

    def chapter_title(self, title: str):
        if self.get_y() > 245:
            self.add_page()
        self.set_font('Helvetica', 'B', 10.5)
        self.set_text_color(15, 23, 42)
        self.set_fill_color(241, 245, 249)
        self.set_draw_color(14, 165, 233)
        y = self.get_y()
        self.rect(10, y, 3, 7.5, 'F')
        self.cell(4, 7.5, '', 0, 0)
        self.cell(0, 7.5, f'  {title.upper()}', 0, 1, 'L', True)
        self.ln(2.5)

def sanitize_text(text: str) -> str:
    if not text:
        return ''
    replacements = {'°': ' deg', '–': '-', '—': '-', '’': "'", '‘': "'", '“': '"', '”': '"', '…': '...', '\u200b': ''}
    for orig, rep in replacements.items():
        text = text.replace(orig, rep)
    return text.encode('latin-1', 'replace').decode('latin-1')

def render_markdown_text(pdf: BikeFitPDF, text: str):
    if not text:
        return
    text = sanitize_text(text)
    lines = text.split('\n')
    for line in lines:
        line_str = line.strip()
        if not line_str:
            pdf.ln(1.5)
            continue
        if line_str.startswith('#'):
            clean_head = line_str.lstrip('#').strip()
            pdf.ln(2)
            pdf.set_font('Helvetica', 'B', 9.5)
            pdf.set_text_color(14, 165, 233)
            pdf.cell(4, 5, '>', 0, 0)
            pdf.set_text_color(15, 23, 42)
            pdf.cell(0, 5, f' {clean_head}', 0, 1)
            pdf.ln(1)
        elif line_str.startswith('* ') or line_str.startswith('- '):
            content = line_str[2:].strip()
            if content.startswith('**'):
                parts = content.split('**', 2)
                if len(parts) >= 3:
                    bold_prefix = parts[1]
                    rest_text = parts[2]
                    pdf.set_font('Helvetica', 'B', 9)
                    pdf.set_text_color(14, 165, 233)
                    pdf.cell(5, 5, '  *', 0, 0)
                    pdf.set_text_color(15, 23, 42)
                    pdf.write(5, f' {bold_prefix} ')
                    pdf.set_font('Helvetica', '', 9)
                    pdf.set_text_color(51, 65, 85)
                    pdf.write(5, rest_text)
                    pdf.ln(5)
                    continue
            pdf.set_font('Helvetica', '', 9)
            pdf.set_text_color(14, 165, 233)
            pdf.cell(5, 5, '  *', 0, 0)
            pdf.set_text_color(51, 65, 85)
            pdf.multi_cell(0, 5, f' {content}')
        else:
            clean_p = line_str.replace('**', '').replace('*', '')
            pdf.set_font('Helvetica', '', 9)
            pdf.set_text_color(51, 65, 85)
            pdf.multi_cell(0, 5, clean_p)
            pdf.ln(1)

def generate_quad_report(img_tdc: Optional[str], img_bdc: Optional[str], img_front: Optional[str], img_over: Optional[str], clinical_data: Dict, output_path: str, ai_text: Optional[str]=None):
    pdf = BikeFitPDF()
    pdf.set_auto_page_break(auto=True, margin=16)
    pdf.add_page()
    pdf.chapter_title('Visual Assessment: Quad-Phase Dynamic Analysis')
    quad_h = 52.0
    sample_img = img_tdc or img_bdc or img_front or img_over
    if sample_img and os.path.exists(sample_img):
        try:
            import cv2
            img_t = cv2.imread(sample_img)
            if img_t is not None:
                h_px, w_px = img_t.shape[:2]
                calc_h = 92.0 * (h_px / w_px)
                quad_h = min(65.0, calc_h)
        except Exception:
            pass
    y1 = pdf.get_y()
    if img_tdc and os.path.exists(img_tdc):
        pdf.image(img_tdc, x=10, y=y1, w=92, h=quad_h)
    if img_front and os.path.exists(img_front):
        pdf.image(img_front, x=106, y=y1, w=92, h=quad_h)
    y2 = y1 + quad_h + 4.0
    if img_bdc and os.path.exists(img_bdc):
        pdf.image(img_bdc, x=10, y=y2, w=92, h=quad_h)
    if img_over and os.path.exists(img_over):
        pdf.image(img_over, x=106, y=y2, w=92, h=quad_h)
    pdf.set_y(y2 + quad_h + 7.0)
    pdf.chapter_title('Dynamic Kinematics Table')
    pdf.set_font('Helvetica', 'B', 8.5)
    pdf.set_fill_color(241, 245, 249)
    pdf.set_text_color(71, 85, 105)
    pdf.set_draw_color(226, 232, 240)
    col_w = [60, 35, 55, 40]
    pdf.cell(col_w[0], 6.5, '  METRIC', 1, 0, 'L', True)
    pdf.cell(col_w[1], 6.5, 'OBSERVED', 1, 0, 'C', True)
    pdf.cell(col_w[2], 6.5, 'TARGET RANGE', 1, 0, 'C', True)
    pdf.cell(col_w[3], 6.5, 'STATUS', 1, 1, 'C', True)
    stats = clinical_data.get('stats', {})
    row_count = 0

    def add_row(metric: str, value: float, target_min: float, target_max: float, unit: str='deg'):
        nonlocal row_count
        pdf.set_font('Helvetica', '', 8.5)
        fill = row_count % 2 == 1
        pdf.set_fill_color(248, 250, 252) if fill else pdf.set_fill_color(255, 255, 255)
        pdf.set_text_color(15, 23, 42)
        pdf.cell(col_w[0], 6.5, f'  {metric}', 1, 0, 'L', fill)
        pdf.cell(col_w[1], 6.5, f'{value:.1f} {unit}' if value > 0 else 'N/A', 1, 0, 'C', fill)
        pdf.cell(col_w[2], 6.5, f'{target_min} - {target_max} {unit}', 1, 0, 'C', fill)
        if value <= 0:
            status = 'N/A'
            pdf.set_text_color(100, 116, 139)
        elif target_min <= value <= target_max:
            status = 'Optimal'
            pdf.set_text_color(22, 163, 74)
        elif value < target_min:
            status = 'Low Angle'
            pdf.set_text_color(220, 38, 38)
        else:
            status = 'High Angle'
            pdf.set_text_color(220, 38, 38)
        pdf.cell(col_w[3], 6.5, status, 1, 1, 'C', fill)
        pdf.set_text_color(15, 23, 42)
        row_count += 1
    add_row('Knee Extension (BDC)', stats.get('knee_ext_max', 0.0), 140, 150)
    add_row('Knee Flexion (TDC)', stats.get('knee_flex_min', 0.0), 70, 110)
    add_row('Hip Flexion (Closed)', stats.get('hip_closed_min', 0.0), 45, 55)
    add_row('Torso Angle (Avg)', stats.get('back_avg', 0.0), 40, 50)
    add_row('Shoulder Angle', stats.get('arm_avg', 0.0), 80, 100)
    if 'neck_avg' in stats and stats['neck_avg'] > 0:
        add_row('Neck/Back Arch', stats['neck_avg'], 130, 160)
    if 'wrist_tilt_avg' in stats and stats['wrist_tilt_avg'] > 0:
        add_row('Wrist Tilt', stats['wrist_tilt_avg'], 0, 20)
    pdf.ln(4)
    if ai_text:
        if pdf.get_y() > 180:
            pdf.add_page()
        pdf.chapter_title('AI Coach Biomechanical Verdict')
        render_markdown_text(pdf, ai_text)
    out_dir = os.path.dirname(output_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    pdf.output(output_path)
    print(f'Report saved: {output_path}')

def generate_report(image_path: Optional[str], angles_dict: Dict[str, float], recommendations: List[str], output_path: str='output/report.pdf', ai_text: Optional[str]=None):
    pdf = BikeFitPDF()
    pdf.set_auto_page_break(auto=True, margin=16)
    pdf.add_page()
    pdf.chapter_title('Biomechanical Capture & Joint Angles')
    if image_path and os.path.exists(image_path):
        try:
            import cv2
            img_temp = cv2.imread(image_path)
            if img_temp is not None:
                h_px, w_px = img_temp.shape[:2]
                w_mm = 165.0
                h_mm = w_mm * (h_px / w_px)
                if h_mm > 85.0:
                    h_mm = 85.0
                    w_mm = h_mm * (w_px / h_px)
                x_pos = (210.0 - w_mm) / 2.0
                y_pos = pdf.get_y()
                pdf.image(image_path, x=x_pos, y=y_pos, w=w_mm, h=h_mm)
                pdf.set_y(y_pos + h_mm + 6.0)
            else:
                y_pos = pdf.get_y()
                pdf.image(image_path, x=22, y=y_pos, w=166, h=80)
                pdf.set_y(y_pos + 86)
        except Exception:
            y_pos = pdf.get_y()
            pdf.image(image_path, x=22, y=y_pos, w=166, h=80)
            pdf.set_y(y_pos + 86)
    else:
        pdf.set_font('Helvetica', 'I', 9)
        pdf.set_text_color(100, 116, 139)
        pdf.cell(0, 8, txt='[Image capture not available]', ln=True)
        pdf.ln(3)
    pdf.chapter_title('Biomechanical Kinematics Summary')
    pdf.set_font('Helvetica', 'B', 8.5)
    pdf.set_fill_color(241, 245, 249)
    pdf.set_text_color(71, 85, 105)
    pdf.set_draw_color(226, 232, 240)
    col_w = [60, 35, 55, 40]
    pdf.cell(col_w[0], 6.5, '  METRIC', 1, 0, 'L', True)
    pdf.cell(col_w[1], 6.5, 'OBSERVED', 1, 0, 'C', True)
    pdf.cell(col_w[2], 6.5, 'TARGET RANGE', 1, 0, 'C', True)
    pdf.cell(col_w[3], 6.5, 'STATUS', 1, 1, 'C', True)
    metrics = [('Knee Extension', angles_dict.get('knee', 0.0), 140, 150), ('Hip Flexion', angles_dict.get('hip', 0.0), 45, 55), ('Elbow Angle', angles_dict.get('elbow', 0.0), 90, 120), ('Torso Angle', angles_dict.get('back', 0.0), 40, 50)]
    for idx, (metric, val, t_min, t_max) in enumerate(metrics):
        pdf.set_font('Helvetica', '', 8.5)
        fill = idx % 2 == 1
        pdf.set_fill_color(248, 250, 252) if fill else pdf.set_fill_color(255, 255, 255)
        pdf.set_text_color(15, 23, 42)
        pdf.cell(col_w[0], 6.5, f'  {metric}', 1, 0, 'L', fill)
        pdf.cell(col_w[1], 6.5, f'{int(round(val))} deg' if val > 0 else 'N/A', 1, 0, 'C', fill)
        pdf.cell(col_w[2], 6.5, f'{t_min} - {t_max} deg', 1, 0, 'C', fill)
        if val <= 0:
            status = 'N/A'
            pdf.set_text_color(100, 116, 139)
        elif t_min <= val <= t_max:
            status = 'Optimal'
            pdf.set_text_color(22, 163, 74)
        elif val < t_min:
            status = 'Low Angle'
            pdf.set_text_color(220, 38, 38)
        else:
            status = 'High Angle'
            pdf.set_text_color(220, 38, 38)
        pdf.cell(col_w[3], 6.5, status, 1, 1, 'C', fill)
        pdf.set_text_color(15, 23, 42)
    pdf.ln(3)
    pdf.chapter_title('Fit Adjustments & Action Items')
    pdf.set_font('Helvetica', size=9)
    pdf.set_text_color(30, 41, 59)
    if recommendations:
        for rec in recommendations:
            rec_clean = sanitize_text(rec)
            pdf.set_font('Helvetica', 'B', 9)
            pdf.set_text_color(14, 165, 233)
            pdf.cell(5, 5, '>', 0, 0)
            pdf.set_font('Helvetica', '', 9)
            pdf.set_text_color(30, 41, 59)
            pdf.cell(0, 5, f'  {rec_clean}', 0, 1)
    else:
        pdf.set_text_color(22, 163, 74)
        pdf.cell(0, 5.5, '  Your position is within optimal biomechanical ranges! No adjustments needed.', 0, 1)
    pdf.ln(3)
    if ai_text:
        if pdf.get_y() > 160:
            pdf.add_page()
        pdf.chapter_title('AI Coach Biomechanical Insight')
        render_markdown_text(pdf, ai_text)
    out_dir = os.path.dirname(output_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    pdf.output(output_path)
    print(f'Report saved: {output_path}')
