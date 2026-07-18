import os
from typing import Dict, List, Optional
from dotenv import load_dotenv
from google import genai
load_dotenv()

def generate_ai_analysis(angles: Dict[str, float], recommendations: List[str], api_key: Optional[str]=None, discipline: str='Road', symptom: Optional[str]=None) -> str:
    key = api_key or os.getenv('GOOGLE_API_KEY')
    if not key:
        return 'AI Analysis Unavailable: No Google API Key provided. Pass --api_key or set GOOGLE_API_KEY env var.'
    try:
        client = genai.Client(api_key=key)
        prompt = f"""\n        You are an expert professional bike fitter and biomechanist (like those at MyVeloFit or Retul).\n\n        Please analyze the following biomechanical data for a {discipline.upper()} cyclist/triathlete:\n\n        **Rider Discipline:** {discipline.capitalize()}\n        **Reported Pain Symptom:** {(symptom if symptom else 'None reported')}\n\n        **Observed Biomechanical Angles:**\n        - Knee Extension (Max / BDC): {angles.get('knee_ext_max', angles.get('knee', 'N/A'))} degrees\n        - Knee Flexion (Min / TDC): {angles.get('knee_flex_min', 'N/A')} degrees\n        - Hip Flexion (Closed / TDC): {angles.get('hip_closed_min', angles.get('hip', 'N/A'))} degrees\n        - Back Angle (Avg): {angles.get('back_avg', angles.get('back', 'N/A'))} degrees\n        - Shoulder/Arm Angle (Avg): {angles.get('arm_avg', angles.get('arm_torso', 'N/A'))} degrees\n        - Neck/Back Arch: {angles.get('neck_avg', angles.get('neck', 'N/A'))} degrees\n        - Wrist Tilt: {angles.get('wrist_tilt_avg', angles.get('wrist_tilt', 'N/A'))} degrees\n\n        **Your Task:**\n        1. Evaluate the rider's position specifically for {discipline.capitalize()} riding (considering aerodynamic tuck vs road comfort).\n        2. Address any reported pain symptoms ({symptom}) with clear biomechanical root causes and fix instructions.\n        3. Explain *why* recommended adjustments (saddle height, setback, stem reach, aerobar pads) are necessary for power output and joint health.\n        4. Keep the tone professional, clinical, encouraging, and succinct (max 300 words).\n\n        **IMPORTANT:**\n        End your response with this exact line:\n        "Created with love and passion for cycling and engineering by Oliver"\n        """
        response = client.models.generate_content(model='gemini-3.6-flash', contents=prompt)
        text = response.text or ''
        watermark = 'Created with love and passion for cycling and engineering by Oliver'
        if watermark not in text:
            text += f'\n\n{watermark}'
        return text
    except Exception as e:
        return f'AI Analysis Failed: {str(e)}'
