# 🚴‍♂️ Fitframe AI

> **Get a professional bike fit from your phone's photos or videos in seconds — 100% free!**

![Fitframe AI Analysis Preview](assets/examples/images/4_result.jpg)

---

## 💡 What is Fitframe AI?

Professional bike fitting sessions at a shop usually cost **$300 to $500**. Without a proper fit, many cyclists suffer from avoidable knee pain, lower back fatigue, and hand numbness.

**Fitframe AI** brings professional bike fitting directly to your home computer. Simply upload a side-profile photo or video of you on your bike, and the app will automatically:

1. **Track your key joints** (hip, knee, ankle, shoulder, elbow, wrist).
2. **Calculate your riding posture angles**.
3. **Give you clear, step-by-step bike adjustments** (e.g., *"Raise saddle 1.5 cm"*, *"Shorten stem reach 1.0 cm"*).
4. **Generate a PDF Fit Report** summarizing your fit results and personalized AI recommendations.

---

## 🚀 Quick Start Guide

### Step 1: Clone Repository & Install Dependencies
Open your terminal (PowerShell on Windows or Terminal on Mac/Linux) and run:

```bash
# 1. Clone the repository from GitHub
git clone https://github.com/ollieso2134/fitframe-ai.git
cd "fitframe-ai"

# 2. Install dependencies
pip install -r requirements.txt
```

---

### Step 2: Run Your First Analysis

#### 📸 Option A: Analyze a Photo
```bash
python src/analyze_image.py --input assets/examples/images/3.webp
```

#### 🎥 Option B: Analyze a Video
```bash
python src/analyze_video.py --input assets/examples/videos/testvideo2.mp4 --output_video output/result_video.mp4
```

*All annotated photos, videos, and PDF fit reports will automatically be saved to your `output/` folder!*

---

## 🩺 Fixing Knee, Back, or Hand Pain

If you experience pain while riding, pass a `--symptom` flag to get targeted relief adjustments:

```bash
# For front knee pain:
python src/analyze_image.py --input assets/examples/images/3.webp --symptom front_knee_pain

# For lower back pain:
python src/analyze_image.py --input assets/examples/images/2.webp --symptom lower_back_pain

# For hand numbness:
python src/analyze_image.py --input assets/examples/images/3.webp --symptom hand_numbness
```

---

## 🤖 Optional: Enable AI Coach PDF Reports

Want personalized AI coaching notes included inside your PDF reports? You can add a free Google Gemini API key:

**Windows PowerShell:**
```powershell
$env:GOOGLE_API_KEY="YOUR_GEMINI_API_KEY"
```

Or pass it directly in your command:
```bash
python src/analyze_image.py --input assets/examples/images/3.webp --api_key "YOUR_KEY"
```
*(Get a free API key in seconds at [Google AI Studio](https://aistudio.google.com/))*

---

## 📋 What Do The Bike Adjustments Mean?

| Recommendation | What To Adjust On Your Bike |
| :--- | :--- |
| **Saddle Height** | Move your seat **up** or **down** on the seatpost. |
| **Saddle Fore/Aft** | Slide your seat **forward** or **backward** on the seat rails. |
| **Stem Reach** | Swap to a **longer** or **shorter** handlebar stem. |
| **Stem Stack** | Add or remove **headset spacers** under your stem to raise or lower handlebars. |

---

## 📄 Credits

*Created with love and passion for cycling and engineering by **Oliver**.*
