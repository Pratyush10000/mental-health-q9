from flask import Flask, request, jsonify, render_template, send_file
import pickle
import numpy as np
import pandas as pd
from datetime import datetime
import io

# ===== PDF (SAFE & STABLE) =====
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

# ===============================
# App setup
# ===============================
app = Flask(__name__)

# ===============================
# Load model & SHAP explainer
# ===============================
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATH = os.path.join(BASE_DIR, "model", "xgb_reg.pkl")
EXPLAINER_PATH = os.path.join(BASE_DIR, "model", "explainer.pkl")

with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

with open(EXPLAINER_PATH, "rb") as f:
    explainer = pickle.load(f)


print("✅ Model & explainer loaded successfully")

# ===============================
# Feature order
# ===============================
FEATURES = [
    "Little interest or pleasure in doing things",
    "Feeling down, depressed, or hopeless",
    "Trouble falling or staying asleep, or sleeping too much",
    "Feeling tired or having little energy",
    "Poor appetite or overeating",
    "Feeling bad about yourself—or that you are a failure or have let yourself or your family down",
    "Trouble concentrating on things, such as reading the newspaper or watching television",
    "Moving or speaking so slowly that other people could have noticed? Or the opposite—being so fidgety or restless that you have been moving around a lot more than usual",
    "Thoughts that you would be better off dead or of hurting yourself in some way",
    "Age",
    "Gender",
    "Sleep Quality",
    "Study Pressure",
    "Financial Pressure"
]

# ===============================
# Human-readable names
# ===============================
FEATURE_MAP = {
    "Little interest or pleasure in doing things": "loss of interest or enjoyment",
    "Feeling down, depressed, or hopeless": "low mood or sadness",
    "Trouble falling or staying asleep, or sleeping too much": "sleep difficulties",
    "Feeling tired or having little energy": "low energy or fatigue",
    "Poor appetite or overeating": "changes in appetite",
    "Feeling bad about yourself—or that you are a failure or have let yourself or your family down": "negative self-perception",
    "Trouble concentrating on things, such as reading the newspaper or watching television": "difficulty concentrating",
    "Moving or speaking so slowly that other people could have noticed? Or the opposite—being so fidgety or restless that you have been moving around a lot more than usual": "restlessness or slowed movement",
    "Thoughts that you would be better off dead or of hurting yourself in some way": "distressing or harmful thoughts"
}

# ===============================
# Severity mapping
# ===============================
def phq_severity(score):
    if score <= 4: return "Minimal"
    elif score <= 9: return "Mild"
    elif score <= 14: return "Moderate"
    elif score <= 19: return "Moderately Severe"
    else: return "Severe"

# ===============================
# SHAP explanation
# ===============================
def generate_explanation(shap_values, feature_names, top_k=5):
    pairs = list(zip(feature_names, shap_values))
    pairs.sort(key=lambda x: abs(x[1]), reverse=True)

    explanations = []
    for feature, value in pairs[:top_k]:
        readable = FEATURE_MAP.get(feature, feature.lower())
        if value > 0:
            explanations.append(
                f"You’ve been experiencing {readable}, which may be contributing to your emotional state."
            )
        else:
            explanations.append(
                f"You reported fewer difficulties related to {readable}, which appears to be a positive factor."
            )
    return explanations

# ===============================
# Suggestions
# ===============================
SUGGESTION_MAP = {
    "low energy or fatigue": "Prioritizing rest and a consistent sleep routine may help.",
    "sleep difficulties": "Reducing screen time before bed may improve sleep quality.",
    "difficulty concentrating": "Short focused sessions with breaks may help.",
    "negative self-perception": "Practicing self-compassion may be beneficial.",
    "changes in appetite": "Regular balanced meals can support wellbeing.",
    "restlessness or slowed movement": "Light physical activity may help.",
    "distressing or harmful thoughts": "Reaching out to trusted support may help."
}

def generate_suggestions(explanations):
    suggestions = []
    for text in explanations:
        for key, val in SUGGESTION_MAP.items():
            if key in text:
                suggestions.append(val)
    return list(dict.fromkeys(suggestions))[:3]

# ===============================
# UI
# ===============================
@app.route("/")
def home():
    return render_template("index.html")

# ===============================
# Prediction API
# ===============================
@app.route("/predict", methods=["POST"])
def predict():
    data = request.json
    X = pd.DataFrame([data], columns=FEATURES)

    phq_score = float(model.predict(X)[0])
    severity = phq_severity(phq_score)

    shap_vals = explainer(X).values[0]
    explanation = generate_explanation(shap_vals, FEATURES)

    confidence = round(min(95, max(60, 100 - np.std(shap_vals) * 50)), 2)

    return jsonify({
        "phq_score": round(phq_score, 2),
        "severity": severity,
        "confidence": confidence,
        "summary": f"Assessment indicates {severity} emotional distress.",
        "explanation": explanation,
        "suggestions": generate_suggestions(explanation)
    })

# ===============================
# PDF Download (FIXED)
# ===============================
@app.route("/download-report", methods=["POST"])
def download_report():
    data = request.json
    X = pd.DataFrame([data], columns=FEATURES)

    phq_score = float(model.predict(X)[0])
    severity = phq_severity(phq_score)

    shap_vals = explainer(X).values[0]
    explanation = generate_explanation(shap_vals, FEATURES)

    confidence = round(min(95, max(60, 100 - np.std(shap_vals) * 50)), 2)
    suggestions = generate_suggestions(explanation)

    buffer = io.BytesIO()
    c = canvas.Canvas(buffer, pagesize=A4)

    y = 800
    c.setFont("Helvetica-Bold", 16)
    c.drawString(50, y, " Mental Health Assessment Report")
    y -= 40

    c.setFont("Helvetica", 11)
    c.drawString(50, y, f"Date: {datetime.now().strftime('%d %b %Y')}")
    y -= 20
    c.drawString(50, y, f"PHQ Score: {round(phq_score, 2)}")
    y -= 20
    c.drawString(50, y, f"Severity: {severity}")
    y -= 20
    c.drawString(50, y, f"Confidence: {confidence}%")
    y -= 30

    c.setFont("Helvetica-Bold", 12)
    c.drawString(50, y, "Key Factors")
    y -= 20
    c.setFont("Helvetica", 11)
    for e in explanation:
        c.drawString(60, y, f"- {e}")
        y -= 15

    y -= 20
    c.setFont("Helvetica-Bold", 12)
    c.drawString(50, y, "Suggestions")
    y -= 20
    c.setFont("Helvetica", 11)
    for s in suggestions:
        c.drawString(60, y, f"- {s}")
        y -= 15

    c.showPage()
    c.save()
    buffer.seek(0)

    return send_file(
        buffer,
        as_attachment=True,
        download_name="PHQ9_Report.pdf",
        mimetype="application/pdf"
    )

# ===============================
# Run
# ===============================
if __name__ == "__main__":
    app.run(debug=True)
