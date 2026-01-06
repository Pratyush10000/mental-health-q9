🧠 PHQ-9 Mental Health Risk Assessment (Explainable AI)

A web-based mental health awareness tool that estimates emotional distress levels using the PHQ-9 questionnaire, powered by XGBoost regression and SHAP explainability.

⚠️ This project is intended for educational and awareness purposes only. It is not a medical diagnostic tool.

🔍 Project Overview

Mental health assessments often rely on static scores without clear explanations.
This project aims to make mental health prediction:

Explainable (why the model made a decision)

Human-centric (empathetic, supportive language)

Transparent (confidence, severity gauge, explanations)

Accessible (simple web interface)

The system predicts a PHQ-9 score, maps it to a severity level, and explains the result using SHAP values in plain, supportive language.

✨ Key Features

✅ PHQ-9 based mental health scoring

📈 XGBoost Regression for continuous severity estimation

🧠 SHAP Explainability (feature-level explanations)

🎯 Risk severity levels: Minimal → Severe

📊 Confidence bar & severity gauge

💬 Empathetic, human-readable explanations

🤝 Supportive (non-medical) suggestions

🌐 Flask-based web interface

🧠 Why PHQ-9?

PHQ-9 is a clinically validated questionnaire widely used to assess depression severity.

Unlike simple binary classification, PHQ-9:

Produces an ordinal score (0–27)

Represents severity on a continuous scale

👉 Therefore, regression is more suitable than pure classification.

⚙️ Model & Approach
🔹 Model

XGBoost Regressor

Predicts continuous PHQ-9 score

🔹 Why Regression (not just classification)?

Preserves symptom severity nuance

Allows smoother severity transitions

Improves interpretability

🔹 Explainability

SHAP values identify which symptoms influenced predictions most

Explanations are converted into empathetic text

🧱 Project Structure
Mental-Health-PHQ9/
│
├── app/
│   ├── app.py                 # Flask application
│   ├── templates/
│   │   └── index.html         # Frontend UI
│   └── static/
│       └── style.css          # Styling
│
├── model/
│   ├── xgb_reg.pkl            # Trained XGBoost model
│   └── explainer.pkl          # SHAP explainer
│
├── notebooks/
│   └── PHQ9_Model_Training.ipynb  # Model training & analysis
│
├── data/
│   └── PHQ-9.csv              # Dataset
│
├── requirements.txt
└── README.md

🚀 How to Run the Project (Step-by-Step)
1️⃣ Clone the repository
git clone https://github.com/your-username/Mental-Health-PHQ9.git
cd Mental-Health-PHQ9

2️⃣ Create & activate virtual environment

Windows

python -m venv venv
venv\Scripts\activate


Linux / macOS

python3 -m venv venv
source venv/bin/activate

3️⃣ Install dependencies
pip install -r requirements.txt

4️⃣ (Optional) Train the model yourself

Open the notebook:

jupyter notebook notebooks/PHQ9_Model_Training.ipynb


Run all cells to:

Train XGBoost regression model

Generate SHAP explainer

Save .pkl files to /model

(You can skip this if model files already exist.)

5️⃣ Run the Flask app
cd app
python app.py

6️⃣ Open in browser
http://127.0.0.1:5000

🖥️ Web Interface Preview

Users can:

Answer PHQ-9 questions

View predicted score & severity

See confidence level

Understand why the model reached that conclusion

Receive supportive suggestions

🧪 Example Output
{
  "phq_score": 4.05,
  "severity": "Mild",
  "confidence": 75.77,
  "explanation": [
    "You reported fewer difficulties related to low energy or fatigue.",
    "You’ve been experiencing difficulty concentrating, which may be contributing to your emotional state."
  ]
}

⚠️ Ethical Considerations

This tool does not replace professional care

No medical advice is provided

Explanations are designed to be supportive and non-alarming

Users are encouraged to seek help if distress feels overwhelming

🛠️ Tech Stack

Python

XGBoost

SHAP

Scikit-learn

Flask

HTML / CSS / JavaScript

📌 Future Improvements

User progress tracking

Multilingual support

Cloud deployment

Clinician-oriented analytics dashboard

👤 Author

Pratyush Kumar Dubey
B.Tech Computer Science (Final Year)
Interest areas: Machine Learning, Explainable AI, Web Developme