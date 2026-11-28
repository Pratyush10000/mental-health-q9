# PHQ-9 Mental Health Risk Assessment (Explainable AI)

A web app that estimates emotional distress from PHQ-9 questionnaire answers with an XGBoost regression model, then explains each result in plain, supportive language using SHAP.

> **Educational use only.** This is an awareness tool, not a medical diagnosis. If distress feels overwhelming, please talk to a qualified professional.

![The result page: a PHQ score of 11.3 (Moderate), a confidence bar, a severity gauge, the answers that most influenced the result, and supportive suggestions](docs/result.png)

## What it does

- Takes the nine PHQ-9 answers, plus age, gender, sleep quality, study pressure and financial pressure.
- Predicts a continuous PHQ-9 score (0–27) with an XGBoost regressor, and maps it to a severity level from Minimal to Severe.
- Uses SHAP values to find the answers that moved the result most, and turns them into short, empathetic explanations.
- Shows a confidence bar, a severity gauge and up to three supportive, non-medical suggestions.
- Builds a downloadable PDF report.

## Why regression?

PHQ-9 is a clinically validated questionnaire whose total is an ordinal score from 0 to 27. Predicting the score itself, rather than a yes/no class, keeps the nuance of symptom severity, makes the move between severity levels smooth, and makes the result easier to explain.

## How it works

1. `app/templates/index.html` collects the answers and sends them to `POST /predict`.
2. `app/app.py` loads the trained model (`model/xgb_reg.pkl`) and the SHAP explainer (`model/explainer.pkl`) once, at startup.
3. The model predicts the score. The SHAP values for that prediction pick the five most influential answers, which become the plain-language explanations.
4. `POST /download-report` builds the same result as a PDF with ReportLab.

The model was trained in `notebook/PHQ9_Model_Training.ipynb` on `data/phq9.csv`.

## Run it locally

You need Python 3.12.

```bash
git clone https://github.com/Pratyush10000/mental-health-q9.git
cd mental-health-q9
python3.12 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
python app/app.py
```

Then open http://127.0.0.1:5000.

On macOS, XGBoost also needs the OpenMP runtime: `brew install libomp`.

To run it the way a server does, use `gunicorn app.app:app`, the command in the `Procfile`.

### Retrain the model (optional)

Open `notebook/PHQ9_Model_Training.ipynb` and run all cells. It trains the model, builds the SHAP explainer and saves both `.pkl` files to `model/`.

## Example response from `/predict`

```json
{
  "phq_score": 11.3,
  "severity": "Moderate",
  "confidence": 72.15,
  "summary": "Assessment indicates Moderate emotional distress.",
  "explanation": [
    "You’ve been experiencing low energy or fatigue, which may be contributing to your emotional state.",
    "You’ve been experiencing low mood or sadness, which may be contributing to your emotional state."
  ],
  "suggestions": [
    "Prioritizing rest and a consistent sleep routine may help.",
    "Short focused sessions with breaks may help."
  ]
}
```

The real response lists five explanations and up to three suggestions; this example is shortened.

## Project structure

```
mental-health-q9/
├── app/
│   ├── app.py                   # Flask app: /, /predict, /download-report
│   ├── templates/
│   │   ├── index.html           # Questionnaire and results page
│   │   └── report.html
│   └── static/style.css
├── model/
│   ├── xgb_reg.pkl              # Trained XGBoost model
│   └── explainer.pkl            # SHAP explainer
├── notebook/
│   └── PHQ9_Model_Training.ipynb
├── data/phq9.csv                # Dataset
├── docs/result.png              # Screenshot
├── requirements.txt             # Pinned versions
├── .python-version              # 3.12
└── Procfile                     # gunicorn app.app:app
```

## Ethical considerations

- The tool does not replace professional care, and it gives no medical advice.
- Explanations are written to be supportive and non-alarming.
- Users are encouraged to seek help if distress feels overwhelming.

## Tech stack

Python · XGBoost · SHAP · scikit-learn · pandas · Flask · ReportLab · HTML, CSS and JavaScript

## Future improvements

- User progress tracking
- Multilingual support
- Cloud deployment
- An analytics dashboard for clinicians

## Author

**Pratyush Kumar Dubey**, Software Engineer · [GitHub](https://github.com/Pratyush10000) · [LinkedIn](https://www.linkedin.com/in/pratyush-dubey-4a42a025b/)
