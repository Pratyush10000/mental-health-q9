# PHQ-9 Self-Check

A small web app for the PHQ-9 depression questionnaire. It scores the nine answers, shows which answers added the most to the score, suggests next steps and builds a PDF report. If someone reports thoughts of self-harm, it shows crisis helplines first.

> **Educational use only.** This is an awareness tool, not a diagnosis. If you're struggling, please talk to a doctor or counsellor. In India, Tele-MANAS is free and open 24/7 on **14416**.

![The result page: a score of 11 out of 27 (Moderate), a severity bar, the answers that added the most to the score, and suggestions](docs/result.png)

## What it does

- Asks the nine PHQ-9 questions with the standard time frame: "Over the last 2 weeks, how often have you been bothered by…". Every question needs an answer.
- Adds up the answers (0 to 3 each) into a score from 0 to 27 and maps it to the standard severity bands: Minimal (0–4), Mild (5–9), Moderate (10–14), Moderately severe (15–19) and Severe (20–27).
- Lists the answers that added the most to the score, and up to three suggestions. From a score of 10, the first suggestion is to talk to a doctor or counsellor.
- Builds a one-page PDF report with the score, the answers and the suggestions.
- Offers a quick check: questions 1, 2 and 9 first. If all three are "Not at all", the full score is very likely under 10 and you can stop there; otherwise you answer the other six.
- Stores nothing.

## Safety first

Question 9 asks about thoughts of being better off dead or of self-harm. [Clinical guidance](https://dphhs.mt.gov/suicideprevention/toolkit/primarycare) treats any answer other than "Not at all" as needing follow-up, whatever the total score. So when question 9 is answered that way, the app shows this message above the score, and the PDF repeats it:

![A message headed "Please reach out today" with the Tele-MANAS numbers 14416 and 1-800-891-4416, and 112 for emergencies](docs/safety.png)

## Why it adds up the answers instead of using a model

The first version of this project trained an XGBoost model to predict the PHQ-9 score and explained it with SHAP. But the PHQ-9 score is defined as the sum of the answers: in the dataset, `PHQ_Total` equals that sum in all 682 rows. A model can only approximate it.

`notebook/model_vs_sum.py` gives all 262,144 possible sets of answers to that model and compares its score with the exact total:

| | Model | Adding up |
| --- | --- | --- |
| Average difference from the true total | 0.75 points (largest 4.06) | 0 |
| Answer sets put in the wrong severity band | 14.9% | 0% |

So the app now adds up the answers, and its explanation is exact: each answer adds 0 to 3 points. The model and the notebook stay in the repo as the record of that first version.

## The quick check: can it be shorter?

<img src="docs/quick-check.png" width="480" alt="The quick check: questions 1, 2 and 9, and the message shown when all three are 'Not at all'">

The quick check asks questions 1 and 2 (the PHQ-2, a validated two-question screen) and question 9, which is always asked for the safety rule. It only ever stops on the low side: anyone who might score 10 or more answers all nine questions and gets an exact score.

To choose the stop rule, `ml/evaluate_quick_check.py` compared the standard PHQ-2 rules, simple rules on the three answers, and logistic regression and XGBoost, with 20 repeats of 5-fold cross-validation. Choices were made on training folds only, as the most permissive option that still sends at least 98% of people with a total of 10 or more on to the full questionnaire.

| Stop after 3 questions when… | People with 10+ still sent on | People who stop after 3 |
| --- | --- | --- |
| PHQ-2 is under 2 | 87.9% | 45.7% |
| PHQ-2 is under 3 | 72.3% | 61.6% |
| **All three answers are "Not at all"** (the app's rule) | **99.4%** | **18.6%** |

- The models were no better than a plain sum of the three answers (AUC 0.943 for both; XGBoost 0.938), so the app uses the simple rule.
- Adding question 9 to the PHQ-2 is what helps: the AUC rises from 0.905 to 0.943.
- The common PHQ-2 shortcuts would let 12–28% of people who score 10 or more stop too early.

The full method, every number and the limitations are in [docs/quick-check.md](docs/quick-check.md).

## API

`POST /assess` with nine answers in question order, each from 0 ("Not at all") to 3 ("Nearly every day"):

```json
{"answers": [1, 2, 1, 2, 1, 1, 2, 1, 0]}
```

Response:

```json
{
  "total": 11,
  "max_total": 27,
  "severity": "Moderate",
  "summary": "Your answers suggest moderate symptoms of depression over the last 2 weeks.",
  "symptoms": [
    "Low mood or hopelessness: more than half the days",
    "Tiredness or low energy: more than half the days",
    "Trouble concentrating: more than half the days",
    "Loss of interest or enjoyment: several days",
    "Sleep problems: several days"
  ],
  "suggestions": [
    "A score of 10 or more is a good reason to talk to a doctor or counsellor about how you've been feeling.",
    "Talking with someone you trust about how you feel may help.",
    "Prioritizing rest and a consistent sleep routine may help."
  ],
  "safety_concern": false
}
```

`POST /report` takes the same body and returns the PDF. Both return `400` with an `error` message unless there are exactly nine answers, each a whole number from 0 to 3.

`POST /quick-check` takes the answers to questions 1, 2 and 9, in that order:

```json
{"answers": [0, 0, 0]}
```

Response:

```json
{
  "can_stop": true,
  "message": "You answered \"Not at all\" to all three questions, so your full PHQ-9 score is very likely under 10, the range for minimal or mild symptoms. You can stop here, or answer the other 6 questions for an exact score.",
  "safety_concern": false
}
```

It returns `400` unless there are exactly three answers, each a whole number from 0 to 3.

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

Then open http://127.0.0.1:5000. To run it the way a server does, use `gunicorn app.app:app`, the command in the `Procfile`.

### Tests

```bash
pip install -r requirements-dev.txt
pytest
```

The tests cover the score and every band boundary, the question 9 rule, the quick check, the input checks and the PDF.

### The quick-check evaluation (optional)

```bash
pip install -r ml/requirements.txt
python ml/evaluate_quick_check.py
```

It prints every number in [docs/quick-check.md](docs/quick-check.md) and takes about 20 seconds.

### The first version's model (optional)

`notebook/PHQ9_Model_Training.ipynb` trains the model in `model/`, and `notebook/model_vs_sum.py` produces the comparison above. Both need the libraries in `notebook/requirements.txt`, and the notebook also needs Jupyter. On macOS, XGBoost needs the OpenMP runtime as well: `brew install libomp`.

## Data

`data/phq9.csv` comes from the [PHQ-9 Student Depression Dataset](https://doi.org/10.17632/kkzjk253cy.6) (version 6) by Md Abdullah Ibne Aziz Miraz, Snaholata Mondal and Shahriar Ahmed, published on Mendeley Data under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). It covers 682 students aged 17 to 26.

The authors describe version 6 as a survey run under professional supervision; the first version, with 400 students, was described as synthetic. In this data 59.5% of students answer question 9 with something other than "Not at all", which is very high, so treat findings from it as illustrative.

The app itself doesn't use the data: scoring follows the PHQ-9's published rules.

## Project structure

```
mental-health-q9/
├── app/
│   ├── app.py                     # Scoring, the question 9 rule, the quick check, the PDF
│   ├── templates/index.html       # Questionnaire and results page
│   └── static/style.css
├── tests/test_app.py
├── ml/
│   ├── evaluate_quick_check.py    # Compares stop rules and models with cross-validation
│   └── requirements.txt
├── docs/
│   ├── quick-check.md             # The quick-check evaluation
│   └── *.png                      # Screenshots
├── notebook/
│   ├── PHQ9_Model_Training.ipynb  # First version: XGBoost and SHAP
│   ├── model_vs_sum.py            # Compares that model with adding up the answers
│   └── requirements.txt
├── model/                         # First version's model and SHAP explainer
├── data/phq9.csv
├── requirements.txt               # The app
├── requirements-dev.txt           # The app and pytest
├── pytest.ini
├── .python-version                # 3.12
├── Procfile                       # gunicorn app.app:app
└── LICENSE
```

## Credits

- The PHQ-9 was developed by Drs. Robert L. Spitzer, Janet B. W. Williams, Kurt Kroenke and colleagues, with an educational grant from Pfizer Inc.
- Tele-MANAS is India's national tele-mental health helpline, run by the [Ministry of Health and Family Welfare](https://pib.gov.in/PressReleasePage.aspx?PRID=2022057). 112 is India's emergency number.

## License

The code is under the MIT license, in [LICENSE](LICENSE). The data keeps its own license, CC BY 4.0.

## Author

**Pratyush Kumar Dubey**, Software Engineer · [GitHub](https://github.com/Pratyush10000) · [LinkedIn](https://www.linkedin.com/in/pratyush-dubey-4a42a025b/)
