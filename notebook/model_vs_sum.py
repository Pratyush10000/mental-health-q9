"""Compare the v1 XGBoost model with exact PHQ-9 scoring.

The PHQ-9 total is the sum of the nine answers. This script gives every possible
set of answers (4^9 = 262,144) to the v1 model and reports how far its predicted
score is from the exact total, and how often that puts the answers in the wrong
severity band. Run it from the repository root:

    pip install -r notebook/requirements.txt
    python notebook/model_vs_sum.py
"""

import itertools
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

QUESTIONS = [
    "Little interest or pleasure in doing things",
    "Feeling down, depressed, or hopeless",
    "Trouble falling or staying asleep, or sleeping too much",
    "Feeling tired or having little energy",
    "Poor appetite or overeating",
    "Feeling bad about yourself—or that you are a failure or have let yourself or your family down",
    "Trouble concentrating on things, such as reading the newspaper or watching television",
    "Moving or speaking so slowly that other people could have noticed? Or the opposite—being so fidgety or restless that you have been moving around a lot more than usual",
    "Thoughts that you would be better off dead or of hurting yourself in some way",
]

CONTEXT = {"Age": 21, "Gender": 0, "Sleep Quality": 1, "Study Pressure": 1, "Financial Pressure": 1}

BAND_EDGES = [4, 9, 14, 19]
BAND_NAMES = ["Minimal", "Mild", "Moderate", "Moderately severe", "Severe"]


def bands(scores):
    return np.digitize(scores, BAND_EDGES, right=True)


def main():
    with open(ROOT / "model" / "xgb_reg.pkl", "rb") as f:
        model = pickle.load(f)

    answers = np.array(list(itertools.product(range(4), repeat=len(QUESTIONS))))
    features = pd.DataFrame(answers, columns=QUESTIONS)
    for name, value in CONTEXT.items():
        features[name] = value

    predicted = model.predict(features)
    exact = answers.sum(axis=1)
    error = np.abs(predicted - exact)
    wrong = bands(predicted) != bands(exact)

    print(f"Answer sets compared: {len(answers):,} (other inputs fixed at {CONTEXT})")
    print(f"Mean difference from the exact total: {error.mean():.2f} points (largest {error.max():.2f})")
    print(f"Put in the wrong severity band: {wrong.mean():.1%}")
    for index, name in enumerate(BAND_NAMES):
        in_band = bands(exact) == index
        print(f"  {name:<18} {in_band.sum():>7,} answer sets, {wrong[in_band].mean():.1%} put in another band")


if __name__ == "__main__":
    main()
