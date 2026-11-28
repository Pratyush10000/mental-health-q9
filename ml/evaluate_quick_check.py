"""Evaluate ways to let people stop the PHQ-9 after three questions.

The question: after only questions 1, 2 and 9, can we safely tell someone that
their full PHQ-9 total would be under 10, the usual cutoff for moderate
depression, so that they can stop there? Questions 1 and 2 are the PHQ-2, a
validated two-question screen. Question 9 is always asked, because the app's
safety rule depends on it, and nobody who answers it above "Not at all" may stop
early.

Stopping only on the low side mirrors the usual two-step use of the PHQ-2: a
negative screen stops, a positive one leads to the full PHQ-9. Everyone who does
not stop answers the other six questions and gets an exact score.

The script compares:
- how well each approach ranks people (AUC): the PHQ-2 sum, the plain sum of
  questions 1, 2 and 9, logistic regression and XGBoost on those three answers,
  and logistic regression with the dataset's five background questions;
- stop rules: the standard PHQ-2 rules, simple rules on the three answers, and a
  logistic regression threshold, all checked with repeated stratified
  cross-validation. Rules and thresholds are chosen on training folds only, as
  the most permissive one that still sends at least TARGET of people with a total
  of 10 or more on to the full questionnaire.

Run from the repository root:

    pip install -r ml/requirements.txt
    python ml/evaluate_quick_check.py
"""

import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, cross_val_predict
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent.parent
ANSWER_CODES = {"Not at all": 0, "Several days": 1, "More than half the days": 2, "Nearly every day": 3}
CONTEXT_CODES = {"Good": 0, "Average": 1, "Bad": 2, "Worst": 3}
QUICK = [0, 1, 8]
CUTOFF = 10
TARGET = 0.98
FOLDS = 5
REPEATS = 20
SEED = 0

RULES = {
    "all three 'Not at all'": lambda q1, q2, q9: (q1 + q2 == 0) & (q9 == 0),
    "q9 'Not at all' and q1 + q2 <= 1": lambda q1, q2, q9: (q1 + q2 <= 1) & (q9 == 0),
    "q9 'Not at all' and q1 + q2 <= 2": lambda q1, q2, q9: (q1 + q2 <= 2) & (q9 == 0),
}

STANDARD_RULES = {
    "PHQ-2 under 2 (ignores q9)": lambda q1, q2, q9: q1 + q2 < 2,
    "PHQ-2 under 3 (ignores q9)": lambda q1, q2, q9: q1 + q2 < 3,
}


def load():
    df = pd.read_csv(ROOT / "data" / "phq9.csv")
    df.columns = df.columns.str.strip()
    items = list(df.columns[2:11])
    answers = df[items].apply(lambda column: column.map(ANSWER_CODES)).to_numpy()
    context = np.column_stack(
        [df["Age"].to_numpy(), (df["Gender"] == "Female").astype(int).to_numpy()]
        + [df[c].map(CONTEXT_CODES).to_numpy() for c in ["Sleep Quality", "Study Pressure", "Financial Pressure"]]
    )
    y = (answers.sum(axis=1) >= CUTOFF).astype(int)
    return answers, context, y


def logistic():
    return LogisticRegression(max_iter=1000)


def boosted():
    return XGBClassifier(n_estimators=200, max_depth=2, learning_rate=0.1, eval_metric="logloss", random_state=SEED)


def stop_stats(stop, y):
    stopped = int(stop.sum())
    return {
        "sensitivity": float(1 - (stop & (y == 1)).sum() / y.sum()),
        "stop_after_3": float(stop.mean()),
        "under_10_among_stopped": float((y[stop] == 0).mean()) if stopped else None,
        "mean_questions": float((3 + 6 * ~stop).mean()),
    }


def summarise(values):
    values = np.asarray([v for v in values if v is not None], dtype=float)
    return {
        "mean": round(float(values.mean()), 3),
        "low": round(float(np.percentile(values, 2.5)), 3),
        "high": round(float(np.percentile(values, 97.5)), 3),
    }


def choose_rule(q, y):
    chosen = None
    for name, rule in RULES.items():
        if stop_stats(rule(*q.T), y)["sensitivity"] >= TARGET:
            chosen = name
    return chosen


def choose_threshold(p, y, eligible):
    allowed_missed = math.floor((1 - TARGET) * y.sum())
    threshold = 0.0
    for candidate in np.unique(np.concatenate([[0.0], p])):
        if ((p < candidate) & eligible & (y == 1)).sum() > allowed_missed:
            break
        threshold = float(candidate)
    return threshold


def main():
    answers, context, y = load()
    quick = answers[:, QUICK]
    q1, q2, q9 = quick.T
    n = len(y)
    splitter = RepeatedStratifiedKFold(n_splits=FOLDS, n_repeats=REPEATS, random_state=SEED)

    oof = {name: np.zeros((REPEATS, n)) for name in ["logistic", "xgboost", "logistic_with_background"]}
    rule_stop = np.zeros((REPEATS, n), dtype=bool)
    model_stop = np.zeros((REPEATS, n), dtype=bool)
    chosen_rules = Counter()
    with_background = np.hstack([quick, context])

    for index, (train, test) in enumerate(splitter.split(quick, y)):
        repeat = index // FOLDS
        model = logistic().fit(quick[train], y[train])
        p_test = model.predict_proba(quick[test])[:, 1]
        oof["logistic"][repeat, test] = p_test
        oof["xgboost"][repeat, test] = boosted().fit(quick[train], y[train]).predict_proba(quick[test])[:, 1]
        oof["logistic_with_background"][repeat, test] = (
            logistic().fit(with_background[train], y[train]).predict_proba(with_background[test])[:, 1]
        )

        name = choose_rule(quick[train], y[train])
        chosen_rules[name] += 1
        if name:
            rule_stop[repeat, test] = RULES[name](*quick[test].T)

        inner = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
        p_inner = cross_val_predict(logistic(), quick[train], y[train], cv=inner, method="predict_proba")[:, 1]
        threshold = choose_threshold(p_inner, y[train], q9[train] == 0)
        model_stop[repeat, test] = (p_test < threshold) & (q9[test] == 0)

    report = {
        "rows": n,
        "share_10_or_more": round(float(y.mean()), 3),
        "share_q9_not_at_all": round(float((q9 == 0).mean()), 3),
        "auc": {
            "PHQ-2 sum": round(float(roc_auc_score(y, q1 + q2)), 3),
            "sum of q1, q2, q9": round(float(roc_auc_score(y, quick.sum(axis=1))), 3),
            "logistic regression on q1, q2, q9": summarise([roc_auc_score(y, oof["logistic"][r]) for r in range(REPEATS)]),
            "XGBoost on q1, q2, q9": summarise([roc_auc_score(y, oof["xgboost"][r]) for r in range(REPEATS)]),
            "logistic regression on q1, q2, q9 + 5 background questions": summarise(
                [roc_auc_score(y, oof["logistic_with_background"][r]) for r in range(REPEATS)]
            ),
        },
        "fixed_rules_on_all_rows": {
            name: stop_stats(rule(q1, q2, q9), y) for name, rule in {**STANDARD_RULES, **RULES}.items()
        },
        "cross_validated": {
            "rule chosen on training folds": {
                k: summarise([stop_stats(rule_stop[r], y)[k] for r in range(REPEATS)])
                for k in ["sensitivity", "stop_after_3", "under_10_among_stopped", "mean_questions"]
            },
            "logistic regression threshold chosen on training folds": {
                k: summarise([stop_stats(model_stop[r], y)[k] for r in range(REPEATS)])
                for k in ["sensitivity", "stop_after_3", "under_10_among_stopped", "mean_questions"]
            },
            "rule chosen per training fold": dict(chosen_rules),
        },
        "rule_for_the_app": choose_rule(quick, y),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
