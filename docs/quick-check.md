# The quick check: can the PHQ-9 be shorter?

## The question

After only questions 1, 2 and 9, can we safely tell someone that their full PHQ-9 total would be under 10, the usual cutoff for moderate depression, so that they can stop there?

- Questions 1 and 2 are the PHQ-2, a validated two-question screen.
- Question 9 is always asked, because the app's safety rule depends on it. Nobody who answers it above "Not at all" may stop early.
- The check only stops on the low side. Anyone who might score 10 or more answers all nine questions and gets an exact score. This mirrors the usual two-step use of the PHQ-2: a negative screen stops, a positive one leads to the full PHQ-9.

## Method

- **Data:** the 682 rows in `data/phq9.csv`. 47.1% have a total of 10 or more, and 40.5% answer question 9 "Not at all".
- **What counts as right:** the full PHQ-9 total being 10 or more. This is the questionnaire's own result, not a clinical diagnosis.
- **Candidates:** the standard PHQ-2 rules, simple rules on questions 1, 2 and 9, and logistic regression and XGBoost on those three answers. For comparison only, also logistic regression with the dataset's five background questions (age, gender, sleep quality, study pressure, financial pressure).
- **Checking:** repeated stratified 5-fold cross-validation, 20 repeats. Rules and model thresholds are chosen on the training folds only, as the most permissive option that still sends at least 98% of people with a total of 10 or more on to the full questionnaire. They are then scored on the held-out fold.

`ml/evaluate_quick_check.py` produces every number below (`pip install -r ml/requirements.txt`, then `python ml/evaluate_quick_check.py`; it takes about 20 seconds).

## Results

How well each approach ranks people by their chance of scoring 10 or more (AUC; 1.0 is perfect; ranges are the middle 95% of the 20 repeats):

| Approach | AUC |
| --- | --- |
| PHQ-2 sum (questions 1 and 2) | 0.905 |
| Plain sum of questions 1, 2 and 9 | 0.943 |
| Logistic regression on questions 1, 2 and 9 | 0.943 (0.940–0.945) |
| XGBoost on questions 1, 2 and 9 | 0.938 (0.935–0.940) |
| Logistic regression on questions 1, 2 and 9 plus the five background questions | 0.969 (0.966–0.970) |

What each stop rule does, on all 682 rows:

| Stop after 3 questions when… | People with 10+ still sent on | People who stop after 3 | Stoppers who really are under 10 | Average questions |
| --- | --- | --- | --- | --- |
| PHQ-2 is under 2 (ignores question 9) | 87.9% | 45.7% | 87.5% | 6.26 |
| PHQ-2 is under 3 (ignores question 9) | 72.3% | 61.6% | 78.8% | 5.30 |
| **All three answers are "Not at all"** (the app's rule) | **99.4%** | **18.6%** | **98.4%** | **7.88** |
| Question 9 is "Not at all" and questions 1 + 2 add up to 1 or less | 97.8% | 26.8% | 96.2% | 7.39 |
| Question 9 is "Not at all" and questions 1 + 2 add up to 2 or less | 93.8% | 33.6% | 91.3% | 6.99 |

Cross-validated, with the choice made on training folds only:

| Approach | People with 10+ still sent on | People who stop after 3 |
| --- | --- | --- |
| Simple rule chosen on the training folds | 98.2% (97.8–98.4%) | 22.4% (20.5–24.4%) |
| Logistic regression threshold chosen on the training folds | 97.6% (97.2–97.8%) | 25.8% (24.8–27.2%) |

The logistic regression threshold fell just short of the 98% target on held-out data. The simple-rule choice landed on the strictest rule in 55 of 100 folds and on the next one in 45, so on the full data the app uses the strictest rule.

## What this shows

1. **Adding question 9 to the PHQ-2 helps.** It raises the AUC from 0.905 to 0.943.
2. **Machine learning doesn't beat a plain sum here.** With three questions there are only 64 possible answer combinations, and logistic regression and XGBoost rank them no better than adding the answers up.
3. **The common PHQ-2 shortcuts are risky as a stop rule.** They would let 12–28% of people who score 10 or more stop too early. For context, a large meta-analysis found the PHQ-2 at a cutoff of 3 catches 72% of people with major depression diagnosed in interviews ([Levis et al., JAMA 2020](https://researchportalplus.anu.edu.au/en/publications/accuracy-of-the-phq-2-alone-and-in-combination-with-the-phq-9-for/)); the 72.3% here is measured against the PHQ-9 total instead.
4. **The app uses the simplest safe rule:** stop only when all three answers are "Not at all". In this data 18.6% of people can stop after three questions; 98.4% of them really score under 10, and 99.4% of people who score 10 or more still answer all nine.

## Limitations

- One dataset of 682 students. Almost half score 10 or more, and 59.5% answer question 9 above "Not at all", which is very high. In a typical population more people would answer "Not at all" to all three questions and could stop early, but the numbers here may not transfer.
- The reference is the PHQ-9 total, not a diagnosis made by a clinician.
- The rule was chosen on this same data. The cross-validated check of the choosing process (98.2% of people with 10+ still sent on) is the more honest estimate.
- The model with the background questions ranks people best (0.969), but it needs eight questions, which defeats the purpose of a quick check.
