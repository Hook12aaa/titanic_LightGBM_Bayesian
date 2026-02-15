# Titanic Survival Prediction

Kaggle Titanic competition solution using a Bayesian-tuned LightGBM classifier.

**Best Kaggle leaderboard: 0.77033** | CV accuracy: 85.30%

## Setup

```bash
pip install pandas scikit-learn lightgbm scikit-optimize pytest
```

## Usage

Generate a Kaggle submission:

```bash
python3 submit.py
```

Run tests:

```bash
pytest test_data.py -v
```

## Project Structure

```
data.py        — Load train/test CSVs, combine for feature engineering, split back
features.py    — Feature engineering: Title, CabinDeck, FarePerPerson, FamilySize, Sex, Embarked
model.py       — Bayesian-tuned LightGBM (BayesSearchCV, 50 iterations, 5-fold stratified CV)
submit.py      — Wires full pipeline: data → features → model → submission.csv
test_data.py   — 39 pytest tests covering data loading, features, and submission format
```

## Features

| Feature | Source | Encoding |
|---------|--------|----------|
| Pclass | Raw | As-is (1, 2, 3) |
| Age | Raw | Fill missing with -1 |
| Fare | Raw | Fill missing with -1 |
| FamilySize | SibSp + Parch + 1 | Integer |
| Sex_encoded | Sex | female=1, male=0 |
| Embarked_C/Q/S | Embarked | One-hot, missing filled with "Missing" |
| Title | Name | Mr=0, Mrs=1, Miss=2, Master=3, Rare=4 |
| CabinDeck | Cabin[0] | A=0..G=6, T=7, missing=-1 |
| FarePerPerson | Fare / ticket group size | Float, missing=-1 |

## Model

Single LightGBM classifier with Bayesian hyperparameter optimization (`scikit-optimize` BayesSearchCV).

Best parameters found:
- `learning_rate`: 0.028
- `max_depth`: 8
- `n_estimators`: 500
- `num_leaves`: 54
- `min_child_samples`: 50
- `subsample`: 0.878
- `colsample_bytree`: 1.0

## Accuracy Progression

| Phase | Model | Features | CV Accuracy | Kaggle Score |
|-------|-------|----------|-------------|--------------|
| 1 | RandomForest | 9 | 81.14% | — |
| 2 | Stacked Ensemble (RF+XGB+LGBM) | 10 | 83.84% | — |
| 3 | Bayesian-tuned LightGBM | 11 | 85.30% | **0.77033** |
| 4 | Constrained + regularized LightGBM | 11 | 85.18% | 0.75119 |
| 5 | Stripped to 6 features | 6 | 84.74% | 0.74401 |

## Lessons Learned

- **CV and leaderboard can diverge.** Higher CV accuracy does not guarantee a higher leaderboard score on small datasets (891 training rows).
- **Constraining model complexity hurt.** Tighter search bounds and L1/L2 regularization reduced leaderboard score from 0.77 to 0.75.
- **Removing "noisy" features hurt.** Leave-one-out analysis suggested Embarked and CabinDeck were useless, but removing them dropped the leaderboard score further to 0.74.
- **The original unconstrained BayesSearchCV with all 11 features remains best.** The wide search space found parameters that generalize despite high CV variance.
