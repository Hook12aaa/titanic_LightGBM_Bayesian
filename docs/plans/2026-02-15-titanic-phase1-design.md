# Titanic Phase 1 Design — Solid Baseline

## Goal

Build a predictive model answering: "What sorts of people were more likely to survive the Titanic?" Target max leaderboard score, scaling up incrementally. Phase 1 establishes the pipeline with a RandomForest baseline.

## Module Structure

```
data.py          — Data loading, combining train + test, splitting back apart
features.py      — Feature engineering pipeline
model.py         — Model training, cross-validation, prediction
submit.py        — Entry point: wires pipeline together, outputs submission CSV
test_data.py     — pytest tests for data and feature pipeline
```

All public functions have full Pythonic docstrings (description, Args, Returns).

## Data Pipeline (data.py)

- `load_train()` → raw train DataFrame (891 rows, 12 cols including Survived)
- `load_test()` → raw test DataFrame (418 rows, 11 cols, no Survived)
- `combine(train, test)` → single DataFrame (1309 rows) with 'Source' column ('train'/'test')
- `split(combined)` → (train_df, test_df) split back using Source column

Key decisions:
- train.csv provides y labels (Survived column)
- test.csv provides X features for final predictions
- gender_submission.csv used only as submission format template
- PassengerId preserved but not used as a feature
- Missing values left as-is — handled in features.py

## Feature Engineering (features.py)

Single function `engineer_features(df)` transforms the combined DataFrame.

| Feature    | Source        | Transform                                  |
|------------|---------------|-------------------------------------------|
| Sex        | Sex column    | Binary encode: female=1, male=0           |
| Pclass     | Pclass column | Used as-is (1, 2, 3)                      |
| Age        | Age column    | Fill missing with -1 (flag value for trees)|
| Fare       | Fare column   | Fill missing with -1 (flag value for trees)|
| FamilySize | SibSp + Parch | Sum + 1 (includes self)                   |
| IsAlone    | FamilySize    | 1 if FamilySize == 1, else 0              |
| Embarked   | Embarked col  | Fill missing with -1, one-hot encode (C, Q, S) |

Raw columns (Name, Ticket, Cabin, SibSp, Parch, Sex, Embarked) dropped after engineering.

## Model & Evaluation (model.py)

- Model: RandomForestClassifier (n_estimators=100, sensible defaults)
- Validation: 5-fold stratified cross-validation, report mean accuracy + std
- No hyperparameter tuning in Phase 1
- Output: trained model + predictions array for test set

## Submission (submit.py)

- Entry point script
- Loads data → engineers features → trains model → predicts → writes CSV
- Output CSV: PassengerId, Survived (matching gender_submission.csv format)
- 418 rows, one per test passenger

## Tests (test_data.py)

pytest tests covering:
- train.csv loads with expected shape (891 rows, 12 columns)
- test.csv loads with expected shape (418 rows, 11 columns)
- Combined DataFrame has 1309 rows
- No nulls remain after feature engineering
- All expected feature columns present after engineering
- PassengerIds preserved and unique
- Submission output matches expected format (418 rows, 2 columns)

## Future Phases (not in scope)

- Phase 2: Title extraction, cabin deck, heavier feature engineering
- Phase 3: XGBoost/LightGBM, ensemble methods, hyperparameter tuning
