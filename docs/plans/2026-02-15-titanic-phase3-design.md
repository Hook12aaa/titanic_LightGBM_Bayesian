# Titanic Phase 3 Design — Simplified LightGBM with Better Features + Bayesian Tuning

## Goal

Beat 83.95% CV accuracy by adding CabinDeck and FarePerPerson features, simplifying to a single tuned LightGBM model, and removing the stacking ensemble overhead.

## Feature Changes (features.py)

Two new features, one removal:

| Feature | Source | Transform |
|---------|--------|-----------|
| CabinDeck | Cabin column | Extract first character (A-G, T). Encode as integer. Missing = -1. |
| FarePerPerson | Fare + Ticket | Count passengers sharing same Ticket, divide Fare by count. Missing = -1. |

**Remove:** IsAlone (useless across all models — FamilySize already encodes this).

Updated feature list: Pclass, Age, Fare, FamilySize, Sex_encoded, Embarked_C, Embarked_Q, Embarked_S, Title, CabinDeck, FarePerPerson.

## Model Changes (model.py)

**Simplify:** Remove RandomForest, XGBoost, stacking ensemble, LogisticRegression meta-learner. Single LightGBMClassifier.

**Bayesian hyperparameter search** using scikit-optimize BayesSearchCV:
- n_estimators: 50–500
- max_depth: 3–8
- learning_rate: 0.01–0.3
- num_leaves: 15–63
- min_child_samples: 5–50
- subsample: 0.6–1.0
- colsample_bytree: 0.6–1.0

5-fold stratified CV, optimise for accuracy.

Interface preserved: train_model(), evaluate_model(), predict(). submit.py unchanged.

## New Dependencies

- scikit-optimize

## Files Changed

- `features.py` — add CabinDeck, FarePerPerson; remove IsAlone
- `model.py` — simplify to LightGBM + Bayesian search
- `test_data.py` — update EXPECTED_FEATURE_COLUMNS, add tests for new features

## Files Unchanged

- `data.py` — no changes
- `submit.py` — no changes (interface preserved)
