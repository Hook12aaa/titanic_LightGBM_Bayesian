# Titanic Phase 2 Design — Feature Upgrade + Stacked Ensemble

## Goal

Improve on the 81.14% Phase 1 baseline by adding title extraction from the Name column and replacing the single RandomForest with a stacked ensemble of XGBoost, LightGBM, and RandomForest.

## Feature Changes (features.py)

One new feature added before the Name column is dropped:

**Title** — extracted by string-splitting the Name column on comma then period:
`"Braund, Mr. Owen Harris"` → `"Mr"`

Bucketed into 5 groups:
- Mr (adult male)
- Mrs / Mme (married woman)
- Miss / Mlle / Ms (unmarried woman)
- Master (boy, typically under 15)
- Rare (Dr, Rev, Col, Major, Lady, Sir, Countess, Don, Jonkheer, etc.)

Encoded as integers (Mr=0, Mrs=1, Miss=2, Master=3, Rare=4).

Value: "Master" identifies children even when Age is missing (-1). "Mrs" vs "Miss" separates married from unmarried women, correlating with family travel patterns.

All other features unchanged from Phase 1.

## Model Changes (model.py)

Replace single RandomForest with a stacked ensemble.

**Base models (Level 0):**
- RandomForestClassifier (n_estimators=100)
- XGBClassifier
- LGBMClassifier

**Meta-learner (Level 1):**
- LogisticRegression trained on out-of-fold predictions from the 3 base models

**Stacking method:** Out-of-fold predictions using 5-fold StratifiedKFold. For each fold, train all 3 base models on the training portion, predict the held-out portion. Collect all held-out predictions as training data for the meta-learner. This prevents data leakage.

**Interface preserved:** train_model(), evaluate_model(), predict() signatures unchanged. submit.py requires no modifications.

## New Dependencies

- xgboost
- lightgbm

## Files Changed

- `features.py` — add title extraction before Name column drop
- `model.py` — replace RandomForest with stacking ensemble
- `test_data.py` — add test for Title feature

## Files Unchanged

- `data.py` — no changes
- `submit.py` — no changes (interface preserved)
