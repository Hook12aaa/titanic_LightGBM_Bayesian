# Phase 5 — Strip Dead Weight Features Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Improve Kaggle leaderboard score by removing 5 features that leave-one-out analysis showed are useless or harmful (Fare, CabinDeck, Embarked_C/Q/S), keeping 6 that actually help.

**Architecture:** Change `FEATURE_COLUMNS` in `model.py` only. `features.py` still computes all features — we just stop feeding the dead ones to the model. No test changes needed since `test_data.py` tests feature engineering independently of what the model consumes.

**Tech Stack:** Python 3.10, lightgbm, scikit-optimize

---

### Task 1: Update FEATURE_COLUMNS

**Files:**
- Modify: `model.py:15-19`

**Step 1: Replace FEATURE_COLUMNS**

In `model.py`, replace lines 15-19:

```python
FEATURE_COLUMNS = [
    "Pclass", "Age", "Fare", "FamilySize",
    "Sex_encoded", "Embarked_C", "Embarked_Q", "Embarked_S",
    "Title", "CabinDeck", "FarePerPerson",
]
```

With:

```python
FEATURE_COLUMNS = [
    "Pclass", "Age", "FamilySize",
    "Sex_encoded", "Title", "FarePerPerson",
]
```

**Step 2: Verify import still works**

Run: `python3 -c "from model import FEATURE_COLUMNS; print(len(FEATURE_COLUMNS))"`
Expected: `6`

**Step 3: Commit**

```bash
git add model.py
git commit -m "feat: strip dead weight features (11 → 6), keep only impactful features"
```

---

### Task 2: Run Full Pipeline and Verify

**Step 1: Run the pipeline**

Run: `python3 submit.py`
Expected: Prints CV accuracy and best params, writes submission.csv (418 rows). BayesSearchCV runs with 6 features instead of 11.

**Step 2: Run all tests**

Run: `pytest test_data.py -v -k "not TestSubmission"`
Expected: All 35 non-submission tests PASS (feature tests are independent of FEATURE_COLUMNS)

**Step 3: Commit if needed**

Only commit if any fixes were required.

---

### Task 3: Submit to Kaggle and Compare

**Step 1: Submit**

Run: `kaggle competitions submit -c titanic -f submission.csv -m "Phase 5: 6 features, stripped dead weight"`

**Step 2: Check score**

Run: `sleep 20 && kaggle competitions submissions -c titanic | head -5`
Expected: New score. Compare against previous best of 0.77033.

**Step 3: Final commit**

```bash
git add model.py
git commit -m "chore: Phase 5 complete — stripped to 6 features"
```
