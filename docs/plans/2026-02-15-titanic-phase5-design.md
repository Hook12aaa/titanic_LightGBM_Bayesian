# Phase 5 — Strip Dead Weight Features

## Problem

Leave-one-out analysis shows 5 of 11 features are useless or harmful:
- **Fare**: redundant with FarePerPerson (removing = no change)
- **CabinDeck**: no impact (removing = no change)
- **Embarked_C/Q/S**: noise (removing each *improves* CV by +0.22%)

6-feature set scores 84.85% vs 84.29% with all 11.

## Solution

Change `FEATURE_COLUMNS` in `model.py` from 11 to 6 features. No other files change.

## Kept Features (6)

| Feature | Drop Impact |
|---------|-------------|
| Pclass | -1.46% |
| FarePerPerson | -0.90% |
| FamilySize | -0.79% |
| Title | -0.79% |
| Age | -0.45% |
| Sex_encoded | -0.23% |

## Removed Features (5)

| Feature | Drop Impact |
|---------|-------------|
| Fare | 0.00% (redundant) |
| CabinDeck | 0.00% (useless) |
| Embarked_C | 0.00% |
| Embarked_Q | +0.22% (noise) |
| Embarked_S | +0.22% (noise) |
