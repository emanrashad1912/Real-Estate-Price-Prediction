# Real Estate Price Prediction (Ames Housing)

Put all files in one folder.

1. `pip install -r requirements.txt`
2. Run the whole notebook (uses `train.csv`, or downloads from OpenML).
3. `uvicorn app:app --reload`, then open http://127.0.0.1:8000 (API docs at `/docs`).
4. `pytest -v` for the tests. The notebook also saves the result to `test_report.txt`.
5. `python monitor.py` writes `monitoring_report.md`.

## Model registry
- `python mlops.py` lists versions.
- `python mlops.py approve 2` approves a candidate; `python mlops.py rollback 1` restores an older one.
- Restart the API after either.

## Retraining and approval policy
Run monitoring monthly. Retrain if live MAE is more than 15% above the test MAE, or after investigating
drift (PSI > 0.2, at least 100 requests). Approve a new version only if its MAE on the same fixed test set
is not worse than the approved one. If the data changes, compare both models on a shared test set first.

## Data
Ames Housing (Ames, Iowa), prices in USD, areas in sq ft. Verify the dataset licence on its source page
before redistribution and record it here.

## Limits
Historical estimate only, not a valuation, and not applicable to the Egyptian market.
