# Real Estate Price Prediction (Ames Housing)

A machine learning project that predicts residential property sale prices using the Ames Housing dataset.

## Setup and Usage

Keep the project files in the same project directory, preserving the `models/` subfolder.

1. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

2. Run all cells in `project4_real_estate_final.ipynb`.
   - The notebook uses `train.csv` if available.
   - Otherwise, it attempts to download the dataset from OpenML.

3. Start the prediction API:

   ```bash
   uvicorn app:app --reload
   ```

   Open http://127.0.0.1:8000 to access the prediction interface.
   API documentation is available at http://127.0.0.1:8000/docs.

4. Run the tests:

   ```bash
   pytest -v
   ```

   The notebook also saves the test results to `test_report.txt`.

5. Run model monitoring:

   ```bash
   python monitor.py
   ```

   This generates `monitoring_report.md`.

## Model Registry

The model registry supports version tracking, approval, and rollback.

- List registered versions:

  ```bash
  python mlops.py
  ```

- Approve a candidate model:

  ```bash
  python mlops.py approve 2
  ```

- Roll back to an earlier version:

  ```bash
  python mlops.py rollback 1
  ```

Restart the API after approving or rolling back a model.

## Retraining and Approval Policy

- Run monitoring monthly.
- Consider retraining if live MAE exceeds the test MAE by more than 15%, or if significant data drift is detected (PSI > 0.2, with at least 100 requests).
- Approve a new model only if its MAE on the same fixed test set is no worse than that of the currently approved model.
- If the evaluation data changes, compare both models using a shared test set.

## Dataset and Attribution

- **Dataset:** [Ames Housing – OpenML (ID: 42165)](https://www.openml.org/search?id=42165&type=data)
- **Location:** Ames, Iowa, USA.
- **Target:** SalePrice (USD).
- **Area units:** Square feet.
- **Original dataset reference:** De Cock, D. (2011), *Ames, Iowa: Alternative to the Boston Housing Data as an End of Semester Regression Project*, Journal of Statistics Education, 19(3).

**Dataset licensing note:** The OpenML record does not specify a separate license for this dataset (listed as NA). OpenML's general terms cover OpenML-provided data and metadata under CC BY, but this should not be interpreted as confirmation of the original dataset's redistribution license. The dataset is attributed to its listed source; users should consult the original source's terms before redistributing the data.

## Limitations

- Predictions are historical estimates, not formal property valuations or guaranteed current market prices.
- The model is trained on properties from Ames, Iowa, and is not validated for the Egyptian real estate market.
- Prediction accuracy depends on the available features and the dataset's coverage.
