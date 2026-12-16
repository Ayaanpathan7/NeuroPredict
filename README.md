# NeuroPredict

Predicts the total UPDRS score of a Parkinson's patient and groups it into a
severity level (Very Mild, Mild, Moderate, Severe).

- Model: XGBoost regressor, compared with SVR, Random Forest, Gradient Boosting and Extra Trees
- Backend: FastAPI
- Frontend: Streamlit
- Data: UCI Parkinsons Telemonitoring dataset

This is an academic prototype. It is not a replacement for assessment by a neurologist.

## Folder layout

```
neuropredict/
  requirements.txt
  backend/
    data/            <- put parkinsons_updrs.data here
    models/          <- created by train_model.py
    train_model.py   trains and compares the five models
    voice_features.py   turns symptom ratings into voice-measurement estimates
    storage.py       saves predictions to a CSV file
    main.py          the FastAPI app
  frontend/
    app.py           the Streamlit dashboard
```

## Setup

1. Install Python 3.9 or newer, then install the libraries:

   ```
   pip install -r requirements.txt
   ```

2. Download the dataset from the UCI repository (search "Parkinsons Telemonitoring",
   dataset 189). Unzip it and copy `parkinsons_updrs.data` into `backend/data/`.

## Running it

Open three terminals, or run these one after another.

Train the models (takes a few minutes, only needed once):

```
cd backend
python train_model.py
```

Start the API:

```
cd backend
uvicorn main:app --reload
```

Start the dashboard (in a new terminal):

```
cd frontend
streamlit run app.py
```

The dashboard opens at http://localhost:8501 and the API documentation is at
http://127.0.0.1:8000/docs.

## What the training script prints

- 5-fold cross-validation R² for all five models
- the best XGBoost settings found by GridSearchCV
- hold-out test results (R², MAE, RMSE) for a random 80/20 split
- the same results when the test patients are never seen during training

Every number shown in the dashboard is read from `backend/models/metrics.json`,
so the numbers in your report should be copied from your own training run.

## API endpoints

| Method | Path | Purpose |
|---|---|---|
| POST | /predict | predict UPDRS and severity, save to history |
| GET | /stats | totals shown on the dashboard |
| GET | /model-info | metrics and settings of the deployed model |
| GET | /feature-importances | XGBoost feature importance |
| GET | /shap-importances | mean absolute SHAP values |
| GET | /model-comparison | results for all five models |
| GET | /prediction-plot | actual vs predicted pairs |
| GET | /dataset-preview | first rows of the dataset |
| GET | /history | saved predictions |
| DELETE | /history/{patient_id} | remove one saved prediction |
| GET | /health | simple check that the API is up |

## Things worth knowing for the viva

- The data has 42 patients with about 140 recordings each. A random row split puts the
  same patient in both train and test, which makes scores look better than they would
  on new patients. The training script reports both kinds of split.
- The dataset codes sex as 0 for male and 1 for female.
- The model was trained on real voice measurements. In the web form the clinician enters
  symptom ratings instead, and `voice_features.py` converts them into estimated voice
  values. This keeps the form simple, but those values are estimates.
- Sleep hours, physical activity, stress level, disease duration and the reference UPDRS
  field are saved with the record but are not inputs to the model.
