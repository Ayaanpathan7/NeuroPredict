"""
Trains the five regression models on the UCI Parkinsons Telemonitoring data,
tunes XGBoost and saves everything the API needs into the models/ folder.

Run it from the backend folder:
    python train_model.py
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import (
    GridSearchCV,
    GroupShuffleSplit,
    KFold,
    cross_val_score,
    train_test_split,
)
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from xgboost import XGBRegressor

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "data" / "parkinsons_updrs.data"
MODEL_DIR = BASE_DIR / "models"
RANDOM_STATE = 42

# used for the cross-validation round, before XGBoost gets tuned
DEFAULT_XGB = {"n_estimators": 300, "learning_rate": 0.1, "max_depth": 5}


def load_data():
    if not DATA_FILE.exists():
        raise SystemExit(
            f"Dataset not found at {DATA_FILE}\n"
            "Download parkinsons_updrs.data from the UCI repository "
            "(Parkinsons Telemonitoring) and put it in the data/ folder."
        )
    df = pd.read_csv(DATA_FILE)

    patients = df["subject#"]
    y = df["total_UPDRS"]
    # subject id and test_time are dropped, total_UPDRS is the target
    X = df.drop(columns=["subject#", "test_time", "total_UPDRS"])
    return X, y, patients


def get_models(xgb_params):
    return {
        "SVR": SVR(kernel="rbf", C=100, gamma=0.01),
        "Random Forest": RandomForestRegressor(
            n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=300, learning_rate=0.05, max_depth=5, random_state=RANDOM_STATE
        ),
        "Extra Trees": ExtraTreesRegressor(
            n_estimators=400, random_state=RANDOM_STATE, n_jobs=-1
        ),
        "XGBoost": XGBRegressor(
            objective="reg:squarederror",
            random_state=RANDOM_STATE,
            n_jobs=-1,
            **xgb_params,
        ),
    }


def evaluate(y_true, y_pred):
    return {
        "r2": round(float(r2_score(y_true, y_pred)), 4),
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 3),
        "rmse": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 3),
    }


def main():
    X, y, patients = load_data()
    features = list(X.columns)
    print(f"Loaded {len(X)} rows, {len(features)} features, {patients.nunique()} patients")

    # ---- 80/20 random split (same setup as the report) ----
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )
    scaler = StandardScaler().fit(X_train)  # fitted on training data only
    X_train_s = scaler.transform(X_train)
    X_test_s = scaler.transform(X_test)

    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    # ---- 5-fold cross-validation for every model ----
    print("\nRunning cross-validation...")
    cv_scores = {}
    for name, model in get_models(DEFAULT_XGB).items():
        scores = cross_val_score(model, X_train_s, y_train, cv=cv, scoring="r2")
        cv_scores[name] = (scores.mean(), scores.std())
        print(f"  {name:<18} CV R2 = {scores.mean():.4f} (+/- {scores.std():.4f})")

    # ---- tune XGBoost with GridSearchCV ----
    print("\nRunning hyperparameter tuning for XGBoost...")
    param_grid = {
        "n_estimators": [300, 400],
        "learning_rate": [0.05, 0.1],
        "max_depth": [3, 5, 7],
    }
    grid = GridSearchCV(
        XGBRegressor(objective="reg:squarederror", random_state=RANDOM_STATE, n_jobs=1),
        param_grid=param_grid,
        cv=cv,
        scoring="r2",
        n_jobs=-1,
    )
    grid.fit(X_train_s, y_train)
    best_params = grid.best_params_
    print("  Best XGBoost parameters:", best_params)

    best_index = grid.best_index_
    cv_scores["XGBoost"] = (
        grid.best_score_,
        grid.cv_results_["std_test_score"][best_index],
    )

    # ---- final fit and hold-out test results ----
    print("\nEvaluating on the 20% hold-out test set...")
    models = get_models(best_params)
    random_split = {}
    for name, model in models.items():
        model.fit(X_train_s, y_train)
        result = evaluate(y_test, model.predict(X_test_s))
        result["cv_r2_mean"] = round(float(cv_scores[name][0]), 4)
        result["cv_r2_std"] = round(float(cv_scores[name][1]), 4)
        random_split[name] = result

    # ---- same comparison, but the test patients are never seen in training ----
    # every patient has ~140 recordings, so a random row split lets the same
    # person appear on both sides. This split keeps each patient on one side.
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=RANDOM_STATE)
    train_idx, test_idx = next(splitter.split(X, y, groups=patients))
    g_scaler = StandardScaler().fit(X.iloc[train_idx])
    Xg_train = g_scaler.transform(X.iloc[train_idx])
    Xg_test = g_scaler.transform(X.iloc[test_idx])

    subject_split = {}
    for name, model in get_models(best_params).items():
        model.fit(Xg_train, y.iloc[train_idx])
        subject_split[name] = evaluate(y.iloc[test_idx], model.predict(Xg_test))

    # ---- XGBoost is the model we deploy ----
    final_model = models["XGBoost"]
    test_pred = final_model.predict(X_test_s)

    best_on_test = max(random_split, key=lambda m: random_split[m]["r2"])
    if best_on_test != "XGBoost":
        print(f"\nNote: {best_on_test} scored higher than XGBoost on the test set.")

    # feature importance (built-in) and SHAP
    importance = sorted(
        zip(features, final_model.feature_importances_.tolist()),
        key=lambda item: item[1],
        reverse=True,
    )
    shap_importance = []
    try:
        explainer = shap.TreeExplainer(final_model)
        shap_values = explainer.shap_values(X_test_s[:500])
        mean_abs = np.abs(shap_values).mean(axis=0)
        shap_importance = sorted(
            zip(features, mean_abs.tolist()), key=lambda item: item[1], reverse=True
        )
    except Exception as err:
        print("SHAP step skipped:", err)

    # ---- save everything ----
    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(final_model, MODEL_DIR / "best_model.pkl")
    joblib.dump(scaler, MODEL_DIR / "scaler.pkl")
    joblib.dump(features, MODEL_DIR / "features.pkl")

    # headline score = R2 on patients the model has never seen, as a percentage, no capping
    test_r2_percent = round(subject_split["XGBoost"]["r2"] * 100, 2)
    joblib.dump(test_r2_percent, MODEL_DIR / "model_accuracy.pkl")

    pd.DataFrame({"actual": y_test.values, "predicted": test_pred}).to_csv(
        MODEL_DIR / "prediction_results.csv", index=False
    )

    metrics = {
        "deployed_model": "XGBoost",
        "best_params": best_params,
        "dataset": {
            "records": int(len(X)),
            "patients": int(patients.nunique()),
            "features": len(features),
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
        },
        "random_split": random_split,
        "subject_split": subject_split,
        "feature_importance": [{"feature": f, "importance": v} for f, v in importance],
        "shap_importance": [{"feature": f, "importance": v} for f, v in shap_importance],
    }
    with open(MODEL_DIR / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    # ---- summary ----
    print("\nResults (random 80/20 split)")
    print(pd.DataFrame(random_split).T.to_string())
    print("\nResults (patients kept separate between train and test)")
    print(pd.DataFrame(subject_split).T.to_string())
    print(f"\nSaved model files to {MODEL_DIR}")


if __name__ == "__main__":
    main()
