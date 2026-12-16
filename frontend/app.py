"""
NeuroPredict dashboard (Streamlit).

Start the API first, then run from the frontend folder:
    streamlit run app.py
"""
import os

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

API_URL = os.getenv(
    "NEUROPREDICT_API",
    "https://neuropredict-backend-1wsv.onrender.com"
).rstrip("/")

SEVERITY_COLOURS = {
    "Very Mild": "green",
    "Mild": "blue",
    "Moderate": "orange",
    "Severe": "red",
}

st.set_page_config(page_title="NeuroPredict", page_icon="🧠", layout="wide")


# ---------- small helpers ----------

def api_get(path, **params):
    try:
        response = requests.get(f"{API_URL}{path}", params=params, timeout=15)
        response.raise_for_status()
        return response.json()
    except requests.RequestException as err:
        st.error(f"Could not reach the API at {API_URL}. Is it running? ({err})")
        st.stop()


def importance_chart(items, title):
    df = pd.DataFrame(items).head(10)
    if df.empty:
        st.info("No data available for this chart.")
        return
    fig = px.bar(df[::-1], x="importance", y="feature", orientation="h", title=title)
    fig.update_layout(yaxis_title="", xaxis_title="Importance", height=400)
    st.plotly_chart(fig, width="stretch")


# ---------- pages ----------

def dashboard_page():
    st.title("Dashboard")
    stats = api_get("/stats")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total patients", stats["total_patients"])
    col2.metric("Model", stats["model_name"])
    col3.metric("R² score", stats["r2_score"])
    col4.metric("Features", stats["feature_count"])

    left, right = st.columns(2)
    with left:
        importance_chart(api_get("/feature-importances"), "Feature importance (XGBoost)")
    with right:
        comparison = pd.DataFrame(api_get("/model-comparison"))
        fig = px.bar(
            comparison, x="model", y="r2", title="Model comparison (R² on random 80/20 test split)",
            color="model",
        )
        fig.update_layout(showlegend=False, xaxis_title="", yaxis_title="R²", height=400)
        fig.update_yaxes(range=[max(0, comparison["r2"].min() - 0.05), 1])
        st.plotly_chart(fig, width="stretch")

    points = pd.DataFrame(api_get("/prediction-plot", limit=400))
    fig = px.scatter(
        points, x="actual", y="predicted", opacity=0.6,
        title="Actual vs predicted total UPDRS (test set)",
    )
    low, high = points["actual"].min(), points["actual"].max()
    fig.add_trace(go.Scatter(x=[low, high], y=[low, high], mode="lines", name="Perfect prediction"))
    fig.update_layout(height=450)
    st.plotly_chart(fig, width="stretch")


def model_training_page():
    st.title("Model Training")
    info = api_get("/model-info")

    cols = st.columns(7)
    cols[0].metric("Model", info["model"])
    cols[1].metric("R² (unseen patients)", info["r2"])
    cols[2].metric("MAE", info["mae"])
    cols[3].metric("RMSE", info["rmse"])
    cols[4].metric("Records", info["records"])
    cols[5].metric("Features", info["features"])
    cols[6].metric("Split", "80% / 20%")

    plot = pd.DataFrame(api_get("/prediction-plot", limit=50))
    plot["sample"] = range(len(plot))
    fig = px.line(plot, x="sample", y=["actual", "predicted"], title="Actual vs predicted UPDRS (50 test samples)")
    fig.update_layout(yaxis_title="Total UPDRS", legend_title="")
    st.plotly_chart(fig, width="stretch")

    st.subheader("Top features by SHAP value")
    importance_chart(api_get("/shap-importances"), "Mean absolute SHAP value")

    st.subheader("All five models")
    table = pd.DataFrame(api_get("/model-comparison")).rename(
        columns={
            "model": "Model",
            "r2": "R² (random split)",
            "mae": "MAE",
            "rmse": "RMSE",
            "cv_r2": "CV R²",
            "cv_r2_std": "CV std",
            "subject_split_r2": "R² (unseen patients)",
            "subject_split_mae": "MAE (unseen patients)",
        }
    )
    st.dataframe(table, hide_index=True, width="stretch")
    st.caption(
        "The random split can place recordings of the same patient in both train and test sets. "
        "The 'unseen patients' columns keep each patient on one side only."
    )
    st.caption(f"Best XGBoost parameters: {info['best_params']}")


def predictions_page():
    st.title("Predictions")

    # result of the latest prediction sits at the top
    result = st.session_state.get("last_result")
    with st.container(border=True):
        st.subheader("Prediction Result")
        if result:
            colour = SEVERITY_COLOURS[result["severity"]]
            st.markdown(f"**UPDRS:** {result['updrs_score']}")
            st.markdown(f"**Severity:** :{colour}[{result['severity']}]")
            st.markdown(f"**Model R² on unseen patients:** {result['model_r2']}%")
            st.progress(min(result["model_r2"] / 100, 1.0))
        else:
            st.write("Fill in the form below and press Predict.")

    with st.form("prediction_form"):
        st.subheader("Patient Information")
        c1, c2 = st.columns(2)
        age = c1.number_input("Age", min_value=18, max_value=100, value=60, step=1)
        gender = c2.selectbox("Gender", ["male", "female"])

        st.subheader("Clinical Features")
        left, right = st.columns(2)
        with left:
            tremor = st.slider("Tremor Severity", 0, 5, 0)
            rigidity = st.slider("Rigidity Level", 0, 5, 0)
            bradykinesia = st.slider("Bradykinesia (Slow Movements)", 0, 5, 0)
            balance = st.slider("Balance Issues", 0, 5, 0)
            walking = st.slider("Walking Difficulty", 0, 5, 0)
            speech = st.slider("Speech Problem", 0, 5, 0)
            sleep_disorder = st.slider("Sleep Disorder", 0, 5, 0)
            smell = st.slider("Loss of Smell", 0, 5, 0)
        with right:
            sleep_hours = st.slider("Sleep Hours", 0.0, 12.0, 7.0, step=0.5)
            activity = st.slider("Physical Activity", 0, 5, 0)
            stress = st.selectbox("Stress Level", ["Low", "Medium", "High"])
            duration = st.number_input("Disease Duration (years)", min_value=0.0, max_value=60.0, value=0.0)
            reference = st.number_input("Reference UPDRS Score (optional)", min_value=0.0, max_value=260.0, value=0.0)

        submitted = st.form_submit_button("Predict Parkinson's")

    st.caption(
        "Sleep hours, physical activity, stress level, disease duration and the reference score "
        "are saved for the clinician's context. The model itself uses age, gender and the "
        "symptom ratings."
    )

    if submitted:
        payload = {
            "age": int(age),
            "gender": gender,
            "tremor": tremor,
            "rigidity": rigidity,
            "bradykinesia": bradykinesia,
            "balance": balance,
            "walking_difficulty": walking,
            "speech_problem": speech,
            "sleep_disorder": sleep_disorder,
            "loss_of_smell": smell,
            "sleep_hours": sleep_hours,
            "physical_activity": activity,
            "stress_level": stress,
            "disease_duration": duration,
            "updrs_score": reference if reference > 0 else None,
        }
        try:
            response = requests.post(f"{API_URL}/predict", json=payload, timeout=15)
            response.raise_for_status()
        except requests.RequestException as err:
            st.error(f"Prediction failed: {err}")
            return
        st.session_state["last_result"] = response.json()
        st.rerun()


def history_page():
    st.title("Prediction History")
    records = api_get("/history")

    if not records:
        st.info("No predictions saved yet.")
        return

    df = pd.DataFrame(records)
    search = st.text_input("Search by patient ID, gender or severity")
    if search:
        mask = df.astype(str).apply(lambda col: col.str.contains(search, case=False)).any(axis=1)
        df = df[mask]

    st.dataframe(df, hide_index=True, width="stretch")

    st.subheader("Delete a record")
    if df.empty:
        return
    chosen = st.selectbox("Patient ID", df["patient_id"].tolist())
    if st.button("Delete record"):
        response = requests.delete(f"{API_URL}/history/{chosen}", timeout=15)
        if response.ok:
            st.success(f"Deleted {chosen}")
            st.rerun()
        else:
            st.error("Could not delete that record.")


# ---------- layout ----------

st.sidebar.title("🧠 NeuroPredict")
page = st.sidebar.radio(
    "Navigate",
    ["Dashboard", "Model Training", "Predictions", "Prediction History"],
    label_visibility="collapsed",
)
st.sidebar.markdown("---")
st.sidebar.warning(
    "Academic prototype only. Not a substitute for assessment by a qualified neurologist."
)

if page == "Dashboard":
    dashboard_page()
elif page == "Model Training":
    model_training_page()
elif page == "Predictions":
    predictions_page()
else:
    history_page()
