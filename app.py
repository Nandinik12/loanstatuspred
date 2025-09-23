
import streamlit as st
import pandas as pd
import numpy as np
import pickle
import glob
import io

st.set_page_config(page_title="Loan Status Predictor", page_icon="💳", layout="centered")

st.title("💳 Loan Status Predictor (Streamlit)")

st.markdown("""
This app loads your trained model (`TrainedModel.sav`) and predicts **Loan_Status** for new data.
- Upload a CSV with the same columns you used for training (excluding `Loan_Status`).
- If your raw columns are categorical (e.g., `Married`, `Gender`), the app will apply common mappings used in the Loan Prediction dataset.
- If a training CSV is found (e.g., `train_*.csv`) in the current folder, the app will use its column order to align features.
""")

@st.cache_resource
def load_model():
    try:
        with open("TrainedModel.sav", "rb") as f:
            model = pickle.load(f)
        return model, None
    except Exception as e:
        return None, str(e)

model, model_err = load_model()

if model is None:
    st.error("Could not load `TrainedModel.sav`. Please make sure the file is in the same folder.")
    with st.expander("How to export your model from your notebook"):
        st.code("""
import pickle
# assuming your trained classifier is named `classifier`
with open("TrainedModel.sav", "wb") as f:
    pickle.dump(classifier, f)
""", language="python")
    st.stop()

# Try to discover expected column order from a train CSV
def discover_expected_columns():
    try:
        csvs = sorted(glob.glob("train*.csv")) + sorted(glob.glob("*Loan*.csv"))
        for path in csvs:
            try:
                df = pd.read_csv(path)
                if "Loan_ID" in df.columns and "Loan_Status" in df.columns:
                    cols = [c for c in df.columns if c not in ("Loan_ID", "Loan_Status")]
                else:
                    # fallback: use all columns except obvious ID/status if present
                    cols = [c for c in df.columns if c not in ("Loan_ID", "Loan_Status")]
                if len(cols) > 0:
                    return cols, path
            except Exception:
                continue
    except Exception:
        pass
    return None, None

expected_cols, inferred_from = discover_expected_columns()
if expected_cols:
    st.info(f"Expected feature order inferred from `{inferred_from}`: {expected_cols}")
else:
    st.warning("Could not infer expected feature order from a local training CSV. "
               "We'll use the uploaded CSV's column order. Make sure it matches training.")

# Common categorical mappings for the Kaggle Loan Prediction dataset
def apply_common_mappings(df: pd.DataFrame) -> pd.DataFrame:
    mapped = df.copy()
    if "Married" in mapped.columns:
        mapped["Married"] = mapped["Married"].replace({"No": 0, "Yes": 1}).fillna(mapped["Married"])
    if "Education" in mapped.columns:
        mapped["Education"] = mapped["Education"].replace({"Graduate": 0, "Not Graduate": 1}).fillna(mapped["Education"])
    if "Gender" in mapped.columns:
        mapped["Gender"] = mapped["Gender"].replace({"Female": 0, "Male": 1}).fillna(mapped["Gender"])
    if "Self_Employed" in mapped.columns:
        mapped["Self_Employed"] = mapped["Self_Employed"].replace({"No": 0, "Yes": 1}).fillna(mapped["Self_Employed"])
    if "Property_Area" in mapped.columns:
        mapped["Property_Area"] = mapped["Property_Area"].replace({"Rural": 0, "Semiurban": 1, "Urban": 2}).fillna(mapped["Property_Area"])
    if "Dependents" in mapped.columns:
        mapped["Dependents"] = mapped["Dependents"].replace({"3+": 3})
        # convert to numeric if possible
        try:
            mapped["Dependents"] = pd.to_numeric(mapped["Dependents"])
        except Exception:
            pass

    # Attempt to coerce numerics sensibly
    for c in mapped.columns:
        if mapped[c].dtype == object:
            try:
                mapped[c] = pd.to_numeric(mapped[c])
            except Exception:
                pass
    return mapped

st.subheader("📤 Upload CSV for batch prediction")
uploaded = st.file_uploader("Upload a CSV (no `Loan_Status` column)", type=["csv"])

if uploaded is not None:
    try:
        df_in = pd.read_csv(uploaded)
    except Exception as e:
        st.error(f"Failed to read CSV: {e}")
        st.stop()

    # Drop label if present
    if "Loan_Status" in df_in.columns:
        st.warning("`Loan_Status` column found in uploaded CSV; dropping it for prediction.")
        df_in = df_in.drop(columns=["Loan_Status"])

    # Keep Loan_ID if present for reporting
    loan_id = df_in["Loan_ID"] if "Loan_ID" in df_in.columns else None

    # Apply mappings
    df_proc = apply_common_mappings(df_in)

    # Remove Loan_ID from features if present
    if "Loan_ID" in df_proc.columns:
        df_proc = df_proc.drop(columns=["Loan_ID"])

    # Drop rows with NA (match notebook behavior of dropna)
    before = len(df_proc)
    df_proc = df_proc.dropna()
    dropped = before - len(df_proc)
    if dropped > 0:
        st.info(f"Dropped {dropped} rows containing missing values to match training behavior.")

    # Align column order if possible
    if expected_cols:
        missing = [c for c in expected_cols if c not in df_proc.columns]
        extra = [c for c in df_proc.columns if c not in expected_cols]
        if missing:
            st.error(f"The following expected columns are missing from your CSV: {missing}")
            st.stop()
        # Reindex to expected order and drop any extras
        df_proc = df_proc.reindex(columns=expected_cols)
    else:
        st.info("Using the uploaded CSV's column order. Ensure it matches the model's training order.")

    # Predict
    try:
        preds = model.predict(df_proc)
        # Convert numeric to labels if matching typical mapping
        out = pd.DataFrame({"Prediction": preds})
        # attach Loan_ID
        if loan_id is not None:
            # Align lengths if rows got dropped
            if len(loan_id) == len(out):
                out.insert(0, "Loan_ID", loan_id.values)
        st.success("Predictions completed!")
        st.dataframe(out.head(50))
        # Download
        csv_bytes = out.to_csv(index=False).encode("utf-8")
        st.download_button("Download predictions as CSV", data=csv_bytes, file_name="predictions.csv", mime="text/csv")
    except Exception as e:
        st.error(f"Prediction failed: {e}")
        st.stop()

st.markdown("---")
st.caption("Tip: run with `streamlit run app.py --server.port 8000 --server.address 0.0.0.0` and share via ngrok.")
