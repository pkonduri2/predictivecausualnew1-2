import streamlit as st
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression

st.set_page_config(page_title="PFAS → Methylation & Simulated Phenotype")

# -----------------------------
# Load dataset
# -----------------------------
df = pd.read_csv("pfas_dmr_data.csv")

st.title("PFAS Exposure → DNA Methylation Modeling")

st.write("Dataset preview:")
st.dataframe(df.head())

# -----------------------------
# Define required columns
# -----------------------------
feature_col = "pfas_exposure"
target_col = "meth.diff"
q_col = "q value"

for col in [feature_col, target_col]:
    if col not in df.columns:
        st.error(f"Required column '{col}' not found in dataset.")
        st.stop()

# -----------------------------
# Clean data
# -----------------------------
df_model = df[[feature_col, target_col]].dropna()

if len(df_model) < 2:
    st.error("Not enough data to train predictive model.")
    st.stop()

X = df_model[[feature_col]]
y = df_model[target_col]

# =====================================================
# TOGGLE: SIMULATED PHENOTYPE MODE
# =====================================================
use_simulated_phenotype = st.toggle(
    "Use simulated phenotype (method testing only)",
    value=False
)

if use_simulated_phenotype:
    st.warning(
        "Phenotypes are SIMULATED for pipeline validation only. "
        "No biological or clinical conclusions should be drawn."
    )

# =====================================================
# SECTION 1: PREDICTIVE MODEL (OBSERVED DATA)
# =====================================================
st.header("Predictive Model: PFAS → Methylation")

predictive_model = LinearRegression()
predictive_model.fit(X, y)

pfas_min = float(X[feature_col].min())
pfas_max = float(X[feature_col].max())

pfas_value = st.slider(
    "Select PFAS exposure level (observed range)",
    min_value=pfas_min,
    max_value=pfas_max,
    value=float(X[feature_col].median())
)

if st.button("Predict methylation difference"):
    input_df = pd.DataFrame({feature_col: [pfas_value]})
    prediction = predictive_model.predict(input_df)[0]
    st.success(f"Predicted methylation difference: {prediction:.4f}")

with st.expander("Predictive model details"):
    st.write("Model type: Linear regression")
    st.write("Intercept:", predictive_model.intercept_)
    st.write("Slope (PFAS effect):", predictive_model.coef_[0])
    st.write("Number of DMRs used:", len(df_model))

# =====================================================
# SECTION 2: CAUSAL INTERPRETATION (EDGE-LEVEL)
# =====================================================
st.header("Causal Interpretation: PFAS → Methylation")

st.caption(
    "This section estimates the causal effect of PFAS on methylation only. "
    "Downstream phenotypic effects require additional data."
)

causal_effect = predictive_model.coef_[0]
st.write("Approximate causal effect (Δmethylation per unit PFAS):", causal_effect)

delta_pfas = st.slider(
    "Simulate PFAS increase (within observed range)",
    0.0,
    float(pfas_max - pfas_min),
    float((pfas_max - pfas_min) / 2)
)

estimated_change = delta_pfas * causal_effect
st.write(f"Estimated methylation change: {estimated_change:.4f}")

# =====================================================
# SECTION 3: SIMULATED PHENOTYPE PIPELINE (OPTIONAL)
# =====================================================
if use_simulated_phenotype:

    st.header("Simulated Phenotype Model (Method Validation)")

    if q_col not in df.columns:
        st.error("q value column required for simulation not found.")
        st.stop()

    # Select top PFAS-associated DMRs
    top_dmrs = (
        df[[feature_col, target_col, q_col]]
        .dropna()
        .sort_values(q_col)
        .head(20)
        .copy()
    )

    if len(top_dmrs) < 5:
        st.error("Not enough DMRs to simulate phenotype.")
        st.stop()

    # Normalize methylation
    top_dmrs["meth.norm"] = (
        (top_dmrs[target_col] - top_dmrs[target_col].mean())
        / top_dmrs[target_col].std()
    )

    # Simulation parameters
    st.subheader("Simulation parameters")

    beta_m = st.slider(
        "Methylation → phenotype effect (βₘ)",
        0.0, 1.0, 0.6, 0.05
    )

    beta_p = st.slider(
        "Direct PFAS → phenotype effect (βₚ)",
        0.0, 1.0, 0.3, 0.05
    )

    noise_sd = st.slider(
        "Noise level (σ)",
        0.0, 1.0, 0.5, 0.05
    )

    np.random.seed(42)
    noise = np.random.normal(0, noise_sd, size=len(top_dmrs))

    # Simulate phenotype
    top_dmrs["simulated_phenotype"] = (
        beta_m * top_dmrs["meth.norm"]
        + beta_p * top_dmrs[feature_col]
        + noise
    )

    # Train phenotype model
    X_pheno = top_dmrs[[feature_col, "meth.norm"]]
    y_pheno = top_dmrs["simulated_phenotype"]

    pheno_model = LinearRegression()
    pheno_model.fit(X_pheno, y_pheno)

    st.subheader("Recovered effects from simulated model")
    st.write("Estimated PFAS effect:", pheno_model.coef_[0])
    st.write("Estimated methylation effect:", pheno_model.coef_[1])

    st.caption(
        "Recovered coefficients should approximately match the simulation parameters "
        "if the pipeline is working correctly."
    )
