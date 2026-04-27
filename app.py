# import streamlit as st
# import pandas as pd
# import joblib

# # Load model
# model = joblib.load("readmission_model.pkl")

# st.set_page_config(page_title="Hospital Readmission Predictor", layout="centered")

# st.title("🏥 Hospital Readmission Prediction System")
# st.markdown("### Enter Patient Details")

# # --- Patient Info ---
# col1, col2 = st.columns(2)

# with col1:
#     age = st.slider("Age", 10, 100)
#     time_in_hospital = st.slider("Days in Hospital", 1, 14)

# with col2:
#     num_medications = st.slider("Number of Medications", 1, 50)
#     previous_visits = st.slider("Previous Inpatient Visits", 0, 20)

# # --- Lab Procedures Selection ---
# st.markdown("### 🧪 Select Lab Procedures Performed")

# lab_options = [
#     "Blood Test", "Urine Test", "X-Ray", "MRI",
#     "CT Scan", "ECG", "Glucose Test", "Liver Function Test"
# ]

# selected_labs = st.multiselect("Choose Lab Tests", lab_options)

# # Convert to count (IMPORTANT)
# num_lab_procedures = len(selected_labs)

# st.write(f"🔢 Total Lab Procedures: **{num_lab_procedures}**")

# # --- Prediction ---
# if st.button("🔍 Predict Readmission Risk"):

#     # Create input dataframe
#     input_data = pd.DataFrame([[
#         age,
#         time_in_hospital,
#         num_medications,
#         num_lab_procedures
#     ]], columns=[
#         "age",
#         "time_in_hospital",
#         "num_medications",
#         "num_lab_procedures"
#     ])

#     # Match model features
#     for col in model.feature_names_in_:
#         if col not in input_data.columns:
#             input_data[col] = 0

#     input_data = input_data[model.feature_names_in_]

#     prob = model.predict_proba(input_data)[0][1]

#     st.markdown("---")
#     st.subheader("📊 Prediction Result")

#     st.write(f"**Risk Probability:** {prob:.2f}")

#     if prob < 0.3:
#         st.success("🟢 Low Risk")
#     elif prob < 0.7:
#         st.warning("🟡 Medium Risk")
#     else:
#         st.error("🔴 High Risk")
import streamlit as st
import pandas as pd
import joblib

# Load model
model = joblib.load("readmission_model.pkl")

# Load feature means (IMPORTANT FIX)
# means = pd.read_csv("feature_means.csv", index_col=0).squeeze()

st.set_page_config(page_title="Healthcare Readmission", layout="centered")
st.markdown("""
<style>

/* Background with depth */
.stApp {
    background: linear-gradient(135deg, #0f2027, #203a43, #2c5364);
}

/* Glass card effect */
.block-container {
    background: rgba(255, 255, 255, 0.05);
    padding: 2rem;
    border-radius: 15px;
    backdrop-filter: blur(10px);
}

/* Title */
h1 {
    text-align: center;
    color: #ffffff;
    font-weight: 700;
}

/* Section headers */
h2, h3 {
    color: #e0f7fa;
    margin-top: 1.5rem;
}

/* Button */
.stButton>button {
    background: linear-gradient(90deg, #00c6ff, #0072ff);
    color: white;
    border-radius: 12px;
    height: 3em;
    padding: 0 20px;
    width: auto;
    min-width: 200px;
    margin: auto;
    display: block;
    font-weight: bold;
    white-space: nowrap;
    text-align: center;
}

.stButton>button:hover {
    transform: scale(1.05);
}

/* Info box */
.stAlert {
    border-radius: 10px;
}

/* Progress bar */
.stProgress > div > div > div {
    background-color: #00c6ff;
}

/* Divider */
hr {
    border: 0;
    height: 1px;
    background: rgba(255,255,255,0.2);
    margin: 2rem 0;
}

</style>
""", unsafe_allow_html=True)

# ---- Title ----
st.title("🏥 Healthcare Readmission Prediction System")
st.markdown("Predict the likelihood of a patient being readmitted within 30 days.")

# ---- Sidebar Info ----
st.sidebar.header("ℹ️ About")
st.sidebar.write("""
This system uses Machine Learning (XGBoost) to estimate readmission risk.
It is designed for demonstration and academic purposes.
""")

# ---- Input Section ----
st.subheader("🧾 Patient Details")

col1, col2 = st.columns(2)

with col1:
    age = st.slider("Age", 10, 100, 50)
    time_in_hospital = st.slider("Days in Hospital", 1, 14, 5)
    num_emergency = st.slider("Emergency Visits", 0, 20, 1)

with col2:
    num_medications = st.slider("Number of Medications", 1, 50, 10)
    num_inpatient = st.slider("Previous Inpatient Visits", 0, 20, 2)
    num_outpatient = st.slider("Outpatient Visits", 0, 20, 2)

# ---- Lab Procedures ----
st.subheader("🧪 Lab Procedures")

lab_options = [
    "Blood Test", "Urine Test", "X-Ray", "MRI",
    "CT Scan", "ECG", "Glucose Test", "Liver Function Test"
]

selected_labs = st.multiselect("Select Tests Performed", lab_options)

num_lab_procedures = len(selected_labs)

st.info(f"Total Lab Procedures Selected: {num_lab_procedures}")

# ---- Prediction Button ----
if st.button("🔍 Predict Risk"):

    # Create input
    input_data = pd.DataFrame([[ 
    time_in_hospital,
    num_medications,
    num_lab_procedures,
    num_inpatient,
    num_emergency,
    num_outpatient
]], columns=[
    "time_in_hospital",
    "num_medications",
    "num_lab_procedures",
    "number_inpatient",
    "number_emergency",
    "number_outpatient"
])

    # Fill missing features safely (use 0 fallback)
    # for col in model.feature_names_in_:
    #     if col not in input_data.columns:
    #         input_data[col] = means[col]
    # input_data = input_data[model.feature_names_in_]

    # Prediction
    prob = float(model.predict_proba(input_data)[0][1])

    # Clip extreme values (stability fix)
    # prob = min(prob, 0.95)

    st.markdown("---")
    st.subheader("📊 Prediction Result")

    # Risk Meter
    st.progress(prob)

    st.write(f"### Risk Probability: {prob:.2f}")

    # Risk Label
    if prob < 0.35:
        st.success("🟢 Low Risk")
        st.write("Patient is unlikely to be readmitted.")
    elif prob < 0.6:
        st.warning("🟡 Medium Risk")
        st.write("Patient has moderate risk. Monitoring recommended.")
    else:
        st.error("🔴 High Risk")
        st.write("Patient is likely to be readmitted. Attention required.")

    # ---- Explanation Section ----
    st.markdown("### 🧠 Model Insight")
    st.write("""
    - Higher hospital stay and medications increase risk  
    - More lab procedures may indicate complications  
    - Previous admissions strongly influence prediction  
    """)

# ---- Footer ----
st.markdown("---")
st.caption("Built using Machine Learning (XGBoost) + Streamlit")