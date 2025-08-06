import streamlit as st
import base64
import pandas as pd
import requests
import matplotlib.pyplot as plt
import seaborn as sns
from fpdf import FPDF

# Set Streamlit config
st.set_page_config(page_title="Loan Predictor", layout="wide")

# ----------------------------------
# 🔳 ADD LIGHT BACKGROUND IMAGE
# ----------------------------------

def add_bg_from_local(image_file):
    with open(image_file, "rb") as f:
        encoded = base64.b64encode(f.read()).decode()
    css = f"""
    <style>
    .stApp {{
        background-image: url("data:image/jpg;base64,{encoded}");
        background-size: cover;
        background-position: center;
        background-repeat: no-repeat;
        background-attachment: fixed;
    }}
    .main, .block-container {{
        background-color: rgba(255, 255, 255, 0.85);  /* translucent white */
        padding: 1.5rem;
        border-radius: 10px;
    }}
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)
    

add_bg_from_local("background.jpg")

# ----------------------------------
# 🔄 Load data for visualizations
# ----------------------------------

data = pd.read_csv("loan_data.csv")

st.title("🏦 Smart Loan Approval Predictor")

st.markdown("This app predicts loan approval and shows applicant summary + loan data visualizations.")

# -----------------------------
# SIDEBAR USER INPUT SECTION
# -----------------------------
st.sidebar.header("📋 Applicant Details")

def user_input():
    gender = st.sidebar.selectbox("Gender", ["Male", "Female"])
    married = st.sidebar.selectbox("Married", ["Yes", "No"])
    dependents = st.sidebar.selectbox("Dependents", ["0", "1", "2", "3+"])
    education = st.sidebar.selectbox("Education", ["Graduate", "Not Graduate"])
    self_employed = st.sidebar.selectbox("Self Employed", ["Yes", "No"])
    applicant_income = st.sidebar.number_input("Applicant Income", 0, 100000, 5000)
    coapplicant_income = st.sidebar.number_input("Coapplicant Income", 0, 50000, 0)
    loan_amount = st.sidebar.slider("Loan Amount (in thousands)", 10, 700, 100)
    loan_term = st.sidebar.selectbox("Loan Term (days)", [360, 120, 180, 240, 300, 480, 60, 84])
    credit_history = st.sidebar.selectbox("Credit History", ["Good (1.0)", "Bad (0.0)"])
    property_area = st.sidebar.selectbox("Property Area", ["Urban", "Rural", "Semiurban"])

    features = [
        1 if gender == "Male" else 0,
        1 if married == "Yes" else 0,
        3 if dependents == "3+" else int(dependents),
        0 if education == "Graduate" else 1,
        1 if self_employed == "Yes" else 0,
        applicant_income,
        coapplicant_income,
        loan_amount,
        loan_term,
        1.0 if credit_history == "Good (1.0)" else 0.0,
        {"Urban": 0, "Rural": 1, "Semiurban": 2}[property_area]
    ]

    readable = {
        "Gender": gender,
        "Married": married,
        "Dependents": dependents,
        "Education": education,
        "Self Employed": self_employed,
        "Applicant Income": applicant_income,
        "Coapplicant Income": coapplicant_income,
        "Loan Amount": loan_amount,
        "Loan Term": loan_term,
        "Credit History": credit_history,
        "Property Area": property_area
    }

    return features, readable

features, readable_input = user_input()

# -------------------------
# 🔮 Predict Button Section
# -------------------------

if st.sidebar.button("Predict Loan Approval"):
    with st.spinner("Sending data to model..."):
        response = requests.post("http://127.0.0.1:5000/predict", json={"features": features})
        if response.status_code == 200:
            result = response.json()["prediction"]
            approved = result == 1
            status_text = "✅ Approved" if approved else "❌ Not Approved"
            status_clean = "Approved" if approved else "Not Approved"

            # --- Prediction Result ---
            st.success(f"### Result: {status_text}")

            st.markdown("### 🧾 Applicant Summary")
            st.json(readable_input)

            # --- PDF Report ---
            pdf = FPDF()
            pdf.add_page()
            pdf.set_font("Arial", size=12)
            pdf.cell(200, 10, txt="Loan Prediction Report", ln=True, align="C")
            pdf.ln(10)

            for key, value in readable_input.items():
                pdf.cell(200, 8, txt=f"{key}: {value}", ln=True)

            pdf.ln(5)
            pdf.set_font("Arial", 'B', 14)
            pdf.cell(200, 10, txt=f"Prediction: {status_clean}", ln=True)

            pdf_path = "loan_report.pdf"
            pdf.output(pdf_path)

            with open(pdf_path, "rb") as f:
                b64 = base64.b64encode(f.read()).decode()
            href = f'<a href="data:application/octet-stream;base64,{b64}" download="loan_report.pdf">📄 Download Prediction Report</a>'
            st.markdown(href, unsafe_allow_html=True)

            # -------------------
            # 📊 Visualizations
            # -------------------
            st.markdown("### 📊 Loan Dataset Visualizations")

            col1, col2 = st.columns(2)

            with col1:
                st.write("**Loan Status Count**")
                sns.countplot(x="Loan_Status", data=data)
                st.pyplot(plt.gcf()); plt.clf()

                st.write("**Credit History vs Loan Status**")
                sns.countplot(x="Credit_History", hue="Loan_Status", data=data)
                st.pyplot(plt.gcf()); plt.clf()

            with col2:
                st.write("**Loan Amount Distribution**")
                sns.histplot(data["LoanAmount"].dropna(), kde=True)
                st.pyplot(plt.gcf()); plt.clf()

                st.write("**Income vs Loan Amount**")
                sns.scatterplot(x="ApplicantIncome", y="LoanAmount", hue="Loan_Status", data=data)
                st.pyplot(plt.gcf()); plt.clf()
        else:
            st.error("Error from backend: " + response.json().get("error", "Unknown error"))
