# -*- coding: utf-8 -*-
# app.py — Professional Diabetes Predictor (single file)

import streamlit as st
import pickle
import numpy as np
import pandas as pd
import sqlite3
import hashlib
import os
from pathlib import Path

# ----- Page Config -----
st.set_page_config(page_title="💉 Diabetes Predictor — Professional", page_icon="💉", layout="centered")

# ----- CSS Styles -----
st.markdown("""
<style>
.stApp { background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%); }
.header { font-size:32px; font-weight:700; color:#2b8cbe; text-align:center; margin-bottom:20px; }
.subheader { font-size:18px; color:#555555; }
.card { padding:20px; border-radius:12px; background: #ffffff; box-shadow: 0 6px 20px rgba(0,0,0,0.1); margin-bottom:20px; }
.stButton>button { background-color: #2b8cbe; color:white; border-radius:8px; height:40px; }
</style>
""", unsafe_allow_html=True)

# ----- Database Setup -----
DB_PATH = os.path.join(os.getcwd(), "users.db")
conn = sqlite3.connect(DB_PATH, check_same_thread=False)
cursor = conn.cursor()
cursor.execute('''
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT UNIQUE NOT NULL,
    password TEXT NOT NULL
)
''')
conn.commit()

# ----- Authentication Functions -----
def hash_password(password):
    return hashlib.sha256(password.encode()).hexdigest()

def create_user(username, password):
    hashed = hash_password(password)
    try:
        cursor.execute("INSERT INTO users (username, password) VALUES (?, ?)", (username, hashed))
        conn.commit()
        return True, "User created successfully."
    except sqlite3.IntegrityError:
        return False, "Username already exists."

def verify_user(username, password):
    cursor.execute("SELECT password FROM users WHERE username=?", (username,))
    row = cursor.fetchone()
    if row:
        return hash_password(password) == row[0]
    return False

# ----- Load Model & Scaler -----
MODEL_PATH = Path("diabetes_model.pkl")
SCALER_PATH = Path("scaler.pkl")
if not MODEL_PATH.exists() or not SCALER_PATH.exists():
    st.error("Model files not found. Upload diabetes_model.pkl and scaler.pkl to the app folder.")
    st.stop()

with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)
with open(SCALER_PATH, "rb") as f:
    scaler = pickle.load(f)

FEATURE_COLUMNS = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
                   "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"]

# ----- Sidebar -----
st.sidebar.title("🔐 Account")
menu = st.sidebar.radio("Menu", ["Login", "Sign up", "About"])

if menu == "About":
    st.sidebar.write("Built with ❤️ for your semester project. Secure demo only.")
    st.markdown("""
    <div class='card'>
        <div class='header'>Welcome to Diabetes Predictor</div>
        <div class='subheader'>Estimate diabetes risk using a trained ML model.</div>
    </div>
    """, unsafe_allow_html=True)
    st.stop()

if menu == "Sign up":
    st.sidebar.subheader("Create an account")
    new_user = st.sidebar.text_input("Username")
    new_pass = st.sidebar.text_input("Password", type="password")
    if st.sidebar.button("Create account"):
        if not new_user or not new_pass:
            st.sidebar.warning("Enter username and password.")
        else:
            ok, msg = create_user(new_user.strip(), new_pass.strip())
            if ok:
                st.sidebar.success(msg + " You can login now.")
            else:
                st.sidebar.error(msg)
    st.stop()

# ----- Login -----
st.sidebar.subheader("Login")
username = st.sidebar.text_input("Username")
password = st.sidebar.text_input("Password", type="password")
if st.sidebar.button("Login"):
    if not username or not password:
        st.sidebar.warning("Enter username & password.")
    else:
        if verify_user(username.strip(), password.strip()):
            st.session_state["logged_in"] = True
            st.session_state["user"] = username.strip()
            st.sidebar.success("Logged in")
        else:
            st.sidebar.error("Invalid username or password.")

if "logged_in" not in st.session_state or not st.session_state.get("logged_in"):
    st.info("Please sign up or log in from the sidebar to continue.")
    st.stop()

# ----- Main App -----
user = st.session_state.get("user", "User")
st.markdown(f"<div class='card'><div class='header'>Welcome, {user} — ready to predict diabetes?</div>"
            f"<div class='subheader'>Enter patient data or upload a batch CSV/Excel.</div></div>", unsafe_allow_html=True)

# --- Single Patient ---
col1, col2 = st.columns([2,1])
with col1:
    st.subheader("Enter patient data")
    with st.form("single_patient_form"):
        pregnancies = st.number_input("Pregnancies", min_value=0, max_value=20, value=0)
        glucose = st.number_input("Glucose", min_value=0, max_value=300, value=120)
        bp = st.number_input("Blood Pressure", min_value=0, max_value=200, value=70)
        skin = st.number_input("Skin Thickness", min_value=0, max_value=100, value=20)
        insulin = st.number_input("Insulin", min_value=0, max_value=900, value=85)
        bmi = st.number_input("BMI", min_value=0.0, max_value=70.0, value=25.0, format="%.1f")
        dpf = st.number_input("Diabetes Pedigree Function", min_value=0.0, max_value=5.0, value=0.5, format="%.3f")
        age = st.number_input("Age", min_value=1, max_value=120, value=30)
        submit = st.form_submit_button("Predict")

    if submit:
        input_arr = np.array([[pregnancies, glucose, bp, skin, insulin, bmi, dpf, age]])
        input_scaled = scaler.transform(input_arr)
        pred = model.predict(input_scaled)[0]
        prob = model.predict_proba(input_scaled)[0][1] if hasattr(model, "predict_proba") else None
        if pred == 1:
            st.error(f"Prediction: Diabetes (risk ≈ {prob:.2f})" if prob else "Prediction: Diabetes")
        else:
            st.success(f"Prediction: No Diabetes (risk ≈ {prob:.2f})" if prob else "Prediction: No Diabetes")

with col2:
    st.subheader("Tips")
    st.info("Use realistic values. DPF is a family-history risk number (0.0–~2.5).")
    st.write("- Glucose, BMI, and Age are strong predictors.")

st.markdown("---")

# --- Batch Prediction ---
st.subheader("Batch prediction")
st.markdown("Upload a CSV or Excel with columns: " + ", ".join(FEATURE_COLUMNS))
uploaded_file = st.file_uploader("Upload file", type=["csv", "xlsx"])
if uploaded_file:
    try:
        if str(uploaded_file).endswith(".csv"):
            batch_df = pd.read_csv(uploaded_file)
        else:
            batch_df = pd.read_excel(uploaded_file)
        st.write("Preview:")
        st.dataframe(batch_df.head())

        if not all(col in batch_df.columns for col in FEATURE_COLUMNS):
            st.error("Uploaded file missing columns: " + ", ".join(FEATURE_COLUMNS))
        else:
            batch_scaled = scaler.transform(batch_df[FEATURE_COLUMNS].values)
            preds = model.predict(batch_scaled)
            batch_df["Predicted_Outcome"] = preds
            batch_df["Prediction_Label"] = batch_df["Predicted_Outcome"].apply(lambda x: "Diabetes" if x==1 else "No Diabetes")
            st.success("Batch predictions complete!")
            st.dataframe(batch_df.head())
            st.download_button("Download results (Excel)", data=batch_df.to_excel(index=False), file_name="predictions.xlsx")
    except Exception as e:
        st.error("Error: " + str(e))

# ----- Logout -----
if st.button("Logout"):
    st.session_state.clear()
    st.experimental_rerun()
