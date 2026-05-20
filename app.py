import streamlit as st
import pandas as pd
import pickle

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Mental Health Prediction System",
    page_icon="🧠",
    layout="wide"
)

# ---------------- CUSTOM CSS ----------------
st.markdown("""
<style>

.main {
    background-color: #f4f7fb;
}

.stApp {
    background: linear-gradient(to right, #eef2f7, #dbe9f4);
    font-family: 'Segoe UI', sans-serif;
}

.title {
    text-align: center;
    font-size: 42px;
    font-weight: bold;
    color: #1f3c88;
    margin-top: 10px;
}

.subtitle {
    text-align: center;
    font-size: 18px;
    color: #4a4a4a;
    margin-bottom: 30px;
}

.card {
    background-color: white;
    padding: 30px;
    border-radius: 20px;
    box-shadow: 0px 4px 20px rgba(0,0,0,0.1);
}

.result-success {
    padding: 20px;
    border-radius: 15px;
    background-color: #d4edda;
    color: #155724;
    font-size: 20px;
    font-weight: bold;
    text-align: center;
}

.result-danger {
    padding: 20px;
    border-radius: 15px;
    background-color: #f8d7da;
    color: #721c24;
    font-size: 20px;
    font-weight: bold;
    text-align: center;
}

.stButton>button {
    width: 100%;
    background-color: #1f3c88;
    color: white;
    font-size: 18px;
    border-radius: 12px;
    height: 50px;
    border: none;
    transition: 0.3s;
}

.stButton>button:hover {
    background-color: #162d66;
    color: white;
}

</style>
""", unsafe_allow_html=True)

# ---------------- LOAD MODEL ----------------
model = pickle.load(open('mental_health_model.pkl', 'rb'))
scaler = pickle.load(open('scaler.pkl', 'rb'))
columns = pickle.load(open('model_columns.pkl', 'rb'))

# ---------------- TITLE SECTION ----------------
st.markdown(
    '<div class="title">🧠 Mental Health Prediction System</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">AI-Based Employee Mental Health Risk Analysis & Prediction</div>',
    unsafe_allow_html=True
)

# ---------------- MAIN CARD ----------------
with st.container():
    st.markdown('<div class="card">', unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:

        Age = st.number_input(
            "Age",
            min_value=18,
            max_value=65,
            value=25
        )

        Gender = st.selectbox(
            "Gender",
            ["Male", "Female", "Other"]
        )

        family_history = st.selectbox(
            "Family History",
            ["Yes", "No"]
        )

        remote_work = st.selectbox(
            "Remote Work",
            ["Yes", "No"]
        )

    with col2:

        benefits = st.selectbox(
            "Benefits Provided",
            ["Yes", "No", "Don't know"]
        )

        care_options = st.selectbox(
            "Care Options",
            ["Yes", "No", "Not sure"]
        )

        work_interfere = st.selectbox(
            "Work Interference",
            ["Never", "Rarely", "Sometimes", "Often"]
        )

    st.write("")

    # ---------------- PREDICT BUTTON ----------------
    if st.button("Predict Mental Health Status"):

        input_data = {
            'Age': Age,
            'Gender': Gender,
            'family_history': family_history,
            'remote_work': remote_work,
            'benefits': benefits,
            'care_options': care_options,
            'work_interfere': work_interfere
        }

        input_df = pd.DataFrame([input_data])

        # Add missing columns
        for col in columns:
            if col not in input_df.columns:
                input_df[col] = 0

        input_df = input_df[columns]

        # Encoding
        input_df = input_df.replace({
            'Male': 1,
            'Female': 0,
            'Other': 2,
            'Yes': 1,
            'No': 0,
            "Don't know": 2,
            'Not sure': 2,
            'Never': 0,
            'Rarely': 1,
            'Sometimes': 2,
            'Often': 3
        })

        # Scaling
        input_scaled = scaler.transform(input_df)

        # Prediction
        prediction = model.predict(input_scaled)

        st.write("")

        if prediction[0] == 1:
            st.markdown(
                '<div class="result-danger">⚠️ Person may need mental health treatment.</div>',
                unsafe_allow_html=True
            )
        else:
            st.markdown(
                '<div class="result-success">✅ Person may not need treatment.</div>',
                unsafe_allow_html=True
            )

    st.markdown("</div>", unsafe_allow_html=True)

# ---------------- FOOTER ----------------
st.write("")
st.write("")

st.markdown("""
<div style='text-align:center; color:gray;'>
Made with ❤️ using Streamlit & Machine Learning
</div>
""", unsafe_allow_html=True)