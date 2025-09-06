import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns

# Load the model
with open('salary_model.pkl', 'rb') as file:
    model = pickle.load(file)

# Load dataset
data = pd.read_csv('data.csv')

# Sidebar navigation
st.sidebar.title("📌 Navigation")
page = st.sidebar.radio("Go to", ["📊 Data Analytics", "💼 Salary Prediction"])

# ---------------- DATA ANALYTICS ----------------
if page == "📊 Data Analytics":
    st.title("📊 Employee Salary Data Analytics")
    
    # Show dataset
    st.subheader("Dataset Preview")
    st.dataframe(data)

    # Summary stats
    st.subheader("Summary Statistics")
    st.write(data.describe())

    # Simple scatter plots
    st.subheader("Experience vs Salary")
    st.line_chart(data[['experience', 'salary']].set_index('experience'))

    st.subheader("Test Score vs Salary")
    st.line_chart(data[['test_score', 'salary']].set_index('test_score'))

    st.subheader("Interview Score vs Salary")
    st.line_chart(data[['interview_score', 'salary']].set_index('interview_score'))

    # Simple correlation (no heatmap)
    st.subheader("Feature Correlation")
    st.write(data.corr())

# ---------------- SALARY PREDICTION ----------------
elif page == "💼 Salary Prediction":
    st.title("💼 Employee Salary Prediction using ML")
    st.image("https://img.freepik.com/free-vector/employees-analyzing-bar-graph-laptop-screen_74855-5285.jpg", width=600)

    # Input fields
    experience = st.slider("Years of Experience", 0, 20, 1)
    test_score = st.slider("Test Score (out of 100)", 0, 100, 50)
    interview_score = st.slider("Interview Score (out of 10)", 0, 10, 5)

    # Predict Button
    if st.button("Predict Salary"):
        features = np.array([[experience, test_score, interview_score]])
        prediction = model.predict(features)[0]
        st.success(f"Estimated Salary: ₹ {round(prediction):,}")
