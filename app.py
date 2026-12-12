
import streamlit as st
import pandas as pd
import joblib

# Load trained model and scaler
kmeans = joblib.load("customer_segmentation_model.pkl")
scaler = joblib.load("customer_segmentation_scaler.pkl")

# Page configuration
st.set_page_config(
    page_title="Customer Segmentation App by Ototechnologies",
    page_icon="🛍️",
    layout="centered"
)

st.title("🛍️ Customer Segmentation App By OTOTECHNOLOGIES("CEO.Tochukwu Onyejekwulum"))
st.write("Identify customer groups using K-Means clustering.")

# Customer inputs
income = st.number_input(
    "Annual Income (k$)",
    min_value=0.0,
    max_value=200.0,
    value=50.0
)

spending = st.slider(
    "Spending Score",
    min_value=1,
    max_value=100,
    value=50
)

if st.button("Predict Customer Segment"):

    customer = pd.DataFrame({
        "Annual Income (k$)": [income],
        "Spending Score (1-100)": [spending]
    })

    customer_scaled = scaler.transform(customer)
    prediction = kmeans.predict(customer_scaled)

    cluster = int(prediction[0])

    descriptions = {
        0: "Younger customers with lower income and higher spending scores.",
        1: "Older customers with higher income and very low spending scores.",
        2: "Customers with moderate income and moderate spending scores."
    }

    st.success(f"Predicted Customer Segment: Cluster {cluster}")
    st.write(descriptions[cluster])
