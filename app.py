
import streamlit as st
import pandas as pd
import joblib

# Load trained ML pipeline
model = joblib.load("fraud_detection_pipeline.pkl")

# Page configuration
st.set_page_config(
    page_title="Fraud Detection System",
    page_icon="💳",
    layout="wide"
)

page = st.sidebar.radio(
    "Navigation",
    ["Home", "Prediction", "Model Insights", "About"]
)
if page == "Home":
    st.title("Welcome to Fraud Detection System")
    st.write("This application predicts whether a financial transaction is fraudulent.")

elif page == "Prediction":
    st.title("Financial Transaction Fraud Detection")
    st.write("Enter transaction details...")
    st.subheader("Transaction Details")

    with st.form("fraud_form"):
            step = st.number_input("Transaction Step", min_value=1, value=100)
            
            transaction_type = st.selectbox(
                "Transaction Type",
                ["CASH_OUT", "TRANSFER", "PAYMENT", "CASH_IN", "DEBIT"]
            )
            
            amount = st.number_input("Transaction Amount", min_value=0.0)
            oldbalanceOrg = st.number_input("Old Sender Balance", min_value=0.0)
            newbalanceOrig = st.number_input("New Sender Balance", min_value=0.0)
            oldbalanceDest = st.number_input("Old Receiver Balance", min_value=0.0)
            newbalanceDest = st.number_input("New Receiver Balance", min_value=0.0)

            submitted = st.form_submit_button("Predict Transaction")

    if submitted:
        balance_change = oldbalanceOrg - newbalanceOrig

        input_data = pd.DataFrame([{
                "step": step,
                "type": transaction_type,
                "amount": amount,
                "oldbalanceOrg": oldbalanceOrg,
                "newbalanceOrig": newbalanceOrig,
                "oldbalanceDest": oldbalanceDest,
                "newbalanceDest": newbalanceDest,
                "balance_change": balance_change
            }])

        probability = model.predict_proba(input_data)[0][1]
        prediction = 1 if probability >= 0.8 else 0

        if prediction == 1:
                st.error("⚠️ Fraudulent Transaction Detected!")
        else:
                st.success("✅ Genuine Transaction")

elif page == "Model Insights":
    st.title("Model Insights")
    st.write("Fraud Detection Model Performance")

    st.subheader("Model Evaluation")
    st.subheader("Random Forest Performance")

    col1, col2, col3 = st.columns(3)

    col1.metric("Precision", "88.14%")
    col2.metric("Recall", "67.10%")
    col3.metric("F1 Score", "76.19%")

    st.subheader("Threshold Configuration")
    st.info("Selected threshold: 0.8")

    st.write("The model uses a probability threshold of 0.8 to classify suspicious transactions.")

    st.subheader("Model Interpretation")
    st.write("""
    - Precision: 88.14% of predicted fraud alerts were correct.
    - Recall: The model detected 67.10% of actual fraud cases.
    - F1 Score: 76.19%, balancing precision and recall.
    """)              


elif page == "About":
    st.title("About This Project")

    st.write("""
    This project detects fraudulent financial transactions
    using Machine Learning.

    Dataset: PaySim Synthetic Financial Transactions Dataset.

    Objective: To identify suspicious transactions and
    distinguish fraudulent transactions from genuine ones.
    """)

    st.subheader("Project Goal")
    st.info("Build a machine learning system for financial fraud detection.")
