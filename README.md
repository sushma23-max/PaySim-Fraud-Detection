# PaySim Fraud Detection System

## Project Overview
This project uses Machine Learning to identify potentially fraudulent financial transactions. It uses the PaySim Synthetic Financial Transactions Dataset and a Random Forest classification model.

## Business Problem
Financial transaction fraud can cause financial losses. The objective is to identify suspicious transactions and distinguish fraudulent transactions from genuine transactions.

## Dataset
- Dataset: PaySim Synthetic Financial Transactions Dataset
- Source: Kaggle
- Total records: Approximately 6.36 million
- Target variable: `isFraud`
- Fraud detection is a highly imbalanced classification problem.

## Technologies Used
- Python
- Pandas and NumPy
- Scikit-learn
- Matplotlib and Seaborn
- Streamlit
- Joblib

## Project Workflow
1. Business understanding
2. Data loading and exploration
3. Exploratory Data Analysis (EDA)
4. Data preprocessing
5. Feature selection and feature engineering
6. Train-test splitting
7. Model training
8. Model evaluation
9. Threshold comparison
10. Model pipeline saving
11. Streamlit application development

## Machine Learning Models
- Logistic Regression
- Random Forest Classifier

Random Forest was selected for the Streamlit prediction application.

## Preliminary Model Results
Random Forest at a probability threshold of 0.8:

| Metric | Result |
|---|---:|
| Precision | 88.14% |
| Recall | 67.10% |
| F1 Score | 76.19% |

Note: These are preliminary threshold-comparison results measured on the test set used during threshold selection. They are not an independent final test evaluation.

## Streamlit Application Features
- Home page
- Financial transaction prediction
- Model insights
- About project

## Project Files
- `main.py` – Model development and evaluation
- `app.py` – Streamlit application
- `requirements.txt` – Project dependencies
- `fraud_detection_pipeline.pkl` – Saved machine learning pipeline
- `dataset/` – Dataset folder

## How to Run the Project

Install the dependencies:

```bash
pip install -r requirements.txt
```

Run the Streamlit application:

```bash
streamlit run app.py
```

## Disclaimer
The project uses synthetic transaction data for educational and demonstration purposes. It is not a production-ready financial fraud detection system.
