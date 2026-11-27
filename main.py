import pandas as pd
from sklearn.ensemble import RandomForestClassifier

# Load dataset
df = pd.read_csv("dataset/PS_20174392719_1491204439457_log.csv")

# Display first 5 rows
print(df.head())

#check rows and columns
print(df.shape)

#Display column names
print(df.columns)

#check missing values
print(df.isnull().sum())

#check duplicare records
print("duplicate rows:",df.duplicated().sum())

#check fraud distribution
print(df['isFraud'].value_counts())

#check data types
print(df.dtypes)

#Statistical summary
print(df.describe())

#check transaction types
print(df['type'].value_counts())

#fraud by transaction type
print(df.groupby('type')['isFraud'].sum())

#fraud percentage by transaction type
fraud_rate = df.groupby('type')['isFraud'].mean()*100
print(fraud_rate)

#Average transaction amount for fraud and non-fraud
print(df.groupby('isFraud')['amount'].mean())

#Analyze fraud based on old and new balance
print(df.groupby('isFraud')[['oldbalanceOrg','newbalanceOrig']].mean())

# Calculate sender balance difference
df['balance_change'] = df['oldbalanceOrg'] - df['newbalanceOrig']

# Compare balance change for fraud and non-fraud
print(df.groupby('isFraud')['balance_change'].mean())

# calculate fraud and genuine transaction percentages

fraud_percentage = df['isFraud'].value_counts(normalize=True) * 100

print("Transaction percentages:")
print(fraud_percentage)

# visualization: fraud by transaction type

import matplotlib.pyplot as plt
import seaborn as sns
fraud_by_type = df.groupby('type')['isFraud'].sum()

plt.figure(figsize=(8, 5))
sns.barplot(x=fraud_by_type.index, y=fraud_by_type.values)

plt.title('Fraud Transactions by Type')
plt.xlabel('Transaction Type')
plt.ylabel('Number of Fraud Transactions')

plt.show()

# average transaction amount by fraud status

avg_amount = df.groupby('isFraud')['amount'].mean()

print("Average transaction amount:")
print(avg_amount)

# sender balance analysis by fraud status

balance_analysis = df.groupby('isFraud')[
    ['oldbalanceOrg', 'newbalanceOrig']
].mean()

print("Sender balance analysis:")
print(balance_analysis)

# feature engineering: sender balance change

df['balance_change'] = df['oldbalanceOrg'] - df['newbalanceOrig']

print("Balance change by fraud status:")
print(df.groupby('isFraud')['balance_change'].mean())

# sample data for visualization

sample_df = df.sample(n=50000, random_state=42)

print(sample_df.shape)

# visualization: transaction amount distribution

plt.figure(figsize=(8, 5))

sns.histplot(
    data=sample_df,
    x='amount',
    hue='isFraud',
    bins=50
)

plt.title('Transaction Amount Distribution')
plt.xlabel('Transaction Amount')
plt.ylabel('Frequency')

plt.show()

# visualization: transaction amount using log scale

plt.figure(figsize=(8, 5))

sns.histplot(
    data=sample_df,
    x='amount',
    hue='isFraud',
    bins=50,
    log_scale=True
)

plt.title('Transaction Amount Distribution (Log Scale)')
plt.xlabel('Transaction Amount (Log Scale)')
plt.ylabel('Frequency')

plt.show()

genuine_df = sample_df[sample_df['isFraud'] == 0]
fraud_df = sample_df[sample_df['isFraud'] == 1]

print("Genuine transactions:", len(genuine_df))
print("Fraud transactions:", len(fraud_df))

print("Average genuine transaction amount:")
print(genuine_df['amount'].mean())

print("Average fraud transaction amount:")
print(fraud_df['amount'].mean())

plt.figure(figsize=(8, 5))

sns.boxplot(
    x='isFraud',
    y='amount',
    data=sample_df
)

plt.title('Transaction Amount by Fraud Status')
plt.xlabel('Fraud Status (0 = Genuine, 1 = Fraud)')
plt.ylabel('Transaction Amount')

plt.show()

plt.figure(figsize=(8, 5))

sns.countplot(
    x='type',
    hue='isFraud',
    data=sample_df
)

plt.title('Transaction Type vs Fraud Status')
plt.xlabel('Transaction Type')
plt.ylabel('Number of Transactions')

plt.show()

plt.figure(figsize=(8, 5))

sns.boxplot(
    x='isFraud',
    y='balance_change',
    data=sample_df
)

plt.title('Sender Balance Change by Fraud Status')
plt.xlabel('Fraud Status (0 = Genuine, 1 = Fraud)')
plt.ylabel('Balance Change')

plt.show()

# destination balance analysis

destination_analysis = df.groupby('isFraud')[
    ['oldbalanceDest', 'newbalanceDest']
].mean()

print("Destination balance analysis:")
print(destination_analysis)

# average transaction amount by transaction type

avg_amount_by_type = df.groupby('type')['amount'].mean()

print("Average transaction amount by type:")
print(avg_amount_by_type)

# correlation analysis

df['balance_change'] = df['oldbalanceOrg'] - df['newbalanceOrig']

#correlation analysis
numeric_df = df.select_dtypes(include=['int64', 'float64'])

correlation = numeric_df.corr()

print("Correlation analysis:")
print(correlation['isFraud'].sort_values(ascending=False))

# separate features and target

# Feature selection
X = df.drop(columns=[
    'isFraud',
    'nameOrig',
    'nameDest',
    'isFlaggedFraud'
])

# Target variable
y = df['isFraud']

print("Features shape:", X.shape)
print("Target shape:", y.shape)
print("Selected features:", X.columns.tolist())

# ==================================================
# STEP 4: DATA PREPROCESSING
# ==================================================

# Importing preprocessing libraries
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline

# --------------------------------------------------
# 4.1 IDENTIFY NUMERICAL AND CATEGORICAL FEATURES
# --------------------------------------------------

# Identify numerical columns
numerical_features = X.select_dtypes(
    include=['int64', 'float64']
).columns.tolist()

# Identify categorical columns
categorical_features = X.select_dtypes(
    include=['str']
).columns.tolist()

# Display feature types
print("Numerical Features:", numerical_features)
print("Categorical Features:", categorical_features)

# --------------------------------------------------
# 4.2 CREATE PREPROCESSING TRANSFORMER
# --------------------------------------------------

# Numerical data scaling
numerical_transformer = StandardScaler()

# Categorical data encoding
categorical_transformer = OneHotEncoder(
    handle_unknown='ignore'
)

# Combine both transformations
preprocessor = ColumnTransformer(
    transformers=[
        ('num', numerical_transformer, numerical_features),
        ('cat', categorical_transformer, categorical_features)
    ]
)

print("Preprocessing transformer created successfully!")


# 4.3 SPLIT DATA INTO TRAINING AND TESTING SETS

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    train_size=480_000,
    test_size=120_000,
    random_state=42,
    stratify=y
)

# Display dataset shapes
print("Training features shape:", X_train.shape)
print("Testing features shape:", X_test.shape)
print("Training target shape:", y_train.shape)
print("Testing target shape:", y_test.shape)


# --------------------------------------------------
# 4.4 APPLY PREPROCESSING TRANSFORMATIONS
# --------------------------------------------------

# Fit and transform training data
X_train_processed = preprocessor.fit_transform(X_train)

# Transform testing data
X_test_processed = preprocessor.transform(X_test)

# Display processed data shapes
print("Processed training data shape:", X_train_processed.shape)
print("Processed testing data shape:", X_test_processed.shape)

print("Preprocessing applied successfully!")

# --------------------------------------------------
# 5.2 CREATE LOGISTIC REGRESSION MODEL
# --------------------------------------------------

from sklearn.linear_model import LogisticRegression
logistic_model = LogisticRegression(
    class_weight='balanced',
    max_iter=1000,
    random_state=42
)

print("Logistic Regression model created successfully!")


# 5.3 TRAIN THE LOGISTIC REGRESSION MODEL

logistic_model.fit(X_train_processed, y_train)

print("Logistic Regression model trained successfully!")
# 5.4 TRAIN RANDOM FOREST MODEL

random_forest_model = RandomForestClassifier(
    n_estimators=50,
    max_depth=12,
    class_weight="balanced_subsample",
    random_state=42,
    n_jobs=-1
)

random_forest_model.fit(X_train_processed, y_train)

print("Random Forest model trained successfully!")


# 5.4 GENERATE PREDICTIONS

y_pred = logistic_model.predict(X_test_processed)

print("Predictions generated successfully!")
print("First 10 predictions:", y_pred[:10])

# Generate Random Forest predictions
y_pred_rf = random_forest_model.predict(X_test_processed)

print("Random Forest predictions generated successfully!")
print("First 10 Random Forest predictions:", y_pred_rf[:10])
# 5.5 EVALUATE THE MODEL

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report

print("Accuracy:", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred, zero_division=0))
print("Recall:", recall_score(y_test, y_pred, zero_division=0))
print("F1 Score:", f1_score(y_test, y_pred, zero_division=0))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=0))

from sklearn.metrics import precision_recall_curve
# 5.6 EVALUATE RANDOM FOREST MODEL

print("\nRandom Forest Model Evaluation")

print("Accuracy:", accuracy_score(y_test, y_pred_rf))
print("Precision:", precision_score(y_test, y_pred_rf, zero_division=0))
print("Recall:", recall_score(y_test, y_pred_rf, zero_division=0))
print("F1 Score:", f1_score(y_test, y_pred_rf, zero_division=0))

print("\nRandom Forest Confusion Matrix:")
print(confusion_matrix(y_test, y_pred_rf))

print("\nRandom Forest Classification Report:")
print(classification_report(y_test, y_pred_rf, zero_division=0))
# --------------------------------------------------
# 5.6 THRESHOLD TUNING
# --------------------------------------------------

# Get fraud probabilities
y_prob = random_forest_model.predict_proba(X_test_processed)[:, 1]

# Set a new threshold
threshold = 0.3

# Generate predictions using the new threshold
y_pred_tuned = (y_prob >= threshold).astype(int)

print("Threshold:", threshold)
print("Tuned predictions generated successfully!")

from sklearn.metrics import classification_report, confusion_matrix

print("\nTuned Confusion Matrix:")
print(confusion_matrix(y_test, y_pred_tuned))

print("\nTuned Classification Report:")
print(classification_report(y_test, y_pred_tuned, zero_division=0))

# 5.7 COMPARE DIFFERENT CLASSIFICATION THRESHOLDS
from sklearn.metrics import precision_score, recall_score, f1_score

for t in [0.5, 0.6, 0.7,0.8,0.9]:
    predictions = (y_prob >= t).astype(int)

    print(f"\nThreshold: {t}")
    print("Precision:", precision_score(y_test, predictions, zero_division=0))
    print("Recall:", recall_score(y_test, predictions, zero_division=0))
    print("F1 Score:", f1_score(y_test, predictions, zero_division=0))
    # 5.8 CREATE AND SAVE COMPLETE ML PIPELINE
    import joblib

# Combine preprocessing and trained model
final_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', random_forest_model)
])

# Save the pipeline
joblib.dump(final_pipeline, 'fraud_detection_pipeline.pkl')

print("Complete ML pipeline saved successfully!")