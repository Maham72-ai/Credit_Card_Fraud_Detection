# ====================================================================
# FILE NAME: model.py (BACKEND - MODEL TRAINING & SAVING)
# ====================================================================
import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix

print("--- Step 1: Loading Dataset from 'Credit_Card_Fraud_Detection' folder ---")
# Loading the dataset into a pandas DataFrame
df = pd.read_csv('creditcard.csv')
print(f"Dataset Shape: {df.shape}")

print("\n--- Step 2: Preprocessing & Feature Scaling ---")
# Initializing StandardScaler to scale Time and Amount features
scaler = StandardScaler()
df['scaled_amount'] = scaler.fit_transform(df['Amount'].values.reshape(-1, 1))
df['scaled_time'] = scaler.fit_transform(df['Time'].values.reshape(-1, 1))

# Dropping the original unscaled Time and Amount columns
df.drop(['Time', 'Amount'], axis=1, inplace=True)

# Separating features (X) and target variable (y)
X = df.drop('Class', axis=1)
y = df['Class']

# Performing stratified splitting (80/20 ratio) to maintain class proportions
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("\n--- Step 3 & 4: Training Logistic Regression with Class Weights ---")
# Handling the 0.17% fraud class imbalance using class_weight='balanced' parameter
model = LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42)
model.fit(X_train, y_train)

# Evaluating the model on the test dataset
y_pred = model.predict(X_test)
print("\nModel Evaluation Results:")
print(classification_report(y_test, y_pred))

print("\n--- Step 5: Saving Model and Scaler for Frontend UI ---")
# Serializing and saving the trained model and scaler object using pickle
with open('fraud_model.pkl', 'wb') as model_file:
    pickle.dump(model, model_file)

with open('scaler.pkl', 'wb') as scaler_file:
    pickle.dump(scaler, scaler_file)

print("🎯 SUCCESS: 'fraud_model.pkl' and 'scaler.pkl' saved successfully!")