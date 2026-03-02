import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pickle

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

# Load the dataset
df = pd.read_csv("fraud_dataset.csv")
print(df.head())
print(df.info())

# Fill missing timestamp
df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
df['timestamp'] = df['timestamp'].fillna(df['timestamp'].mode()[0])

# Fill missing amount
df['timestamp'] = df['timestamp'].fillna(df['timestamp'].mode()[0])
df['amount'] = df['amount'].fillna(df['amount'].median())
df['device_id'] = df['device_id'].fillna("Unknown")
df['location'] = df['location'].fillna("Unknown")
print(df.head())

# Extract Time Features
df['hour'] = df['timestamp'].dt.hour
df['day'] = df['timestamp'].dt.day
df['month'] = df['timestamp'].dt.month

# High Amount Flag
df['high_amount_flag'] = np.where(df['amount'] > 10000, 1, 0)
# 1 = Fraud 0 = Legitimate

# Transaction Count per Customer
txn_count = df.groupby('customer_id')['transaction_id'].count()
df['customer_txn_count'] = df['customer_id'].map(txn_count)

# Exploratory Data Analysis (EDA)
# Fraud Distribution
sns.countplot(x='is_fraud', data=df)
plt.title("Fraud vs Non-Fraud")
plt.show()

# Amount Distribution
sns.boxplot(x='is_fraud', y='amount', data=df)
plt.show()

# Correlation Heatmap
plt.figure(figsize=(10,6))
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap="coolwarm")
plt.show()

# Encode Categorical Variables
le = LabelEncoder()
df['merchant_category'] = le.fit_transform(df['merchant_category'])
df['location'] = le.fit_transform(df['location'])
df['device_id'] = le.fit_transform(df['device_id'])
df['customer_id'] = le.fit_transform(df['customer_id'])

# Prepare Data for ML
X = df.drop(['transaction_id', 'timestamp', 'is_fraud'], axis=1)
y = df['is_fraud']

# Train Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

# Scaling
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Model Building – Random Forest (Advanced)
model = RandomForestClassifier(
    n_estimators=300,
    max_depth=10,
    random_state=42,
    class_weight='balanced'
)
model.fit(X_train, y_train)

# Model Evaluation
y_pred = model.predict(X_test)

print(classification_report(y_test, y_pred))
print("ROC-AUC:", roc_auc_score(y_test, y_pred))

cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d')
plt.title("Confusion Matrix")
plt.show()

# Feature Importance
importance = pd.Series(model.feature_importances_, index=X.columns)
importance.sort_values(ascending=False).plot(kind='bar')
plt.title("Feature Importance")
plt.show()

# Threshold Tuning
y_prob = model.predict_proba(X_test)[:,1]
custom_pred = (y_prob > 0.35).astype(int)

print(classification_report(y_test, custom_pred))

# Save model
with open("fraud_model.pkl", "wb") as file:
    pickle.dump(model, file)

print("Model saved as fraud_model.pkl")