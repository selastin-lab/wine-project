# src/train.py

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib
import os

# Load dataset with correct separator
DATA_PATH = os.path.join(os.path.dirname(__file__), '../data/winequality-red.csv')
df = pd.read_csv(DATA_PATH, sep=';')  # <- fix here

# Automatically detect target column (assume last column)
target_column = df.columns[-1]
print(f"Detected target column: {target_column}")

# Features and target
X = df.drop(target_column, axis=1)
y = df[target_column]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
print(f"Test Accuracy: {accuracy_score(y_test, y_pred):.4f}")
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# Save model
MODEL_PATH = os.path.join(os.path.dirname(__file__), '../models/wine_model.pkl')
os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
joblib.dump(model, MODEL_PATH)
print(f"Model saved to {MODEL_PATH}")

