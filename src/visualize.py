# src/visualize.py
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import joblib
from sklearn.ensemble import RandomForestClassifier
import os

DATA_PATH = os.path.join(os.path.dirname(__file__), '../data/winequality-red.csv')
df = pd.read_csv(DATA_PATH, sep=';')

# 1. Correlation Heatmap
plt.figure(figsize=(12,10))
sns.heatmap(df.corr(), annot=True, cmap='coolwarm', fmt=".2f")
plt.title("Feature Correlation Heatmap")
plt.show()

# 2. Histograms
df.hist(figsize=(12,10), bins=20)
plt.suptitle("Feature Distributions")
plt.show()

# 3. Boxplots
for feature in df.columns[:-1]:
    plt.figure(figsize=(8,5))
    sns.boxplot(x='quality', y=feature, data=df)
    plt.title(f"{feature} vs Wine Quality")
    plt.show()

# 4. Feature Importance
X = df.drop('quality', axis=1)
y = df['quality']

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X, y)

importances = model.feature_importances_
plt.figure(figsize=(10,6))
sns.barplot(x=importances, y=X.columns)
plt.title("Feature Importance")
plt.xlabel("Importance")
plt.show()
