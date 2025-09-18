Wine Quality Prediction using Machine Learning
Project Overview

This project predicts wine quality (preferences) based on its physicochemical properties using supervised machine learning.
We use the UCI Wine Quality Dataset and build models that classify wines into quality levels.

The project includes:

Data exploration & preprocessing

Feature engineering & visualization

Model training & evaluation

A simple Streamlit web app to test predictions interactively

Dataset

We use the Wine Quality dataset from the UCI Machine Learning Repository:

winequality-red.csv (1599 samples)

winequality-white.csv (4898 samples)

Features include:

Fixed acidity

Volatile acidity

Citric acid

Residual sugar

Chlorides

Free sulfur dioxide

Total sulfur dioxide

Density

pH

Sulphates

Alcohol

Target variable: quality (scores between 0–10)

Methodology

Exploratory Data Analysis (EDA)

Checked missing values, feature distributions, and outliers

Correlation heatmaps, boxplots, histograms

Feature Engineering

Standardized features

Combined alcohol, sulphates, and volatile acidity insights

Model Building

Logistic Regression

Decision Tree

Random Forest

XGBoost (best performing)

Model Evaluation

Accuracy

F1-score

Confusion matrix

ROC curves

Feature importance plots

Results

Best accuracy: about 85 percent with XGBoost

Important features:

Alcohol (higher → better quality)

Sulphates (higher → better quality)

Volatile acidity (higher → lower quality)

Business Insights

Wines with higher alcohol and sulphates generally score better.

Volatile acidity negatively impacts quality → winemakers should minimize it.

These insights can help in quality control and production optimization.

How to Run the Project

Clone the Repository
git clone https://github.com/selastin-lab/wine-project.git

cd wine-project

Create Virtual Environment & Install Dependencies
python3 -m venv venv
source venv/bin/activate (Mac/Linux)
venv\Scripts\activate (Windows)

pip install -r requirements.txt

Train the Model
python src/train.py

Run the Streamlit App
streamlit run src/app.py

Project Structure

wine-project/
│── data/ # Dataset files
│── models/ # Trained models (ignored in GitHub)
│── plots/ # Visualizations
│── src/ # Source code
│ ├── train.py # Model training
│ ├── app.py # Streamlit web app
│ └── visualize.py # EDA & plotting
│── requirements.txt # Python dependencies
│── README.md # Project documentation

License

This project is open-source under the MIT License.

Developed by Selastin Chinnappar
