# Medical Diagnosis Prediction using Naive Bayes

A machine learning classification project that applies Bayesian probability to medical data to predict the likelihood of heart disease. This project demonstrates how "Naive" assumptions of feature independence can lead to fast and effective diagnostic tools.

## Overview

Naive Bayes is a supervised learning algorithm based on Bayes' Theorem. It is particularly valued in the medical field for its efficiency and ability to handle high-dimensional data. This project implements a diagnostic pipeline to classify patients into "Healthy" or "Heart Disease" categories based on clinical features like cholesterol, heart rate, and chest pain type.

## Dataset

- **Source:** Heart Disease Clinical Dataset (`28_heart.csv`).
- **Key attributes:**
  - `age`, `sex`: Demographic data.
  - `cp`: Chest pain type.
  - `trestbps`: Resting blood pressure.
  - `chol`: Serum cholesterol.
  - `thalach`: Maximum heart rate achieved.
  - `target`: Diagnostic result (1 = Disease, 0 = No Disease).

## Objectives

- Understand the mathematical foundation of **Bayes' Theorem**: $P(A|B) = \frac{P(B|A)P(A)}{P(B)}$.
- Explore why the model is called **"Naive"** (the assumption that features are independent).
- Preprocess medical data for classification.
- Implement **Gaussian Naive Bayes** for continuous numerical features.
- Compare performance against a **Decision Tree** model optimized via hyperparameter tuning.

## Methods and Analysis

The project follows a rigorous data science workflow:

- **The Probabilistic Approach**
  - Unlike deterministic models, Naive Bayes calculates the probability of a patient belonging to a class based on the evidence (features) provided.
  - It is highly effective for medical diagnosis and text classification (e.g., spam filtering).



- **Data Exploration**
  - Analyzing the distribution of features like `age` and `chol`.
  - Splitting the dataset into 80% Training and 20% Testing.

- **Model Comparison**
  - **Naive Bayes:** Provided a fast, baseline probabilistic classification.
  - **Optimized Decision Tree:** Implemented using specific criteria (`entropy`) and depth constraints to prevent overfitting.



- **Evaluation**
  - Using **Accuracy Score** to measure overall performance.
  - Generating a **Confusion Matrix** to ensure a balance between sensitivity (recall) and specificity, which is vital in healthcare.

## Tech Stack

- **Language:** Python 3
- **Libraries:**
  - `pandas` and `numpy`: Data manipulation.
  - `matplotlib` and `seaborn`: Visualizing health trends.
  - `scikit-learn`: Naive Bayes (`GaussianNB`), Decision Trees, and performance metrics.
- **Environment:** Jupyter / Google Colab

## How to Run

1. **Clone this repository:**
   ```bash
   git clone [https://github.com/](https://github.com/)<your-username>/medical-diagnosis-naive-bayes.git
   cd medical-diagnosis-naive-bayes

2. Ensure the dataset is present: Place 28_heart.csv in the root folder.

3. *Install dependencies:*
   pip install pandas numpy seaborn matplotlib scikit-learn

4. *Open the notebook:*
   jupyter notebook 28_Naive_Bayes_model_medicaldata.ipynb
