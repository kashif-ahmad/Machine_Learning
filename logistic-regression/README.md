# Logistic Regression

This project demonstrates binary classification using Logistic Regression and the Breast Cancer Wisconsin dataset from Scikit-learn.

## Overview

The goal of this project is to classify whether a tumor is malignant or benign based on numeric diagnostic features.

This is a supervised machine learning classification problem where the model learns from labeled data and predicts one of two possible classes.

## Dataset

The project uses the built-in Breast Cancer Wisconsin dataset available in Scikit-learn.

The dataset includes numeric features computed from digitized images of breast mass samples, such as radius, texture, perimeter, area, smoothness, and other measurements.

## Concepts Covered

- Loading a built-in Scikit-learn dataset
- Exploring features and target labels
- Splitting data into training and testing sets
- Applying feature scaling
- Training a Logistic Regression model
- Making class predictions
- Evaluating the model using:
  - Accuracy
  - Confusion Matrix
  - Precision
  - Recall
  - F1-score
  - ROC-AUC score

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn

## How to Run

```bash
pip install -r requirements.txt
python src/main.py