# Feature Engineering Pipeline

This project demonstrates how to build a machine learning preprocessing and training pipeline using Scikit-learn.

## Overview

The goal of this project is to show how raw tabular data can be prepared for machine learning using a reusable feature engineering pipeline.

The project uses numeric and categorical features, handles missing values, applies feature scaling and one-hot encoding, and trains a classification model using a single Scikit-learn Pipeline.

## Dataset

The project uses the Titanic dataset from OpenML.

The dataset contains passenger information such as age, fare, sex, passenger class, and embarkation location. The target variable indicates whether the passenger survived.

## Concepts Covered

- Loading a real-world tabular dataset
- Selecting numeric and categorical features
- Handling missing values
- Scaling numeric features
- Encoding categorical features
- Building a ColumnTransformer
- Creating a Scikit-learn Pipeline
- Training a classification model
- Evaluating model performance

## Model Used

- Logistic Regression

## Technologies Used

- Python
- Pandas
- Scikit-learn

## How to Run

```bash
pip install -r requirements.txt
python src/main.py