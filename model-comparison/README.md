# Machine Learning Model Comparison

This project compares multiple supervised machine learning models on the Breast Cancer Wisconsin dataset from Scikit-learn.

## Overview

The goal of this project is to train different classification models on the same dataset and compare their performance using common evaluation metrics.

This project demonstrates a slightly more structured machine learning workflow by separating data loading, model training, evaluation, and execution into different Python files.

## Models Compared

- Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier
- K-Nearest Neighbors

## Dataset

The project uses the built-in Breast Cancer Wisconsin dataset from Scikit-learn.

The dataset contains numeric diagnostic features and a binary target label representing whether a tumor is malignant or benign.

## Concepts Covered

- Loading a built-in dataset
- Splitting data into training and testing sets
- Feature scaling
- Training multiple ML models
- Evaluating classification performance
- Comparing models using accuracy, precision, recall, and F1-score

## Technologies Used

- Python
- Pandas
- Scikit-learn

## How to Run

```bash
pip install -r requirements.txt
python src/main.py