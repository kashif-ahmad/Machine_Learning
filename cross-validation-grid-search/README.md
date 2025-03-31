# Cross-Validation and Grid Search

This project demonstrates model tuning using cross-validation and GridSearchCV.

## Overview

The goal of this project is to train a machine learning model, tune its hyperparameters, and evaluate the best model using a structured workflow.

Instead of training a model with fixed settings, this project uses GridSearchCV to test multiple hyperparameter combinations and select the best-performing model based on cross-validation.

## Dataset

The project uses the built-in Wine dataset from Scikit-learn.

The dataset contains chemical measurements of wine samples and a target label representing one of three wine classes.

## Concepts Covered

- Loading a built-in dataset
- Splitting data into training and testing sets
- Feature scaling
- Cross-validation
- Hyperparameter tuning
- GridSearchCV
- Best model selection
- Final model evaluation

## Model Used

- Random Forest Classifier

## Technologies Used

- Python
- Pandas
- Scikit-learn

## How to Run

```bash
pip install -r requirements.txt
python src/main.py