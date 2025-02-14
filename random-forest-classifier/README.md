# Random Forest Classifier

This project demonstrates multi-class classification using a Random Forest Classifier and the Wine dataset from Scikit-learn.

## Overview

The goal of this project is to classify wine samples into one of three wine classes based on chemical properties.

Random Forest is an ensemble learning algorithm that combines multiple decision trees to improve prediction performance and reduce overfitting compared to a single decision tree.

## Dataset

The project uses the built-in Wine dataset available in Scikit-learn.

The dataset includes numeric chemical features such as:

- Alcohol
- Malic acid
- Ash
- Magnesium
- Flavanoids
- Color intensity
- Proline

## Concepts Covered

- Loading a built-in Scikit-learn dataset
- Exploring features and target labels
- Splitting data into training and testing sets
- Training a Random Forest Classifier
- Making predictions
- Evaluating the model using:
  - Accuracy
  - Confusion Matrix
  - Classification Report
- Reviewing feature importance

## Technologies Used

- Python
- Pandas
- Scikit-learn

## How to Run

```bash
pip install -r requirements.txt
python src/main.py