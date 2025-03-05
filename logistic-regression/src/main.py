import numpy as np
import pandas as pd

from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    roc_auc_score
)


def main():
    # Load built-in Breast Cancer Wisconsin dataset
    cancer = load_breast_cancer()

    X = pd.DataFrame(cancer.data, columns=cancer.feature_names)
    y = pd.Series(cancer.target, name="target")

    print("Dataset Shape:")
    print(X.shape)

    print("\nTarget Classes:")
    for class_index, class_name in enumerate(cancer.target_names):
        print(f"{class_index}: {class_name}")

    print("\nSample Features:")
    print(X.head())

    print("\nTarget Distribution:")
    print(y.value_counts())

    # Split data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Scale features because Logistic Regression benefits from normalized inputs
    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Train Logistic Regression model
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train_scaled, y_train)

    # Make predictions
    y_pred = model.predict(X_test_scaled)
    y_prob = model.predict_proba(X_test_scaled)[:, 1]

    # Evaluate model
    accuracy = accuracy_score(y_test, y_pred)
    auc_score = roc_auc_score(y_test, y_prob)
    matrix = confusion_matrix(y_test, y_pred)

    print("\nModel Evaluation:")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"ROC-AUC Score: {auc_score:.4f}")

    print("\nConfusion Matrix:")
    print(matrix)

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=cancer.target_names))

    # Show a few predictions
    results = pd.DataFrame({
        "Actual": y_test.values,
        "Predicted": y_pred,
        "Predicted Probability": np.round(y_prob, 4)
    })

    print("\nSample Predictions:")
    print(results.head(10))


if __name__ == "__main__":
    main()