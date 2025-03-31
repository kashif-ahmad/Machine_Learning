import pandas as pd

from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


def evaluate_model(best_model, X_test, y_test, target_names):
    y_pred = best_model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    matrix = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred, target_names=target_names)

    print("\nFinal Model Evaluation:")
    print(f"Accuracy: {accuracy:.4f}")

    print("\nConfusion Matrix:")
    print(matrix)

    print("\nClassification Report:")
    print(report)

    results = pd.DataFrame({
        "Actual": y_test.values,
        "Predicted": y_pred
    })

    results["Actual Label"] = results["Actual"].apply(lambda x: target_names[x])
    results["Predicted Label"] = results["Predicted"].apply(lambda x: target_names[x])

    print("\nSample Predictions:")
    print(results.head(10))