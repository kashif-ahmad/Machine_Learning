import pandas as pd

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


def evaluate_models(trained_models, X_test, y_test):
    results = []

    for model_name, model in trained_models.items():
        y_pred = model.predict(X_test)

        results.append({
            "Model": model_name,
            "Accuracy": accuracy_score(y_test, y_pred),
            "Precision": precision_score(y_test, y_pred),
            "Recall": recall_score(y_test, y_pred),
            "F1 Score": f1_score(y_test, y_pred)
        })

    return pd.DataFrame(results).sort_values(by="F1 Score", ascending=False)