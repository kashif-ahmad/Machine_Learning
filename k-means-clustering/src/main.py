import pandas as pd

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


def main():
    # Load the Iris dataset
    iris = load_iris()

    X = pd.DataFrame(iris.data, columns=iris.feature_names)
    y = pd.Series(iris.target, name="target")

    print("Dataset Shape:")
    print(X.shape)

    print("\nTarget Classes:")
    for class_index, class_name in enumerate(iris.target_names):
        print(f"{class_index}: {class_name}")

    print("\nSample Features:")
    print(X.head())

    print("\nTarget Distribution:")
    print(y.value_counts().sort_index())

    # Split data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Train Decision Tree Classifier
    model = DecisionTreeClassifier(
        max_depth=3,
        random_state=42
    )

    model.fit(X_train, y_train)

    # Make predictions
    y_pred = model.predict(X_test)

    # Evaluate model
    accuracy = accuracy_score(y_test, y_pred)
    matrix = confusion_matrix(y_test, y_pred)

    print("\nModel Evaluation:")
    print(f"Accuracy: {accuracy:.4f}")

    print("\nConfusion Matrix:")
    print(matrix)

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=iris.target_names))

    # Feature importance
    feature_importance = pd.DataFrame({
        "Feature": iris.feature_names,
        "Importance": model.feature_importances_
    }).sort_values(by="Importance", ascending=False)

    print("\nFeature Importance:")
    print(feature_importance)

    # Show sample predictions
    results = pd.DataFrame({
        "Actual": y_test.values,
        "Predicted": y_pred
    })

    results["Actual Label"] = results["Actual"].apply(lambda x: iris.target_names[x])
    results["Predicted Label"] = results["Predicted"].apply(lambda x: iris.target_names[x])

    print("\nSample Predictions:")
    print(results.head(10))


if __name__ == "__main__":
    main()