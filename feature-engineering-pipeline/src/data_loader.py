import pandas as pd

from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split


def load_and_split_data():
    titanic = fetch_openml("titanic", version=1, as_frame=True)

    data = titanic.frame

    selected_features = [
        "pclass",
        "sex",
        "age",
        "sibsp",
        "parch",
        "fare",
        "embarked"
    ]

    X = data[selected_features]
    y = data["survived"]

    print("Dataset Shape:")
    print(data.shape)

    print("\nSelected Features:")
    print(selected_features)

    print("\nTarget Distribution:")
    print(y.value_counts())

    return train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )