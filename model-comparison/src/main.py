from data_loader import load_and_prepare_data
from model_trainer import get_models, train_models
from evaluator import evaluate_models


def main():
    X_train, X_test, y_train, y_test, target_names = load_and_prepare_data()

    print("Target Classes:")
    for index, name in enumerate(target_names):
        print(f"{index}: {name}")

    models = get_models()
    trained_models = train_models(models, X_train, y_train)

    results = evaluate_models(trained_models, X_test, y_test)

    print("\nModel Comparison Results:")
    print(results.to_string(index=False))


if __name__ == "__main__":
    main()