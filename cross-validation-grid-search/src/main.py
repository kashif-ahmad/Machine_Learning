from data_loader import load_and_prepare_data
from trainer import train_with_grid_search
from evaluator import evaluate_model


def main():
    X_train, X_test, y_train, y_test, target_names = load_and_prepare_data()

    print("Training Random Forest with GridSearchCV...")

    grid_search = train_with_grid_search(X_train, y_train)

    print("\nBest Parameters:")
    print(grid_search.best_params_)

    print("\nBest Cross-Validation Score:")
    print(f"{grid_search.best_score_:.4f}")

    best_model = grid_search.best_estimator_

    evaluate_model(best_model, X_test, y_test, target_names)


if __name__ == "__main__":
    main()