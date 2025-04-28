from data_loader import load_and_split_data
from evaluator import evaluate_model
from pipeline_builder import build_pipeline


def main():
    X_train, X_test, y_train, y_test = load_and_split_data()

    pipeline = build_pipeline()

    print("\nTraining pipeline...")
    pipeline.fit(X_train, y_train)

    evaluate_model(pipeline, X_test, y_test)


if __name__ == "__main__":
    main()