from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV


def train_with_grid_search(X_train, y_train):
    model = RandomForestClassifier(random_state=42)

    parameter_grid = {
        "n_estimators": [50, 100, 150],
        "max_depth": [3, 5, None],
        "min_samples_split": [2, 5],
        "min_samples_leaf": [1, 2]
    }

    grid_search = GridSearchCV(
        estimator=model,
        param_grid=parameter_grid,
        cv=5,
        scoring="accuracy",
        n_jobs=-1
    )

    grid_search.fit(X_train, y_train)

    return grid_search