import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def main():
    # Create a simple synthetic dataset
    np.random.seed(42)

    experience_years = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10]).reshape(-1, 1)
    salary = np.array([35000, 38000, 42000, 47000, 52000, 58000, 63000, 69000, 74000, 80000])

    data = pd.DataFrame({
        "experience_years": experience_years.flatten(),
        "salary": salary
    })

    print("Sample Data:")
    print(data)

    X = data[["experience_years"]]
    y = data["salary"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = LinearRegression()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)

    print("\nModel Results:")
    print(f"Coefficient: {model.coef_[0]:.2f}")
    print(f"Intercept: {model.intercept_:.2f}")

    print("\nEvaluation Metrics:")
    print(f"MAE: {mae:.2f}")
    print(f"MSE: {mse:.2f}")
    print(f"RMSE: {rmse:.2f}")
    print(f"R² Score: {r2:.2f}")

    plt.scatter(X, y, label="Actual Data")
    plt.plot(X, model.predict(X), label="Regression Line")
    plt.xlabel("Years of Experience")
    plt.ylabel("Salary")
    plt.title("Linear Regression Example")
    plt.legend()
    plt.show()


if __name__ == "__main__":
    main()