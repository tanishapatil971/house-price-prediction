import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# Load Dataset

df = pd.read_csv("data/train.csv")

# Features and Target
X = df[["GrLivArea", "BedroomAbvGr", "FullBath"]]
y = df["SalePrice"]


# Split Dataset

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)


# Train Linear Regression Model

model = LinearRegression()
model.fit(X_train, y_train)


# Make Predictions

y_pred = model.predict(X_test)


# Evaluate Model

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("\n===== MODEL PERFORMANCE =====")
print(f"MAE       : {mae:.2f}")
print(f"MSE       : {mse:.2f}")
print(f"RMSE      : {rmse:.2f}")
print(f"R² Score  : {r2:.4f}")


# Feature Coefficients

print("\n===== FEATURE COEFFICIENTS =====")

coefficients = pd.DataFrame({
    "Feature": X.columns,
    "Coefficient": model.coef_
})

print(coefficients)


# Custom House Price Prediction

sqft = 2000
bedrooms = 3
bathrooms = 2

custom_prediction = model.predict(
    [[sqft, bedrooms, bathrooms]]
)

print("\n===== CUSTOM HOUSE PREDICTION =====")
print(f"Square Footage : {sqft}")
print(f"Bedrooms       : {bedrooms}")
print(f"Bathrooms      : {bathrooms}")
print(f"Predicted Price: ${custom_prediction[0]:,.2f}")


# Actual vs Predicted Plot

plt.figure(figsize=(8, 6))
plt.scatter(y_test, y_pred)

plt.xlabel("Actual House Prices")
plt.ylabel("Predicted House Prices")
plt.title("Actual vs Predicted House Prices")

plt.savefig("actual_vs_predicted.png")
plt.show()

print("\nGraph saved as 'actual_vs_predicted.png'")


# Sample Predictions

results = pd.DataFrame({
    "Actual Price": y_test.values,
    "Predicted Price": y_pred
})

print("\n===== SAMPLE PREDICTIONS =====")
print(results.head(10))