import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import joblib

# Load dataset
data = pd.read_csv("data/student_data.csv")

# Features and Target
X = data[["Hours"]]
y = data["Score"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Predict
predictions = model.predict(X_test)

# Evaluate
mse = mean_squared_error(y_test, predictions)
r2 = r2_score(y_test, predictions)

print("Model Performance")
print("-----------------")
print("Mean Squared Error:", mse)
print("R2 Score:", r2)

# Save model
joblib.dump(model, "models/linear_regression_model.pkl")

# Plot
plt.scatter(X_test, y_test, color="blue", label="Actual")
plt.plot(X_test, predictions, color="red", linewidth=2, label="Prediction")
plt.xlabel("Study Hours")
plt.ylabel("Score")
plt.title("Linear Regression Prediction")
plt.legend()
plt.grid(True)
plt.savefig("prediction_result.png")
plt.show()