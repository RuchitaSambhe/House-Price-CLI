from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
import joblib

# 1. Load the California Housing dataset
print("Loading housing dataset...")
data = fetch_california_housing()

X = data.data
y = data.target

# 2. Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 3. Train the model
model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

print("Training the model...")
model.fit(X_train, y_train)

# 4. Evaluate the model
predictions = model.predict(X_test)

print("\nModel Evaluation")
print("Mean Absolute Error:", round(mean_absolute_error(y_test, predictions), 3))
print("R2 Score:", round(r2_score(y_test, predictions), 3))

# 5. Save the trained model
joblib.dump(model, "house_price_model.pkl")

# Save feature names and order
joblib.dump(data.feature_names, "feature_names.pkl")

print("\nModel saved successfully!")
print("Files created: house_price_model.pkl and feature_names.pkl")
