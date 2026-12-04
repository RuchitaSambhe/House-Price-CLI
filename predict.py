import joblib
import numpy as np

# 1. Load the saved model and feature names
model = joblib.load("house_price_model.pkl")
feature_names = joblib.load("feature_names.pkl")

print("\nHOUSE PRICE PREDICTION TOOL")
print("---------------------------")
print("Enter the following house features:")

# 2. Get feature values from the user
features = []

for name in feature_names:
    while True:
        try:
            value = float(input(f"{name}: "))
            features.append(value)
            break
        except ValueError:
            print("Please enter a valid number.")

# 3. Convert input into the format expected by the model
input_data = np.array(features).reshape(1, -1)

# 4. Predict the house price
prediction = model.predict(input_data)[0]

# The California Housing dataset target is in units of $100,000
predicted_price = prediction * 100000

# 5. Display the result
print("\nPredicted house price: ${:,.2f}".format(predicted_price))
print("Note: This is an estimate from a machine learning model.")
