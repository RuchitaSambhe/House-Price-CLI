# House Price Prediction CLI

## Project Overview
This project is a command-line tool that predicts house prices using a saved machine learning model. The user enters housing features, and the tool returns an estimated price.

The model is trained using the California Housing dataset from Scikit-learn.

## Objectives
- Train a house price prediction model.
- Save the trained model for later use.
- Load the saved model in a separate Python script.
- Accept numeric housing features through the command line.
- Predict and display an estimated house price.

## Technologies Used
- Python
- Scikit-learn
- NumPy
- Joblib

## Project Structure

```text
House-Price-CLI/
├── train_model.py
├── predict.py
├── house_price_model.pkl
└── feature_names.pkl
```

## Installation

Install the required libraries:

```bash
pip install pandas scikit-learn joblib
```

## How to Run

### 1. Train and save the model

```bash
python train_model.py
```

This creates the saved model and feature-name files.

### 2. Start the prediction tool

```bash
python predict.py
```

Enter the requested numeric features when prompted. The tool displays the predicted house price.

## Model
The project uses a Random Forest Regressor trained on the California Housing dataset.

The model is evaluated using Mean Absolute Error and R² Score.

## Output
The CLI displays an estimated house price based on the features entered by the user.

## Conclusion
This project demonstrates how to train and save a machine learning model, load it in a separate script, accept user input through a CLI, and generate a house price prediction.
