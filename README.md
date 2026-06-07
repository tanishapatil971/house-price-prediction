# House Price Prediction using Linear Regression

## Overview

This project was completed as part of the Machine Learning Internship at Prodigy InfoTech.

The objective of this project is to build a Linear Regression model that predicts house prices based on:

* Living Area (Square Footage)
* Number of Bedrooms
* Number of Bathrooms

## Dataset

Dataset used:
House Prices: Advanced Regression Techniques (Kaggle)

Features used:

* GrLivArea (Living Area)
* BedroomAbvGr (Number of Bedrooms)
* FullBath (Number of Bathrooms)

Target Variable:

* SalePrice

## Technologies Used

* Python
* Pandas
* NumPy
* Matplotlib
* Scikit-learn

## Machine Learning Workflow

1. Data Loading
2. Data Preprocessing
3. Feature Selection
4. Train-Test Split
5. Linear Regression Model Training
6. Model Evaluation
7. House Price Prediction
8. Data Visualization

## Model Performance

| Metric   | Value            |
| -------- | ---------------- |
| MAE      | 35,788.06        |
| MSE      | 2,806,426,667.25 |
| RMSE     | 52,975.72        |
| R² Score | 0.6341           |

## Visualization

The project includes an Actual vs Predicted House Prices scatter plot generated using Matplotlib.

## Project Structure

PRODIGY_ML_01_House_Price_Prediction

├── data

├── src

│ └── house_price_prediction.py

├── actual_vs_predicted.png

├── requirements.txt

└── README.md

## Results

The model achieved an R² score of 0.6341, indicating that approximately 63.41% of the variance in house prices can be explained using the selected features.

## Internship

Machine Learning Internship

Prodigy InfoTech

Task 01: House Price Prediction using Linear Regression
