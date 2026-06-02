# Task 3: Linear Regression

## Objective
Implement and understand simple & multiple linear regression using Scikit-learn.

## Tools
- Scikit-learn
- Pandas
- Matplotlib

## Dataset
California Housing Dataset (built-in sklearn dataset)
- 20,640 samples, 8 features
- Target: Median house value

## Files
- `linear_regression.py` — Main script implementing simple and multiple linear regression
- `regression_results.png` — Regression plots (auto-generated)

## How to Run
```bash
pip install scikit-learn pandas matplotlib numpy
python3 linear_regression.py
```

## What the Script Does
1. Loads and preprocesses the California Housing dataset
2. Splits data into 80% train / 20% test
3. Fits a **Simple Linear Regression** model (Median Income → House Value)
4. Fits a **Multiple Linear Regression** model (all 8 features)
5. Evaluates both models using MAE, MSE, and R² score
6. Plots regression line and actual vs predicted values
7. Interprets coefficients and feature importance

## Results (Sample Run)

| Metric | Simple LR | Multiple LR |
|--------|-----------|-------------|
| MAE | 0.6299 | 0.5332 |
| MSE | 0.7091 | 0.5559 |
| R² Score | 0.4589 | 0.5758 |

## Methodology
- **Simple LR**: Uses only Median Income as predictor
- **Multiple LR**: Uses all 8 features (MedInc, HouseAge, AveRooms, etc.)
- **Evaluation**: Mean Absolute Error (MAE), Mean Squared Error (MSE), R² Score
- **Visualization**: Scatter plot with regression line + Actual vs Predicted scatter
