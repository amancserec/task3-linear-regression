import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.datasets import fetch_california_housing

# ============================================================
# Task 3: Linear Regression
# Objective: Implement simple & multiple linear regression
# Tools: Scikit-learn, Pandas, Matplotlib
# Dataset: California Housing Dataset (built-in sklearn)
# ============================================================

print("=" * 60)
print("TASK 3: LINEAR REGRESSION")
print("=" * 60)

# 1. Import and preprocess the dataset
print("\n[1] Loading California Housing Dataset...")
data = fetch_california_housing()
df = pd.DataFrame(data.data, columns=data.feature_names)
df['MedHouseVal'] = data.target
print(f"Dataset shape: {df.shape}")
print(f"Features: {list(data.feature_names)}")
print(f"Target: MedHouseVal (median house value in $100,000s)")

# Check for missing values
missing = df.isnull().sum().sum()
print(f"Missing values: {missing}")

# 2. Split data into train-test sets
print("\n[2] Splitting data (80% train, 20% test)...")
X = df.drop('MedHouseVal', axis=1)
y = df['MedHouseVal']
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"Training set: {X_train.shape[0]} samples")
print(f"Test set: {X_test.shape[0]} samples")

# 3. Fit Linear Regression models
print("\n[3] Fitting Linear Regression models...")

# Simple Linear Regression (MedInc only)
X_simple_train = X_train[['MedInc']]
X_simple_test = X_test[['MedInc']]

model_simple = LinearRegression()
model_simple.fit(X_simple_train, y_train)
y_pred_simple = model_simple.predict(X_simple_test)

print("\n--- Simple Linear Regression (MedInc -> MedHouseVal) ---")
print(f"  Coefficient: {model_simple.coef_[0]:.4f}")
print(f"  Intercept:   {model_simple.intercept_:.4f}")

# Multiple Linear Regression (all features)
model_multi = LinearRegression()
model_multi.fit(X_train, y_train)
y_pred_multi = model_multi.predict(X_test)

print("\n--- Multiple Linear Regression (All 8 Features) ---")
print(f"  Intercept: {model_multi.intercept_:.4f}")

# 4. Evaluate models
print("\n[4] Evaluating models...")

mae_simple = mean_absolute_error(y_test, y_pred_simple)
mse_simple = mean_squared_error(y_test, y_pred_simple)
r2_simple = r2_score(y_test, y_pred_simple)

mae_multi = mean_absolute_error(y_test, y_pred_multi)
mse_multi = mean_squared_error(y_test, y_pred_multi)
r2_multi = r2_score(y_test, y_pred_multi)

print(f"\n{'Metric':<15} {'Simple LR':>12} {'Multiple LR':>12}")
print("-" * 42)
print(f"{'MAE':<15} {mae_simple:>12.4f} {mae_multi:>12.4f}")
print(f"{'MSE':<15} {mse_simple:>12.4f} {mse_multi:>12.4f}")
print(f"{'R² Score':<15} {r2_simple:>12.4f} {r2_multi:>12.4f}")

# Feature coefficients
print("\n[5] Feature Coefficients (Multiple LR):")
coef_df = pd.DataFrame({
    'Feature': X.columns,
    'Coefficient': model_multi.coef_
}).sort_values('Coefficient', key=abs, ascending=False)

for _, row in coef_df.iterrows():
    direction = '+' if row['Coefficient'] > 0 else '-'
    print(f"  {direction} {row['Feature']:<20} {row['Coefficient']:>10.4f}")

# 5. Plot regression line
print("\n[6] Generating plots...")
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Simple LR: scatter + regression line
axes[0].scatter(X_simple_test, y_test, alpha=0.3, s=10, label='Actual', color='steelblue')
sort_idx = X_simple_test.values.flatten().argsort()
axes[0].plot(X_simple_test.values.flatten()[sort_idx],
             y_pred_simple[sort_idx], color='red', linewidth=2, label='Regression Line')
axes[0].set_xlabel('Median Income')
axes[0].set_ylabel('Median House Value ($100k)')
axes[0].set_title('Simple Linear Regression\nMedian Income vs House Value')
axes[0].legend()

# Multiple LR: Actual vs Predicted
axes[1].scatter(y_test, y_pred_multi, alpha=0.3, s=10, color='steelblue')
axes[1].plot([y_test.min(), y_test.max()],
             [y_test.min(), y_test.max()], 'r--', linewidth=2, label='Perfect Prediction')
axes[1].set_xlabel('Actual Values')
axes[1].set_ylabel('Predicted Values')
axes[1].set_title(f'Multiple Linear Regression\nR² = {r2_multi:.4f}')
axes[1].legend()

plt.tight_layout()
plt.savefig('regression_results.png', dpi=150, bbox_inches='tight')
print("Plot saved: regression_results.png")

# Model interpretation
print("\n" + "=" * 60)
print("INTERPRETATION")
print("=" * 60)
print(f"\nSimple LR: For every $10,000 increase in median income,")
print(f"  the median house value increases by ${model_simple.coef_[0]*100000:,.0f}")
print(f"\nMultiple LR R² = {r2_multi:.4f}:")
print(f"  The model explains {r2_multi*100:.1f}% of variance in house prices.")
print(f"\nTop 3 most influential features:")
for _, row in coef_df.head(3).iterrows():
    direction = "increases" if row['Coefficient'] > 0 else "decreases"
    print(f"  - {row['Feature']}: {direction} house value (coef={row['Coefficient']:.4f})")

print("\n✅ Task 3 Complete!")
