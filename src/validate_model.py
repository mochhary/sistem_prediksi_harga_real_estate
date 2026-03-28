import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor

# 1. Load Data (Updated Path)
# We assume the file is now in data/processed/ based on your update
try:
    df = pd.read_csv('../data/processed/property_train_clean.csv')
except FileNotFoundError:
    print("Could not find file in 'processed'. Trying 'data' root...")
    df = pd.read_csv('../data/property_train_clean.csv')

features = ['window_no', 'bed_room', 'balcony', 'toilet', 'carpet_area', 
            'floor', 'wall_thick', 'supplience', 'home_loan', 'parking_area']
target = 'price'

X = df[features]
y = df[target]

# Split Data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 2. Define Models to Compare
models = {
    "Linear Regression (Simple)": LinearRegression(),
    "Decision Tree (Complex)": DecisionTreeRegressor(random_state=42),
    "Random Forest (Balanced)": RandomForestRegressor(n_estimators=100, random_state=42)
}

print("----------------------------------------------------------------")
print(f"{'Model Name':<30} | {'Train Score':<10} | {'Test Score':<10} | {'Verdict'}")
print("----------------------------------------------------------------")

for name, model in models.items():
    # A. Check Overfitting (Train vs Test)
    model.fit(X_train, y_train)
    train_score = model.score(X_train, y_train) 
    test_score = model.score(X_test, y_test)    
    
    # B. Check Robustness (Cross Validation)
    cv_scores = cross_val_score(model, X, y, cv=5, scoring='r2')
    avg_cv = cv_scores.mean()
    std_cv = cv_scores.std()

    # C. Logic to Determine Status
    diff = train_score - test_score
    
    if train_score > 0.95 and test_score < 0.80:
        verdict = "OVERFITTING (High Variance)"
    elif train_score < 0.70 and test_score < 0.70:
        verdict = "UNDERFITTING (High Bias)"
    elif diff < 0.05 and test_score > 0.90:
        verdict = "OPTIMAL (Best Fit)"
    else:
        verdict = "Good"

    # Print Row
    print(f"{name:<30} | {train_score:.4f}     | {test_score:.4f}     | {verdict}")
    print(f"   > Robustness check (5-fold CV): Average = {avg_cv:.4f} (+/- {std_cv:.4f})")
    print("----------------------------------------------------------------")