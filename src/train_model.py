import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

# 1. Load the cleaned data
# We use the CSV we created in step 1
df = pd.read_csv('../data/processed/property_train_clean.csv')

# 2. Define Features and Target
# Based on your analysis, 'location' had low importance, so we exclude it.
# We keep the physical traits that had high scores.
features = ['window_no', 'bed_room', 'balcony', 'toilet', 'carpet_area', 
            'floor', 'wall_thick', 'supplience', 'home_loan', 'parking_area']
target = 'price'

X = df[features]
y = df[target]

# 3. Split into Train and Test sets (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. Build the Model
# Random Forest is great because it handles the complex rules we saw in the charts
print("Training Random Forest Regressor...")
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# 5. Evaluate the Model
predictions = model.predict(X_test)
r2 = r2_score(y_test, predictions)
mae = mean_absolute_error(y_test, predictions)

print("--------------------------------------")
print(f"Model Accuracy (R² Score): {r2:.4f}")  # 1.0 is perfect, 0.0 is bad
print(f"Average Error (MAE):       ₹{mae:,.2f}")
print("--------------------------------------")

# 6. Save the Model
# We save it to 'outputs' so we can load it later for the unseen file
output_path = '../outputs/real_estate_model.pkl'
joblib.dump(model, output_path)
print(f"Model saved successfully to: {output_path}")