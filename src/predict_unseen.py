import pandas as pd
import joblib
import json

# 1. Load the Saved Model
model_path = '../outputs/real_estate_model.pkl'
print(f"Loading model from {model_path}...")
model = joblib.load(model_path)

# 2. Load the Unseen Data
unseen_path = '../data/raw/property_unseen.json'
with open(unseen_path, 'r') as f:
    data = json.load(f)

df_unseen = pd.DataFrame(data)

# 3. Preprocessing (Crucial Step!)
# The model expects the EXACT same columns and data types as training.
# In your unseen file, 'parking_area' is text ("private"), but model needs 1 or 0.
cleanup_map = {
    "parking_area": {"public": 0, "private": 1}
}
df_unseen.replace(cleanup_map, inplace=True)

# Select only the features the model was trained on
features = ['window_no', 'bed_room', 'balcony', 'toilet', 'carpet_area', 
            'floor', 'wall_thick', 'supplience', 'home_loan', 'parking_area']

# Ensure we have the right data structure
X_unseen = df_unseen[features]

# 4. Make Predictions
print("Predicting prices...")
predicted_prices = model.predict(X_unseen)

# 5. Save Results
# We'll add the predictions back to the dataframe so you can see which ID gets which price
df_unseen['predicted_price'] = predicted_prices

# Format the price to look nice (e.g., 25,000,000)
df_unseen['predicted_price_formatted'] = df_unseen['predicted_price'].apply(lambda x: f"₹{x:,.2f}")

output_csv = '../outputs/final_predictions.csv'
df_unseen.to_csv(output_csv, index=False)

print("------------------------------------------------")
print("PREDICTIONS COMPLETE!")
print(df_unseen[['id', 'location', 'predicted_price_formatted']])
print("------------------------------------------------")
print(f"Results saved to: {output_csv}")