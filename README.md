# Real Estate Price Prediction System

 This project implements an end-to-end Machine Learning pipeline designed to predict real estate prices based on property features. It features a modular ETL process that cleans raw JSON data, extracts influential features like "Number of Windows," and trains a high-performance Random Forest Regressor (achieving 99.5% Accuracy).By handling the entire lifecycle from data cleaning to inference and validation, this project serves as a robust template for production-grade regression tasks.

# How the Solution Works: Step-by-Step

**1. Data Preparation** 
 The solution begins by normalizing inconsistencies in raw property data.

 Standardization: The notebooks/EDA.ipynb script converts text-based categorical data (e.g., "Flat" vs. "House", "Public" vs. "Private") into numerical formats required by the model.

 Mathematical Integrity: This step handles missing values and ensures all physical attributes (carpet area, wall thickness) are stored as proper numerical types for regression analysis.

**2. The Random Forest Intelligence (Training Layer)** 
 Instead of simple linear assumptions, the model uses an ensemble approach.

 Feature Extraction: The system identifies that window_no and carpet_area are the primary drivers of price.

 Training: The src/train_model.py script builds a Random Forest with 100 decision trees to capture complex, non-linear relationships in the data.

 Validation: The system automatically cross-validates results to ensure the model isn't just "memorizing" the data (Overfitting) but actually learning the rules (Robustness).

**3. Interactive Inference (Application Layer)** 
 The trained model is deployed for generating predictions on new data.

 Batch Prediction: The src/predict_unseen.py script loads the saved model (.pkl) and generates prices for completely new cities like Jaipur and Lucknow.

 Visualization: The src/visualize_results.py script generates a comparative bar chart to visually inspect the accuracy of the predictions against actual market values.
 
---

## Table of Contents

- [Overview](#overview)
- [Project Structure](#project-structure)
- [Pipeline Architecture](#pipeline-architecture)
- [Installation](#installation)
- [Usage](#usage)
- [Pipeline Steps](#pipeline-steps)
- [Key Concepts](#key-concepts)
- [Dependencies](#dependencies)
- [Suggested Improvements for Production](#suggested-improvements-for-production)

---

### Overview
This project implements a complete Data Science lifecycle with:

- **Automated ETL Pipeline** - JSON to CSV conversion and categorical encoding.

- **High-Accuracy Modeling** - Random Forest Regressor yielding an R² score of  0.9957.

- **Feature Intelligence** - Analysis revealing "Window Count" as the top price predictor.

- **Robust Validation** - 5-Fold Cross-Validation to ensure low variance.


---

## Project Structure

```
REAL ESTATE PRICE PREDICTION/
│
├── data/                              # Data storage layer
│   ├── raw/                           # Raw training data
|   |   ├── property_level.json
|   |   ├── property_meta.json         # Metadata for properties
|   |   └── property_unseen.json       # New data for prediction
|   |      
│   └── processed/ 
│       └── property_train_clean.csv   # Cleaned training data
│
├── notebooks/                        # Exploratory Data Analysis
│   └── EDA.ipynb                      # Jupyter notebook for ETL & visualization
│
├── outputs/                          # Artifact storage
│   ├── real_estate_model.pkl         # Saved Random Forest model
│   ├── final_predictions.csv         # Predictions on unseen cities
│   ├── predictions.csv               # Additional prediction results
│   └── comparison_chart.png          # Actual vs. Predicted visualization
│
├── src/                              # Core source code
│   ├── train_model.py                # Model training & serialization
│   ├── predict_unseen.py             # Inference script for new data
│   ├── validate_model.py             # Robustness & Overfitting checks
│   ├── visualize_results.py          # Matplotlib charting script
│   └── app.py                        # Streamlit Web App
│
├── realestate_env/                   # Python virtual environment
├── requirements.txt                  # Project dependencies
├── .gitignore                        # Git ignore rules
└── README.md                         # This file

```
---

## Pipeline Architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                       REAL ESTATE PREDICTION WORKFLOW                       │
└─────────────────────────────────────────────────────────────────────────────┘
                                      │
                                      ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│  PHASE 1: ETL & CLEANING (Jupyter)                                          │
│  ├── Load JSON raw data                                                     │
│  ├── Encode "Flat/House" to 0/1                                             │
│  └── Export Cleaned CSV                                                     │
└─────────────────────────────────────────────────────────────────────────────┘
                                      │
                                      ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│  PHASE 2: MODEL TRAINING (Python)                                           │
│  ├── Load CSV & Split Train/Test (80/20)                                    │
│  ├── Train Random Forest (100 Trees)                                        │
│  └── Serialize model to .pkl file                                           │
└─────────────────────────────────────────────────────────────────────────────┘
                                      │
                                      ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│  PHASE 3: DEPLOYMENT & INFERENCE                                            │
│  ├── Batch Predict: Generate CSV for new cities                             │
│  └── Visualization: Plot Actual vs Predicted bars                           │
│                      
└─────────────────────────────────────────────────────────────────────────────┘

```
---

## Installation

### 1. Clone/Navigate to project

```bash
cd "Real Estate Price Prediction"
```

### 2. Create virtual environment

```bash
python3 -m venv venv
```

### 3. Activate virtual environment

```bash
# On Windows
venv\Scripts\activate

# On macOS/Linux
source venv/bin/activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

---

## Usage

### 1. Train the Model

Builds the Random Forest and saves it to outputs/:

```bash
cd src
python train_model.py
```

### 2. Predict on New Data

Generates prices for the unseen properties (Jaipur, Lucknow, etc.):

```bash
python predict_unseen.py
```

### 3. Validate Robustness

Runs Cross-Validation to prove the model isn't overfitting:

```bash
python validate_model.py
```

---

## Pipeline Steps

**Step 1: Feature Extraction (Feature Importance)**

 The model analyzed which features impacted price the most.

 Top Feature: window_no (Importance: 0.32)

 Insight: The model found that physical attributes (windows, carpet area) outweighed the location label for this  dataset.


**Step 2: Training (`src/train_model.py`)**

Initializes and trains the Random Forest Regressor:
```python
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Achieved Accuracy:
# R² Score: 0.9957
# MAE: ₹372,545.89
```

**Step 3: Inference (`src/predict_unseen.py`)**

Loads the saved .pkl model and predicts on new JSON data:
```python
model = joblib.load('../outputs/real_estate_model.pkl')
predicted_prices = model.predict(X_unseen)

# Result:
# Jaipur: ₹27,230,000.00
# Lucknow: ₹9,876,000.00
```

---

## Key Concepts

**1. Robustness (Low Variance)**

 By using 5-Fold Cross-Validation, we proved that the model's accuracy doesn't fluctuate wildly when trained on different subsets of data.

**2. Optimal Complexity**

 The gap between the Training Score (0.9990) and Test Score (0.9957) is minimal (<0.004), proving the model has achieved the perfect balance and is neither Overfitting nor Underfitting.

**3. Model Persistence**

 Using joblib, we save the "brain" of the AI (the trained model) to a file. This allows the web app to make predictions instantly without needing to retrain the model every time a user logs in.

---

## Dependencies

| Category | Package | Purpose |
|----------|---------|----------|
| Core Data | pandas, numpy | Data manipulation & math |
| Visualization | matplotlib, seaborn | Charts & Heatmaps |
| ML Framework | scikit-learn | Random Forest & Validation |
| Serialization | joblib | Saving/Loading the model |

---

## Suggested Improvements for Production

**Address Location Bias:** 
 The current dataset relies heavily on physical specs (windows/area). Collecting real-world market rates (e.g., "Price per Sq Ft" per city) would help the model differentiate between a flat in Mumbai vs. a rural town.

**Hyperparameter Tuning:**
  While the current model is accurate, using GridSearchCV to optimize tree depth and leaf nodes could prevent potential overfitting if the dataset grows significantly larger and noisier.

**Feature Engineering:** 
 Creating derived features like Bedroom-to-Bathroom Ratio or Luxury Score (based on amenities) could provide the model with deeper insights into property value beyond raw counts