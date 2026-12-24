from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

# Find the project directory
BASE_DIR = Path(__file__).resolve().parents[1]

# Find the raw data directory
DATA_DIR = BASE_DIR / "data" / "raw"

# Find the Parquet dataset
parquet_files = list(DATA_DIR.glob("*.parquet"))

if len(parquet_files) != 1:
    raise ValueError(
        f"Expected exactly one Parquet file in {DATA_DIR}, "
        f"but found {len(parquet_files)}."
    )

# Load the dataset
cars = pd.read_parquet(parquet_files[0])

print("Dataset loaded successfully!")
print("Dataset shape:", cars.shape)

# Select the features and target
selected_columns = [
    "make",
    "model",
    "reg_year",
    "mileage_miles",
    "fuel",
    "transmission",
    "price_gbp"
]

cars = cars[selected_columns].copy()

# Clean text columns
text_columns = [
    "make",
    "model",
    "fuel",
    "transmission"
]

for column in text_columns:
    cars[column] = cars[column].str.strip()
    cars[column] = cars[column].replace("", np.nan)

# "Unlisted" does not tell us the fuel or transmission, so mark it missing
for column in ["fuel", "transmission"]:
    cars[column] = cars[column].replace("Unlisted", np.nan)

# These mileages look like placeholders in this dataset
cars.loc[cars["mileage_miles"] >= 999999, "mileage_miles"] = np.nan

# Remove listings below £1,000
cars = cars.loc[cars["price_gbp"] >= 1000].copy()

# Remove the exact placeholder price, keeping other expensive listings
cars = cars.loc[cars["price_gbp"] != 9999999].copy()

# Reset row numbering
cars = cars.reset_index(drop=True)

print("Data cleaning completed!")
print("Cleaned dataset shape:", cars.shape)
print("Missing values:")
print(cars.isnull().sum())

# Separate input features and target
X = cars[
    [
        "make",
        "model",
        "reg_year",
        "mileage_miles",
        "fuel",
        "transmission"
    ]
]

y = cars["price_gbp"]

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("Training and testing data prepared!")
print("Training rows:", len(X_train))
print("Testing rows:", len(X_test))

# Handle missing numerical values
numeric_transformer = SimpleImputer(
    strategy="median"
)

# Handle missing categorical values and encode them
other_categorical_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(
            strategy="constant",
            fill_value="Unknown"
        )),
        ("encoder", OneHotEncoder(
            handle_unknown="ignore"
        ))
    ]
)

# Handle the model column separately
model_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(
            strategy="constant",
            fill_value="Unknown"
        )),
        ("encoder", OneHotEncoder(
            handle_unknown="infrequent_if_exist",
            min_frequency=10
        ))
    ]
)

# Combine all preprocessing steps
preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, ["reg_year", "mileage_miles"]),
        ("cat", other_categorical_transformer, ["make", "fuel", "transmission"]),
        ("model", model_transformer, ["model"])
    ]
)

# Create the complete machine-learning pipeline
model_pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("regressor", RandomForestRegressor(
            n_estimators=50,
            max_depth=15,
            random_state=42,
            n_jobs=-1
        ))
    ]
)

# Train the machine-learning pipeline
print("Training model...")

model_pipeline.fit(X_train, y_train)

print("Training completed!")

# Make predictions on the test data
y_pred = model_pipeline.predict(X_test)

# Calculate evaluation metrics
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

# Create a simple baseline for comparison
baseline_prediction = np.full(
    shape=len(y_test),
    fill_value=y_train.median()
)

baseline_mae = mean_absolute_error(
    y_test,
    baseline_prediction
)

# Display the results
print("\nModel evaluation:")
print(f"Mean Absolute Error (MAE): £{mae:,.2f}")
print(f"R² score: {r2:.4f}")
print(f"Baseline MAE: £{baseline_mae:,.2f}")

# Save the trained model
MODEL_PATH = Path(__file__).parent / "model.pkl"

joblib.dump(model_pipeline, MODEL_PATH)

print(f"\nModel saved successfully to: {MODEL_PATH}")