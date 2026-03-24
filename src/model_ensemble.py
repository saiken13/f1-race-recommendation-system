import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
import numpy as np

# Load dataset
df = pd.read_csv("data/processed/race_features.csv")
df = df.fillna(0)

feature_cols = [
    "season",
    "num_drivers",
    "avg_grid_position",
    "avg_finish_position",
    "points_variance",
    "lat",
    "lng"
]

X = df[feature_cols]
y = df["race_excitement_score"]

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# Train models
lr = LinearRegression()
rf = RandomForestRegressor(n_estimators=100, random_state=42)

lr.fit(X_train, y_train)
rf.fit(X_train, y_train)

# Predict
lr_pred = lr.predict(X_test)
rf_pred = rf.predict(X_test)

# Ensemble prediction (average)
ensemble_pred = (lr_pred + rf_pred) / 2

# Evaluate
mse = mean_squared_error(y_test, ensemble_pred)
r2 = r2_score(y_test, ensemble_pred)

print("Ensemble Model Results")
print("MSE:", round(mse, 4))
print("R2 Score:", round(r2, 4))
