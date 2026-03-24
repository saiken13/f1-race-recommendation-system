import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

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

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train Random Forest
model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Evaluate
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("Random Forest Regression Results")
print("MSE:", round(mse, 4))
print("R2 Score:", round(r2, 4))
