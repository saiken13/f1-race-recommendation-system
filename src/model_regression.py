import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler


# Load dataset
df = pd.read_csv("data/processed/race_features.csv")
df = df.fillna(0)

# Features (do NOT include target)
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

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Evaluate
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("Linear Regression Results")
print("MSE:", round(mse, 4))
print("R2 Score:", round(r2, 4))
