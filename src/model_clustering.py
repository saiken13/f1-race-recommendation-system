import pandas as pd
from sklearn.cluster import KMeans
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

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train KMeans
kmeans = KMeans(n_clusters=3, random_state=42)
clusters = kmeans.fit_predict(X_scaled)

df["cluster"] = clusters

print("Cluster counts:")
print(df["cluster"].value_counts())

print("\nSample races from each cluster:")
for c in sorted(df["cluster"].unique()):
    print(f"\nCluster {c}:")
    print(df[df["cluster"] == c][["season", "raceName"]].head(5))
