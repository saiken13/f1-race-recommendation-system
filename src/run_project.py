import difflib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics.pairwise import cosine_similarity

from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.cluster import KMeans


DATA_PATH = "data/processed/race_features.csv"


def load_df():
    df = pd.read_csv(DATA_PATH)
    df = df.fillna(0)
    df["raceLabel"] = df["raceName"].astype(str) + " (" + df["season"].astype(str) + ")"
    return df


def build_similarity(df):
    categorical_features = ["country"]
    numeric_features = [
        "season",
        "num_drivers",
        "total_points",
        "avg_grid_position",
        "avg_finish_position",
        "grid_variance",
        "finish_variance",
        "points_variance",
        "competitiveness_score",
        "lat",
        "lng",
    ]

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
            ("num", StandardScaler(), numeric_features),
        ]
    )

    X = preprocessor.fit_transform(df[categorical_features + numeric_features])
    sim = cosine_similarity(X)
    return sim


def recommend_similar(df, sim, picked_label, top_k=8):
    idx_list = df.index[df["raceLabel"] == picked_label].tolist()
    if not idx_list:
        raise ValueError("Race not found.")
    idx = idx_list[0]

    base_name = df.loc[idx, "raceName"]

    scores = list(enumerate(sim[idx]))
    scores.sort(key=lambda x: x[1], reverse=True)

    recs = []
    for j, s in scores:
        if j == idx:
            continue
        # avoid repeating the same raceName across years
        if df.loc[j, "raceName"] == base_name:
            continue
        recs.append((j, s))
        if len(recs) >= top_k:
            break

    out = df.loc[[j for j, _ in recs], ["raceLabel", "country", "race_excitement_score", "high_interest"]].copy()
    out["similarity"] = [float(s) for _, s in recs]
    return out.sort_values("similarity", ascending=False)


def train_models(df):
    # IMPORTANT: avoid target leakage
    feature_cols = [
        "season",
        "num_drivers",
        "avg_grid_position",
        "avg_finish_position",
        "points_variance",
        "lat",
        "lng",
    ]

    X = df[feature_cols]
    y_reg = df["race_excitement_score"]
    y_clf = df["high_interest"]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    lr = LinearRegression()
    rf = RandomForestRegressor(n_estimators=200, random_state=42)
    clf = LogisticRegression(max_iter=2000)
    kmeans = KMeans(n_clusters=3, random_state=42, n_init="auto")

    lr.fit(X_scaled, y_reg)
    rf.fit(X, y_reg)
    clf.fit(X_scaled, y_clf)

    clusters = kmeans.fit_predict(X_scaled)

    df2 = df.copy()
    df2["pred_lr"] = lr.predict(X_scaled)
    df2["pred_rf"] = rf.predict(X)
    df2["pred_ensemble"] = (df2["pred_lr"] + df2["pred_rf"]) / 2.0
    df2["pred_high_interest"] = clf.predict(X_scaled)
    df2["cluster"] = clusters

    return df2


def recommend_top_exciting(df_models, top_k=8):
    out = df_models.sort_values("pred_ensemble", ascending=False).head(top_k)[
        ["raceLabel", "country", "pred_ensemble", "pred_high_interest", "cluster"]
    ].copy()
    return out


def recommend_same_cluster(df_models, picked_label, top_k=8):
    row = df_models[df_models["raceLabel"] == picked_label]
    if row.empty:
        raise ValueError("Race not found.")
    c = int(row.iloc[0]["cluster"])

    out = df_models[df_models["cluster"] == c].copy()
    out = out[out["raceLabel"] != picked_label]
    out = out.sort_values("pred_ensemble", ascending=False).head(top_k)[
        ["raceLabel", "country", "pred_ensemble", "pred_high_interest", "cluster"]
    ]
    return out


def pick_race_label(user_text, labels):
    matches = difflib.get_close_matches(user_text, labels, n=8, cutoff=0.3)
    return matches


def main():
    print("\n=== F1 Race Recommendation System (Your Project) ===\n")
    print("Uses: content-based similarity + clustering + ML models + ensemble\n")

    df = load_df()
    sim = build_similarity(df)
    df_models = train_models(df)

    labels = df["raceLabel"].tolist()

    while True:
        user = input("\nEnter a race name (e.g., Monaco, Bahrain) or 'q' to quit: ").strip()
        if user.lower() in ("q", "quit", "exit"):
            print("\nBye 👋\n")
            break

        matches = pick_race_label(user, labels)
        if not matches:
            print("\n❌ Not found. Try another keyword (example: Monaco, British, Bahrain).")
            continue

        print("\nSelect one option:")
        for i, m in enumerate(matches, 1):
            print(f" {i}. {m}")

        pick = input("Pick a number (press Enter for 1): ").strip()
        if pick == "":
            picked = matches[0]
        elif pick.isdigit() and 1 <= int(pick) <= len(matches):
            picked = matches[int(pick) - 1]
        else:
            print("\n❌ Invalid choice.")
            continue

        print(f"\n✅ Selected: {picked}")

        sel = df_models[df_models["raceLabel"] == picked].iloc[0]
        print("\nPrediction summary for selected race:")
        print(f"  Predicted excitement (ensemble): {sel['pred_ensemble']:.4f}")
        print(f"  Predicted high interest (0/1):   {int(sel['pred_high_interest'])}")
        print(f"  Cluster:                          {int(sel['cluster'])}")

        print("\n--- 1) Similar races (content-based) ---")
        print(recommend_similar(df, sim, picked_label=picked, top_k=8).to_string(index=False))

        print("\n--- 2) Same cluster races (KMeans) ---")
        print(recommend_same_cluster(df_models, picked_label=picked, top_k=8).to_string(index=False))

        print("\n--- 3) Top exciting races (ensemble) ---")
        print(recommend_top_exciting(df_models, top_k=8).to_string(index=False))

        print("\n----------------------------------------")


if __name__ == "__main__":
    main()
