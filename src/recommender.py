import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics.pairwise import cosine_similarity


def build_recommender():
    df = pd.read_csv("data/processed/race_features.csv")

    # Fill missing values
    df = df.fillna(0)


    # Features to use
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
        "lng"
    ]


    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
            ("num", StandardScaler(), numeric_features),
        ]
    )

    X = preprocessor.fit_transform(df[categorical_features + numeric_features])

    similarity_matrix = cosine_similarity(X)

    return df, similarity_matrix



def recommend_races(race_name, top_k=5):
    df, similarity_matrix = build_recommender()

    # Find index of race
    idx = df[df["raceName"] == race_name].index[0]

    # Get similarity scores
    sim_scores = list(enumerate(similarity_matrix[idx]))

    # Sort by similarity
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)

    # Get top K excluding itself
    sim_scores = sim_scores[1:top_k+1]

    race_indices = [i[0] for i in sim_scores]

    return df.iloc[race_indices][["season", "raceName", "country"]]


if __name__ == "__main__":
    df = pd.read_csv("data/processed/race_features.csv")

    print("Type a race name exactly as it appears in the dataset.")
    print("Example: Bahrain Grand Prix\n")

    user_race = input("Enter race name: ").strip()

    if user_race not in df["raceName"].values:
        print("\n❌ Race not found. Here are 10 example race names:\n")
        print(df["raceName"].head(10).to_string(index=False))
    else:
        print(f"\nRecommendations similar to: {user_race}\n")
        recs = recommend_races(user_race, top_k=5)
        print(recs.to_string(index=False))
