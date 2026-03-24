import pandas as pd
from pathlib import Path

RAW_DIR = Path("data/raw")
OUT_DIR = Path("data/processed")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def build_race_features():
    # Load raw data
    races = pd.read_csv(RAW_DIR / "races.csv")
    results = pd.read_csv(RAW_DIR / "results.csv")

    print("Races shape:", races.shape)
    print("Results shape:", results.shape)

    # Aggregate results to race-level
    race_stats = results.groupby("raceId").agg(
        num_drivers=("driverId", "nunique"),
        total_points=("points", "sum"),
        avg_grid_position=("grid", "mean"),
        avg_finish_position=("positionOrder", "mean"),
        grid_variance=("grid", "var"),
        finish_variance=("positionOrder", "var"),
        points_variance=("points", "var"),
    ).reset_index()


    print("Aggregated race stats shape:", race_stats.shape)

    # Merge with race info
    race_df = races.merge(race_stats, on="raceId", how="inner")

    print("Final merged dataset shape:", race_df.shape)

        # Create a simple competitiveness score
    race_df["competitiveness_score"] = (
        race_df["finish_variance"].fillna(0)
        + race_df["grid_variance"].fillna(0)
    )

        # Normalize total points (scale between 0 and 1)
    race_df["total_points_norm"] = (
        race_df["total_points"] - race_df["total_points"].min()
    ) / (
        race_df["total_points"].max() - race_df["total_points"].min()
    )

    # Create excitement score (regression target)
    race_df["race_excitement_score"] = (
        race_df["finish_variance"].fillna(0)
        + race_df["grid_variance"].fillna(0)
        + race_df["total_points_norm"]
    )

    # Create classification label
    median_score = race_df["race_excitement_score"].median()
    race_df["high_interest"] = (
        race_df["race_excitement_score"] > median_score
    ).astype(int)



    # Save
    race_df.to_csv(OUT_DIR / "race_features.csv", index=False)
    print("✅ Saved race_features.csv")


if __name__ == "__main__":
    build_race_features()
