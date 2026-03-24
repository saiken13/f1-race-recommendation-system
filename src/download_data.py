import requests
import pandas as pd
from pathlib import Path

BASE_URL = "https://api.jolpi.ca/ergast/f1"
RAW_DIR = Path("data/raw")
RAW_DIR.mkdir(parents=True, exist_ok=True)


def fetch_json(url: str) -> dict:
    r = requests.get(url, timeout=30)
    if r.status_code != 200:
        print("ERROR:", r.status_code)
        print("Response:", r.text[:500])
        raise Exception("API request failed")
    return r.json()



def download_races() -> pd.DataFrame:
    """Download all races (1950-present) and return a dataframe."""
    rows = []
    limit = 100
    offset = 0

    while True:
        url = f"{BASE_URL}/races.json?limit={limit}&offset={offset}"
        data = fetch_json(url)

        races = data["MRData"]["RaceTable"]["Races"]
        if not races:
            break

        for r in races:
            rows.append({
                "raceId": f"{r['season']}_{r['round']}",   # our own stable id
                "season": int(r["season"]),
                "round": int(r["round"]),
                "raceName": r["raceName"],
                "date": r["date"],
                "circuitId": r["Circuit"]["circuitId"],
                "circuitName": r["Circuit"]["circuitName"],
                "country": r["Circuit"]["Location"]["country"],
                "lat": float(r["Circuit"]["Location"]["lat"]),
                "lng": float(r["Circuit"]["Location"]["long"]),
            })

        offset += limit

    df = pd.DataFrame(rows)
    df.to_csv(RAW_DIR / "races.csv", index=False)
    print(f"✅ Saved {len(df)} rows to data/raw/races.csv")
    return df


def download_circuits() -> pd.DataFrame:
    """Download circuits list."""
    url = f"{BASE_URL}/circuits.json?limit=1000"
    data = fetch_json(url)
    circuits = data["MRData"]["CircuitTable"]["Circuits"]

    rows = []
    for c in circuits:
        rows.append({
            "circuitId": c["circuitId"],
            "circuitName": c["circuitName"],
            "country": c["Location"]["country"],
            "lat": float(c["Location"]["lat"]),
            "lng": float(c["Location"]["long"]),
        })

    df = pd.DataFrame(rows)
    df.to_csv(RAW_DIR / "circuits.csv", index=False)
    print(f"✅ Saved {len(df)} rows to data/raw/circuits.csv")
    return df


def download_results(start_year: int = 2010, end_year: int = 2024) -> pd.DataFrame:
    """
    Download results for a year range.
    Start with 2010-2024 to keep it fast and modern.
    You can expand later.
    """
    rows = []

    for year in range(start_year, end_year + 1):
        url = f"{BASE_URL}/{year}/results.json?limit=5000"
        data = fetch_json(url)
        races = data["MRData"]["RaceTable"]["Races"]

        for race in races:
            season = int(race["season"])
            rnd = int(race["round"])
            race_id = f"{season}_{rnd}"

            for res in race["Results"]:
                rows.append({
                    "raceId": race_id,
                    "season": season,
                    "round": rnd,
                    "driverId": res["Driver"]["driverId"],
                    "constructorId": res["Constructor"]["constructorId"],
                    "grid": int(res["grid"]),
                    "positionOrder": int(res.get("position", 0)),
                    "points": float(res["points"]),
                    "status": res["status"],
                })

        print(f"✅ downloaded results for season {year}")

    df = pd.DataFrame(rows)
    df.to_csv(RAW_DIR / "results.csv", index=False)
    print(f"✅ Saved {len(df)} rows to data/raw/results.csv")
    return df


if __name__ == "__main__":
    download_races()
    download_circuits()
    download_results(2000, 2024)
