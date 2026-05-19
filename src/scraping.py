import pandas as pd
import os

# Premier League CSV URLs for multiple seasons
season_urls = {
    "2024-25": "https://www.football-data.co.uk/mmz4281/2425/E0.csv",
    "2023-24": "https://www.football-data.co.uk/mmz4281/2324/E0.csv",
    "2022-23": "https://www.football-data.co.uk/mmz4281/2223/E0.csv",
    "2021-22": "https://www.football-data.co.uk/mmz4281/2122/E0.csv",
    "2020-21": "https://www.football-data.co.uk/mmz4281/2021/E0.csv",
}

# List to collect DataFrames
dfs = []

# Loop through each season URL
for season, url in season_urls.items():
    try:
        df = pd.read_csv(url)
        df["Season"] = season  # Add a season column
        dfs.append(df)
        print(f"Downloaded {season} successfully")
    except Exception as e:
        print(f"Failed to download {season}: {e}")

# Combine all seasons
combined_df = pd.concat(dfs, ignore_index=True)

# Path for saving the combined CSV
src_dir = os.path.dirname(os.path.abspath(__file__))
data_dir = os.path.join(src_dir, "..", "data")
os.makedirs(data_dir, exist_ok=True)
csv_path = os.path.join(data_dir, "premier_league_combined.csv")

# Save to a single CSV file
combined_df.to_csv(csv_path, index=False)

print("Saved combined CSV as '/data/premier_league_combined.csv'")
