import pandas as pd
import numpy as np
import warnings
import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.model_selection import GridSearchCV
import os

warnings.filterwarnings("ignore")

# --- Paths and Directories ---
src_dir = os.path.dirname(os.path.abspath(__file__))
data_dir = os.path.join(src_dir, "..", "data")

# --- Load and Clean Data ---
csv_path = os.path.join(data_dir, "premier_league_combined.csv")
df = pd.read_csv(csv_path)
df = df[
    [
        "Date",
        "HomeTeam",
        "AwayTeam",
        "FTHG",
        "FTAG",
        "FTR",
        "HS",
        "AS",
        "HST",
        "AST",
        "HF",
        "AF",
        "HC",
        "AC",
        "HY",
        "AY",
        "HR",
        "AR",
    ]
]
df.dropna(inplace=True)
df["Date"] = pd.to_datetime(df["Date"], errors="coerce")


# --- Feature Engineering ---
def get_team_stats(team_name, is_home=True, last_n=5):
    matches = (
        df[df["HomeTeam" if is_home else "AwayTeam"] == team_name]
        .sort_values(by="Date", ascending=False)
        .head(last_n)
    )
    if matches.empty:
        return None
    cols = (
        ["HS", "HST", "HF", "HC", "HY", "HR", "FTHG"]
        if is_home
        else ["AS", "AST", "AF", "AC", "AY", "AR", "FTAG"]
    )
    return matches[cols].mean()


# --- Build Training Data ---
features = []
stat_labels = []

target_stats = [
    "FTHG",
    "FTAG",
    "HST",
    "AST",
    "HF",
    "AF",
    "HC",
    "AC",
    "HY",
    "AY",
    "HR",
    "AR",
]

for _, row in df.iterrows():
    home_stats = get_team_stats(row["HomeTeam"], is_home=True)
    away_stats = get_team_stats(row["AwayTeam"], is_home=False)
    if home_stats is None or away_stats is None:
        continue

    row_features = pd.concat([home_stats, away_stats])
    features.append(row_features)
    stat_labels.append(row[target_stats])

X = pd.DataFrame(features).dropna()
y_stats = pd.DataFrame(stat_labels[: len(X)])

# --- Grid Search for Best Random Forest Parameters ---
print("Running GridSearchCV...")

base_model = RandomForestRegressor(random_state=42)
param_grid = {
    "estimator__n_estimators": [100, 200, 300],
    "estimator__max_depth": [None, 10, 20],  # Optional tuning for depth
}

grid = GridSearchCV(
    estimator=MultiOutputRegressor(base_model),
    param_grid=param_grid,
    cv=3,
    scoring="neg_mean_absolute_error",
    n_jobs=-1,
    verbose=2,
)

grid.fit(X, y_stats)

best_model = grid.best_estimator_

# --- Save Best Model and Data ---
# Path for saving the model and data
os.makedirs(data_dir, exist_ok=True)
model_path = os.path.join(data_dir, "match_predictor.pkl")
csv_path = os.path.join(data_dir, "cleaned_data.csv")

# Save the model and cleaned data
joblib.dump(best_model, model_path)
df.to_csv(csv_path, index=False)

print("Best model trained and saved as 'match_predictor.pkl'.")
print("Best Params:", grid.best_params_)
