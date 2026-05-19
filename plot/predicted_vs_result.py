import pandas as pd
import numpy as np
import joblib
import warnings
import matplotlib.pyplot as plt
import os

# --- Load Model and Data ---
# Model and CSV paths
src_dir = os.path.dirname(os.path.abspath(__file__))
data_dir = os.path.join(src_dir, "..", "data")
os.makedirs(data_dir, exist_ok=True)
model_path = os.path.join(data_dir, "match_predictor.pkl")
csv_path = os.path.join(data_dir, "cleaned_data.csv")
# Load the model and data
model = joblib.load(model_path)
df = pd.read_csv(csv_path)
df["Date"] = pd.to_datetime(df["Date"])
warnings.filterwarnings("ignore")


# --- Helper: Get team stats (same as training) ---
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


# --- Get 50 Most Recent Matches ---
recent_matches = df.sort_values("Date", ascending=False).head(50)

actual_home_goals = []
actual_away_goals = []
pred_home_goals = []
pred_away_goals = []

for _, row in recent_matches.iterrows():
    home_stats = get_team_stats(row["HomeTeam"], is_home=True)
    away_stats = get_team_stats(row["AwayTeam"], is_home=False)
    if home_stats is None or away_stats is None:
        continue

    features = pd.concat([home_stats, away_stats]).values.reshape(1, -1)
    preds = model.predict(features)[0]

    actual_home_goals.append(row["FTHG"])
    actual_away_goals.append(row["FTAG"])
    pred_home_goals.append(preds[0])
    pred_away_goals.append(preds[1])

# --- Plot ---
plt.figure(figsize=(10, 6))

plt.scatter(
    actual_home_goals, pred_home_goals, label="Home Goals", alpha=0.7, c="royalblue"
)
plt.scatter(
    actual_away_goals, pred_away_goals, label="Away Goals", alpha=0.7, c="crimson"
)
plt.plot(
    [0, max(actual_home_goals + actual_away_goals)],
    [0, max(actual_home_goals + actual_away_goals)],
    "k--",
    label="Perfect Prediction",
)

plt.xlabel("Actual Goals")
plt.ylabel("Predicted Goals")
plt.title("Predicted vs Actual Goals (Last 50 Matches)")
plt.legend()
plt.grid(True)
plt.tight_layout()
# plot directory
plot_path = os.path.join(src_dir, "goals_scatter.png")
plt.savefig(plot_path, dpi=300)
plt.show()
