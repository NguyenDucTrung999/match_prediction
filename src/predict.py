import pandas as pd
import numpy as np
import joblib
import warnings
import difflib
import os

# --- Load Model and Data ---
# Model and CSV paths
src_dir = os.path.dirname(os.path.abspath(__file__))
data_dir = os.path.join(src_dir, "..", "data")
os.makedirs(data_dir, exist_ok=True)
model_path = os.path.join(data_dir, "match_predictor.pkl")
csv_path = os.path.join(data_dir, "cleaned_data.csv")
# Load the model and data
reg = joblib.load(model_path)
df = pd.read_csv(csv_path)
warnings.filterwarnings("ignore")
df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

# --- Team Validation ---
all_teams = sorted(set(df["HomeTeam"]).union(set(df["AwayTeam"])))


def validate_team(input_name):
    matches = difflib.get_close_matches(input_name, all_teams, n=1, cutoff=0.6)
    return matches[0] if matches else None


# --- Team Stats ---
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


# --- Probability Estimation ---
def goal_diff_to_probs(home_goals, away_goals):
    diff = home_goals - away_goals
    draw_prob = np.exp(-abs(diff))
    home_prob = 1 / (1 + np.exp(-diff)) * (1 - draw_prob)
    away_prob = 1 - home_prob - draw_prob
    return round(home_prob, 2), round(draw_prob, 2), round(away_prob, 2)


# --- Prediction Function ---
def predict_match(home_team, away_team):
    home_avg = get_team_stats(home_team, is_home=True)
    away_avg = get_team_stats(away_team, is_home=False)

    if home_avg is None or away_avg is None:
        return None

    match_features = pd.concat([home_avg, away_avg]).values.reshape(1, -1)
    stat_preds = reg.predict(match_features)[0]

    home_goals, away_goals = stat_preds[0], stat_preds[1]
    home_prob, draw_prob, away_prob = goal_diff_to_probs(home_goals, away_goals)

    if draw_prob >= home_prob and draw_prob >= away_prob:
        derived_result = "Draw"
    elif home_prob > away_prob:
        derived_result = "Home Win"
    else:
        derived_result = "Away Win"

    result = (
        f"{home_team} vs {away_team}\n"
        f"Final Predicted Result: {derived_result}\n"
        f"Estimated Probabilities — Home Win: {home_prob}, Draw: {draw_prob}, Away Win: {away_prob}\n"
        f"Predicted Match Stats:\n"
        f"- Home Goals: {home_goals:.1f}, Away Goals: {away_goals:.1f}\n"
        f"- Home Shots on Target: {stat_preds[2]:.1f}, Away Shots on Target: {stat_preds[3]:.1f}\n"
        f"- Home Fouls: {stat_preds[4]:.1f}, Away Fouls: {stat_preds[5]:.1f}\n"
        f"- Home Corners: {stat_preds[6]:.1f}, Away Corners: {stat_preds[7]:.1f}\n"
        f"- Home Yellow Cards: {stat_preds[8]:.1f}, Away Yellow Cards: {stat_preds[9]:.1f}\n"
        f"- Home Red Cards: {stat_preds[10]:.1f}, Away Red Cards: {stat_preds[11]:.1f}"
    )
    return result
