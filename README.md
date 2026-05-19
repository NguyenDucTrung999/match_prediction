# Premier League Match Predictor

A machine learning app for predicting English Premier League match outcomes using historical match data.

## Installation

1. Install requirements:

```
pip install -r requirements.txt
```

2. Run the application:

```
python main.py
```

## Usage

1. Select a match from the right panel by clicking on it, or manually enter team names in the input fields.
2. Click "Predict Match" to see the prediction results in the output area.
3. The application will display win/draw probabilities and predicted match stats.
4. (Optional) After you run `main.py` for the first time, you can run `plot/predicted_vs_result.py` to show the plot of Predicted vs Actual Goals (Last 50 Matches)

## Features

- Modern customtkinter UI with dark mode
- Detailed match prediction statistics
- Current EPL Standings
- User-friendly interface with three-panel layout
