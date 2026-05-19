import requests


def get_premier_league_standings():
    url = "https://site.api.espn.com/apis/v2/sports/soccer/eng.1/standings"
    data = requests.get(url).json()

    standings = []
    for team in data["children"][0]["standings"]["entries"]:
        name = team["team"]["displayName"]
        stats = {
            s["name"]: s.get("value", s.get("displayValue")) for s in team["stats"]
        }
        standings.append(
            [
                name,
                stats.get("gamesPlayed"),
                stats.get("wins"),
                stats.get("ties"),
                stats.get("losses"),
                stats.get("pointsFor"),  # Goals For (GF)
                stats.get("pointsAgainst"),  # Goals Against (GA)
                stats.get("pointDifferential"),  # Goal Difference (GD)
                stats.get("points"),
            ]
        )

    return standings
