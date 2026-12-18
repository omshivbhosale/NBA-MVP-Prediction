"""Feature engineering shared by tune_hyperparameters.py and notebooks 03 and 04."""
import numpy as np

NOT_FEATURES = ["Player", "Team", "Pos", "Year", "Pts Won", "Pts Max", "Share"]
ERA_COLS = ["PTS", "AST", "TRB", "STL", "BLK", "W/L%", "MP", "FG%"]
RANK_COLS = ["PTS", "AST", "TRB", "W/L%", "SRS", "production", "production_total"]


def add_features(stats):
    """Return (stats with all features, list of feature names).

    `stats` must hold every season from 1991 up to the newest one being predicted, because the
    voting-history features look back. They only ever use EARLIER seasons, never the current one.
    """
    df = stats.copy()
    by_year = df.groupby("Year")

    # 1. Era-normalized stats: 2.0 = twice that season's league average
    for col in ERA_COLS:
        df[f"{col}_R"] = df[col] / by_year[col].transform("mean")

    # 2. Standing within the season: voters compare players with each other, not with a fixed scale
    df["production"] = (df["PTS"] + 1.2 * df["TRB"] + 1.5 * df["AST"]
                        + 2 * df["STL"] + 2 * df["BLK"] - df["TOV"])
    df["production_total"] = df["production"] * df["G"]
    attempts = 2 * (df["FGA"] + 0.44 * df["FTA"])
    df["true_shooting"] = (df["PTS"] / attempts.replace(0, np.nan)).fillna(0)
    df["production_x_wins"] = df["production"] * df["W/L%"]
    for col in RANK_COLS + ["production_x_wins"]:
        df[f"{col}_rank"] = df.groupby("Year")[col].rank(ascending=False, method="min")
    team_max = df.groupby(["Year", "Team"])["production_total"].transform("max")
    df["best_on_team"] = (df["production_total"] == team_max).astype(int)

    # 3. MVP voting history, from earlier seasons only
    votes = df.groupby(["Player", "Year"])["Share"].max().reset_index().sort_values(["Player", "Year"])
    votes["won"] = (votes["Share"] == votes.groupby("Year")["Share"].transform("max")).astype(int)
    for lag in (1, 2):
        past = votes[["Player", "Year", "Share", "won"]].copy()
        past["Year"] += lag
        past.columns = ["Player", "Year", f"share_{lag}y_ago", f"won_{lag}y_ago"]
        votes = votes.merge(past, on=["Player", "Year"], how="left")
    votes["best_past_share"] = votes.groupby("Player")["Share"].transform(lambda s: s.shift().cummax())
    votes["past_mvps"] = votes.groupby("Player")["won"].transform(lambda s: s.shift().cumsum())
    history = ["share_1y_ago", "won_1y_ago", "share_2y_ago", "won_2y_ago", "best_past_share", "past_mvps"]
    df = df.merge(votes[["Player", "Year"] + history].fillna(0), on=["Player", "Year"], how="left")

    return df, [c for c in df.columns if c not in NOT_FEATURES]
