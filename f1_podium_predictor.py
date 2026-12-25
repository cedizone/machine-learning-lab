"""F1 podium predictor: estimates each driver's chance of a top-three finish.

Uses only what is known before the race starts: grid position and recent form.
Trains on earlier seasons and tests on the latest ones.
Usage: python f1_podium_predictor.py [folder with races.csv and results.csv]
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

URL = "https://raw.githubusercontent.com/cedizone/F1_world_championship/main"
FEATURES = ["start", "driver_form", "team_form"]


def load(folder):
    races = pd.read_csv(f"{folder}/races.csv")[["raceId", "year", "round"]]
    data = pd.read_csv(f"{folder}/results.csv").merge(races, on="raceId")
    data = data[data["year"] >= 2010].sort_values(["year", "round"])
    data["podium"] = (data["positionOrder"] <= 3).astype(int)
    data["start"] = data["grid"].replace(0, 22)  # 0 means a pit lane start
    # Average of earlier races only. shift() keeps the current race out.
    data["driver_form"] = data.groupby("driverId")["podium"].transform(lambda s: s.shift().rolling(5, 1).mean())
    team = data.groupby(["constructorId", "year", "round"])["podium"].mean().reset_index()
    team["team_form"] = team.groupby("constructorId")["podium"].transform(lambda s: s.shift().rolling(5, 1).mean())
    data = data.merge(team.drop(columns="podium"), on=["constructorId", "year", "round"])
    return data.fillna({"driver_form": 0, "team_form": 0})


def top3_hits(data, column, largest):
    picks = data.sort_values(column, ascending=not largest).groupby("raceId").head(3)
    return picks["podium"].mean()


def main(folder):
    data = load(folder)
    split = data["year"].max() - 1
    train, test = data[data["year"] < split], data[data["year"] >= split].copy()
    model = make_pipeline(StandardScaler(), LogisticRegression()).fit(train[FEATURES], train["podium"])
    test["chance"] = model.predict_proba(test[FEATURES])[:, 1]
    print(f"trained on 2010-{split - 1}, tested on {split}-{data['year'].max()} ({test['raceId'].nunique()} races)")
    print(f"ROC-AUC: {roc_auc_score(test['podium'], test['chance']):.3f}")
    print(f"podium places picked correctly, model:           {top3_hits(test, 'chance', True):.1%}")
    print(f"podium places picked correctly, first 3 on grid: {top3_hits(test, 'start', False):.1%}")

    chance = test[test["start"] <= 20].groupby("start")[["podium", "chance"]].mean()
    plt.figure(figsize=(10, 5.6))
    plt.bar(chance.index, chance["podium"] * 100, color="#c9d6e8", label="Actual")
    plt.plot(chance.index, chance["chance"] * 100, "o-", color="#c0392b", label="Predicted")
    plt.title("Chance of a podium by starting position")
    plt.xlabel("Starting position")
    plt.ylabel("Podium finishes (%)")
    plt.legend()
    plt.tight_layout()
    plt.savefig("f1_podium_predictor.png", dpi=120)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else URL)
