"""Home energy predictor: estimates appliance energy use from time of day and lighting.

The test uses the last 20% of days, so the model never sees the future.
Usage: python energy_predictor.py [energy-training.csv]
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error

URL = "https://raw.githubusercontent.com/cedizone/EnergyUseage/main/energy-training.csv"


def main(path):
    data = pd.read_csv(path, encoding="utf-8-sig")
    data["when"] = pd.to_datetime(data[["Year", "Month", "Day"]]) + pd.to_timedelta(data["Hours"], unit="h")
    data["weekday"] = data["when"].dt.dayofweek
    data = data.sort_values(["when", "Minutes"])
    days = data["when"].dt.normalize()
    cutoff = days.drop_duplicates().iloc[int(days.nunique() * 0.8)]
    # Room temperatures drift with the seasons, and using them made the model worse on later days.
    features = ["Hours", "Minutes", "weekday", "lights"]
    train, test = data[days < cutoff], data[days >= cutoff]

    model = HistGradientBoostingRegressor(loss="absolute_error", learning_rate=0.05,
                                          max_leaf_nodes=15, min_samples_leaf=60, random_state=0)
    model.fit(train[features], train["Appliances"])
    guess = model.predict(test[features])
    by_hour = train.groupby("Hours")["Appliances"].median()
    baseline = test["Hours"].map(by_hour)
    print(f"training rows {len(train):,}, test rows {len(test):,}")
    print(f"typical error, model:              {mean_absolute_error(test['Appliances'], guess):.1f} Wh")
    print(f"typical error, usual for the hour: {mean_absolute_error(test['Appliances'], baseline):.1f} Wh")

    plt.figure(figsize=(10, 5.6))
    hours = test.assign(guess=guess).groupby("Hours")[["Appliances", "guess"]].median()
    plt.plot(hours.index, hours["Appliances"], label="Actual", linewidth=2.5)
    plt.plot(hours.index, hours["guess"], label="Predicted", linewidth=2.5, linestyle="--")
    plt.title("Appliance energy by hour, on days the model never saw")
    plt.xlabel("Hour of day")
    plt.ylabel("Median use per 10 minutes (Wh)")
    plt.legend()
    plt.tight_layout()
    plt.savefig("energy_predictor.png", dpi=120)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else URL)
