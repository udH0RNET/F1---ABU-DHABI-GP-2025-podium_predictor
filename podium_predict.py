import fastf1
import pandas as pd
import numpy as np
import requests
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
import matplotlib.pyplot as plt
from sklearn.impute import SimpleImputer
from xgboost import XGBRegressor

import os
os.makedirs("f1_cache", exist_ok=True)

fastf1.Cache.enable_cache("f1_cache")

# enable fastf1 cache
fastf1.Cache.enable_cache("f1_cache")

# -------------------------
# 1) LOAD A SINGLE RACE: Qatar GP (2024)
# -------------------------
# NOTE: you used round 24 earlier — keep that if it corresponds to Qatar in your fastf1 dataset.
# If not, replace the round number with the correct Qatar round (e.g. 24).
session_2024 = fastf1.get_session(2024, 24, "R")
session_2024.load()

# select columns and drop NaNs
laps_2024 = session_2024.laps[["Driver", "LapTime", "Sector1Time", "Sector2Time", "Sector3Time"]].copy()
laps_2024.dropna(inplace=True)

# convert times to seconds (create new columns)
for col in ["LapTime", "Sector1Time", "Sector2Time", "Sector3Time"]:
    laps_2024[f"{col} (s)"] = laps_2024[col].dt.total_seconds()

# aggregate sector times by driver (means across all laps in that one race)
sector_times_2024 = laps_2024.groupby("Driver").agg({
    "Sector1Time (s)": "mean",
    "Sector2Time (s)": "mean",
    "Sector3Time (s)": "mean"
}).reset_index()

sector_times_2024["TotalSectorTime (s)"] = (
    sector_times_2024["Sector1Time (s)"] +
    sector_times_2024["Sector2Time (s)"] +
    sector_times_2024["Sector3Time (s)"]
)

# -------------------------
# 2) CLEAN AIR RACE PACE (manually provided)
# -------------------------
clean_air_race_pace = {
    "VER": 93.191067, "HAM": 94.020622, "LEC": 93.418667, "NOR": 93.428600, "ALO": 94.784333,
    "PIA": 93.232111, "RUS": 93.833378, "SAI": 94.497444, "STR": 95.318250, "HUL": 95.345455,
    "OCO": 95.682128
}

# -------------------------
# 3) QUALIFYING DATA (Abu Dhabi 2025) — kept from your example
# -------------------------
qualifying_2025 = pd.DataFrame({
    "Driver": ["RUS", "VER", "PIA", "NOR", "HAM", "LEC", "ALO", "HUL", "ALB", "SAI", "STR", "OCO", "GAS"],
    "QualifyingTime (s)": [
        82.645,  # RUS
        82.207,  # VER
        82.437,  # PIA
        82.408,  # NOR
        83.394,  # HAM
        82.730,  # LEC
        82.902,  # ALO
        83.450,  # HUL
        83.416,  # ALB
        83.042,  # SAI
        83.097,  # STR
        82.913,  # OCO
        83.468   # GAS
    ]
})

# map clean air pace into qualifying df
qualifying_2025["CleanAirRacePace (s)"] = qualifying_2025["Driver"].map(clean_air_race_pace)

# Add a default WetPerformanceFactor so the code does not crash if heavy rain branch triggers
# (You may tune this per-driver or per-team later)
qualifying_2025["WetPerformanceFactor"] = 1.05  # multiply quali time by this if heavy wet conditions

# -------------------------
# 4) WEATHER (OpenWeatherMap) — optional, requires API_KEY
# -------------------------
API_KEY = ""  # <-- set your OpenWeatherMap API key here if you want weather-based adjustments
lat, lon = 24.4672, 54.6031   # Abu Dhabi coordinates
weather_url = f"http://api.openweathermap.org/data/2.5/forecast?lat={lat}&lon={lon}&appid={API_KEY}&units=metric"

rain_probability = 0.0
temperature = 20.0

try:
    if API_KEY:
        response = requests.get(weather_url, timeout=10)
        if response.ok:
            weather_data = response.json()
            # pick a forecast time — adjust to the expected session time if needed
            forecast_time = "2025-12-07 13:00:00"
            forecast_data = next((f for f in weather_data.get("list", []) if f.get("dt_txt") == forecast_time), None)
            if forecast_data:
                rain_probability = forecast_data.get("pop", 0.0)
                temperature = forecast_data.get("main", {}).get("temp", 20.0)
except Exception:
    # network errors or missing API key — fall back to defaults above
    pass

# apply simple wet adjustment only if strong rain probability
if rain_probability >= 0.75:
    qualifying_2025["QualifyingTime"] = qualifying_2025["QualifyingTime (s)"] * qualifying_2025["WetPerformanceFactor"]
else:
    qualifying_2025["QualifyingTime"] = qualifying_2025["QualifyingTime (s)"]

# -------------------------
# 5) TEAM DATA (constructor performance mapping)
# -------------------------
team_points = {
    "McLaren": 800, "Mercedes": 459, "Red Bull": 426, "Williams": 137, "Ferrari": 382,
    "Haas": 73, "Aston Martin": 80, "Kick Sauber": 68, "Racing Bulls": 92, "Alpine": 22
}

max_points = max(team_points.values())
team_performance_score = {team: points / max_points for team, points in team_points.items()}

driver_to_team = {
    "VER": "Red Bull", "NOR": "McLaren", "PIA": "McLaren", "LEC": "Ferrari", "RUS": "Mercedes",
    "HAM": "Ferrari", "GAS": "Alpine", "ALO": "Aston Martin", "TSU": "Racing Bulls",
    "SAI": "Williams", "HUL": "Kick Sauber", "OCO": "Alpine", "STR": "Aston Martin"
}

qualifying_2025["Team"] = qualifying_2025["Driver"].map(driver_to_team)
qualifying_2025["TeamPerformanceScore"] = qualifying_2025["Team"].map(team_performance_score)

# -------------------------
# 6) MERGE: qualifying (Abu Dhabi) with Qatar sector times (TRAIN ON QATAR ONLY)
# -------------------------
# Merge by driver code — sector_times_2024 'Driver' uses fastf1 Driver objects as index; ensure same code mapping
# sector_times_2024 Driver values are Driver objects; convert to abbreviation string for merging
sector_times_2024["Driver"] = sector_times_2024["Driver"].apply(lambda d: d.abbreviation if hasattr(d, "abbreviation") else str(d))

merged_data = qualifying_2025.merge(
    sector_times_2024[["Driver", "TotalSectorTime (s)"]],
    on="Driver",
    how="left"
)

merged_data["RainProbability"] = rain_probability
merged_data["Temperature"] = temperature
merged_data["QualifyingTime"] = merged_data["QualifyingTime"]

# keep only drivers that are present in Qatar race laps (training set drivers)
valid_drivers = merged_data["Driver"].isin(laps_2024["Driver"].apply(lambda d: d.abbreviation if hasattr(d, "abbreviation") else str(d)).unique())
merged_data = merged_data[valid_drivers].copy()

# -------------------------
# 7) FEATURES (X) and TARGET (y)
#    TRAIN using ONLY Qatar GP aggregated lap times (average lap time per driver in that single race)
# -------------------------
X = merged_data[[
    "QualifyingTime", "RainProbability", "Temperature", "TeamPerformanceScore",
    "CleanAirRacePace (s)"
]]

# target: average lap time (s) from the Qatar race (single-race training)
y = laps_2024.groupby(laps_2024["Driver"].apply(lambda d: d.abbreviation if hasattr(d, "abbreviation") else str(d)))["LapTime (s)"].mean()
y = y.reindex(merged_data["Driver"]).reset_index(drop=True)

# If any NaNs remain in X (e.g., missing TotalSectorTime), impute
imputer = SimpleImputer(strategy="median")
X_imputed = imputer.fit_transform(X)

# -------------------------
# 8) TRAIN-TEST SPLIT (small sample — keep test_size small)
# -------------------------
X_train, X_test, y_train, y_test = train_test_split(X_imputed, y, test_size=0.1, random_state=39)

# -------------------------
# 9) TRAIN XGBoost (same hyperparameters you used)
# -------------------------
model = XGBRegressor(
    n_estimators=300,
    learning_rate=0.9,
    max_depth=3,
    random_state=39,
    monotone_constraints='(1, 0, 0, -1, -1)'
)
model.fit(X_train, y_train)

# Predict for all merged drivers
merged_data["PredictedRaceTime (s)"] = model.predict(X_imputed)

# -------------------------
# 10) RANK & OUTPUT
# -------------------------
final_results = merged_data.sort_values(by=["PredictedRaceTime (s)", "QualifyingTime"]).reset_index(drop=True)
print(final_results[["Driver", "PredictedRaceTime (s)"]])

# print top 3 (or top 8 like you did)
podium = final_results.loc[:7, ["Driver", "PredictedRaceTime (s)"]]
print("\n🏆 Predicted in the Top 3 🏆")
if len(podium) >= 3:
    print(f"🥇 P1: {podium.iloc[0]['Driver']}")
    print(f"🥈 P2: {podium.iloc[1]['Driver']}")
    print(f"🥉 P3: {podium.iloc[2]['Driver']}")
else:
    print("Not enough drivers in the merged dataset to show top 3.")

# evaluate model error on test split
y_pred = model.predict(X_test)
print(f"Model Error (MAE): {mean_absolute_error(y_test, y_pred):.2f} seconds")

# -------------------------
# 11) PLOT feature importances
# -------------------------
feature_importance = model.feature_importances_
features = ["QualifyingTime", "RainProbability", "Temperature", "TeamPerformanceScore", "CleanAirRacePace (s)"]

plt.figure(figsize=(8,5))
plt.barh(features, feature_importance, color='skyblue')
plt.xlabel("Importance")
plt.title("Feature Importance in Race Time Prediction (trained on Qatar GP 2024)")
plt.tight_layout()
plt.show()
