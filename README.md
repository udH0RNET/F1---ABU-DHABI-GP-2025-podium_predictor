# 2025 F1 Podium Predictor — Abu Dhabi Grand Prix  
Predicting the **top-3 finishers** of the 2025 Abu Dhabi GP using historic Formula 1 timing data from **FastF1** and a supervised machine-learning pipeline (XGBoost).

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)]()
[![FastF1](https://img.shields.io/badge/FastF1-API-orange.svg)]()
[![XGBoost](https://img.shields.io/badge/Model-XGBoost-green.svg)]()
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)]()

---

## 📌 Overview
This project collects multi-season Formula 1 timing data (2021–2024), engineers performance features for every driver in every event, trains an **XGBoost binary classifier**, and produces **podium probability rankings** for the **2025 Abu Dhabi Grand Prix**.  
It serves as a reproducible baseline that can be expanded with more advanced features, telemetry, race strategy modeling, and improved ranking algorithms.

---

## 📁 Repository Structure
├── predict_podium.py # Main ML pipeline (train → predict → save CSV)
├── predict_abudhabi_podium.ipynb # Notebook version
├── requirements.txt # Python dependencies
├── README.md # Documentation
├── .gitignore
└── cache/ # FastF1 cache (auto-created, ignored)


## ⚙️ Setup

### 1️⃣ Clone repository
```bash
git clone https://github.com/YOUR_USERNAME/f1-podium-predictor.git
cd f1-podium-predictor
```
### 2️⃣ Create a virtual environment
```bash
python -m venv .venv
```
Activate it:

Windows:
```bash
.\.venv\Scripts\Activate.ps1
```

macOS / Linux:
```bash
source .venv/bin/activate
```

### 3️⃣ Install dependencies
```bash
pip install -r requirements.txt
```

### 4️⃣ Enable FastF1 cache
```bash
import fastf1
fastf1.Cache.enable_cache("cache")
```

### ▶️ Running the Pipeline

Execute:
```bash
python predict_podium.py
```

This will:
1. Download 2021–2024 F1 timing data (Qualifying + FP sessions + Race results)
2. Build features per driver
3. Train an XGBoost model
4. Load 2025 Abu Dhabi GP weekend data
5. Predict podium probabilities
6. Save output to:
```bash
predictions_abudhabi_2025.csv
```

📊 Example Output (CSV) :
```bash
DriverCode,Team,PodiumProb
VER,Red Bull,0.84
PIA,McLaren,0.62
NOR,McLaren,0.55
ALO,Aston Martin,0.21
...
```

## 🔍 Methodology
| Feature             | Description                |
| ------------------- | -------------------------- |
| QualiPosition       | Final qualifying position  |
| QualiBestLap_sec    | Best qualifying lap time   |
| FP1/FP2/FP3 BestLap | Best practice session laps |
| Team_enc            | Encoded constructor        |

Target

Binary podium flag:
```bash
1 → Driver finished top-3  
0 → Driver did not finish top-3
```

### Model
XGBoost classifier with:
-binary:logistic
-200 boosting rounds
-AUC-based evaluation

## 📈 Evaluation

During training, the script outputs:
```bash
Validation AUC: 0.79
Validation Accuracy: 0.82
```
(Results vary depending on available FastF1 data.)

## 🧪 Possible Improvements

Telemetry (speed traps, sectors)
Tyre strategy modeling
Safety car probability features
Weather-based performance modifiers
Ranking models (pairwise, ordinal regression)
Hyperparameter tuning (Optuna)

## ⚠️ Limitations

FastF1 data availability varies per season.
Driver lineup changes require careful mapping across years.
This baseline predicts podium probability only, not full race order.
No pit stop strategy modeling in this version.

## 🤝 Contributing

Pull requests and issues welcome.
Fork the repo
Create a branch
Commit changes
Open a PR

## 📜 License

Released under the MIT License.

## 🙌 Credits

Built using FastF1 → https://github.com/theOehrly/Fast-F1
Model built with XGBoost
Repository created by YOUR NAME

## ⭐ Support

If you find this useful, please star the repository!