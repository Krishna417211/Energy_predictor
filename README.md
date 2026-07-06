# ⚡ Energy Predictor API

Predict household **energy consumption** from three simple readings — active power,
current intensity, and the hour of day — over a clean, documented **FastAPI** service.

This repository started life as a single Jupyter notebook
(`Predicting_the_Energy_.ipynb`). It has been refactored into a proper, reproducible
Python project with a trained model that ships **ready to run** — clone it, install,
and the API works immediately. No dataset download required just to make predictions.

---

## ✨ Highlights

- 🚀 **Production-style FastAPI** with automatic, interactive docs at `/docs`.
- 📦 **Pre-trained model committed** (`models/energy_model.joblib`, 4 KB) — usable out of the box.
- 🔁 **Fully reproducible** — one command re-downloads the dataset and retrains.
- 🧱 **Clean package layout** — data, model, training, and serving cleanly separated.
- ✅ **Typed & validated** requests/responses via Pydantic (bad input → `422`, not a crash).
- 📓 **Original notebook preserved** and also converted to a runnable `.py` pipeline.

---

## 🗂️ Project structure

```
Energy_predictor/
├─ Predicting_the_Energy_.ipynb     # original notebook (unchanged)
├─ src/energy_predictor/
│   ├─ data.py         # download + clean the UCI dataset (auto-fetch)
│   ├─ pipeline.py     # faithful .py conversion of the full notebook
│   ├─ train.py        # trains the serving model -> models/energy_model.joblib
│   └─ model.py        # feature contract + load/predict helper
├─ app/
│   ├─ main.py         # FastAPI app: /predict, /predict/batch, /health, /model/info
│   └─ schemas.py      # Pydantic request/response models
├─ models/energy_model.joblib       # pre-trained artifact (committed)
├─ requirements.txt
└─ README.md
```

---

## 🚀 Quickstart (2 minutes)

```bash
# 1. Clone
git clone https://github.com/Krishna417211/Energy_predictor.git
cd Energy_predictor

# 2. Install dependencies (a virtualenv is recommended)
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 3. Run the API (the pre-trained model is already included)
uvicorn app.main:app --reload
```

Now open **http://127.0.0.1:8000/docs** — you get a full interactive Swagger UI where
you can try the model in your browser.

---

## 📡 API reference

| Method | Path             | Description                                  |
|--------|------------------|----------------------------------------------|
| `GET`  | `/`              | Service info + links                         |
| `GET`  | `/health`        | Liveness + whether the model is loaded       |
| `GET`  | `/model/info`    | Model version, training date, metrics        |
| `POST` | `/predict`       | Predict for a single reading                 |
| `POST` | `/predict/batch` | Predict for many readings at once            |

### Predict — request body

| Field                 | Type  | Range | Meaning                                   |
|-----------------------|-------|-------|-------------------------------------------|
| `global_active_power` | float | ≥ 0   | Global minute-averaged active power (kW)  |
| `global_intensity`    | float | ≥ 0   | Global minute-averaged current (amperes)  |
| `hour`                | int   | 0–23  | Hour of day of the reading                |

### Example — `curl`

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"global_active_power": 2.5, "global_intensity": 10.4, "hour": 18}'
```

```json
{ "energy_consumed": 45.0, "unit": "kWh", "model_version": "1.0.0" }
```

### Example — Python

```python
import requests

r = requests.post(
    "http://127.0.0.1:8000/predict",
    json={"global_active_power": 2.5, "global_intensity": 10.4, "hour": 18},
)
print(r.json())   # {'energy_consumed': 45.0, 'unit': 'kWh', 'model_version': '1.0.0'}
```

### Example — batch

```bash
curl -X POST http://127.0.0.1:8000/predict/batch \
  -H "Content-Type: application/json" \
  -d '{"items":[
        {"global_active_power":1.2,"global_intensity":5.0,"hour":9},
        {"global_active_power":3.0,"global_intensity":13.0,"hour":20}
      ]}'
```

---

## 🧠 The model

The final model from the notebook, packaged as a single scikit-learn pipeline:

```
[Global_active_power, Hour, Global_active_power×Global_intensity, Global_intensity²]
        │
   StandardScaler ──▶ PolynomialFeatures(degree=2) ──▶ LinearRegression
```

**Dataset:** [UCI Individual household electric power consumption](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption)
(≈ 2.07 M readings, 2006–2010), also mirrored on
[Kaggle](https://www.kaggle.com/datasets/uciml/electric-power-consumption-data-set).
It is **downloaded automatically** the first time you train — you don't need a Kaggle
account or an API key.

### ⚠️ Honest note on accuracy

The notebook defines the target as `Energy_Consumed = Global_active_power × Hour`, and
those same variables are also model inputs. The polynomial pipeline therefore
reconstructs the target almost exactly (**R² ≈ 1.0**). That is a property of how the
label was constructed (a form of *target leakage*), **not** evidence of real
forecasting skill. The project is faithful to the notebook; if you want a genuine
forecasting benchmark, redefine the target as a real future measurement and retrain.

---

## 🔁 Reproduce / retrain

```bash
# From the repo root, with dependencies installed:
PYTHONPATH=src python -m energy_predictor.train      # re-download + retrain the API model
PYTHONPATH=src python -m energy_predictor.pipeline   # run the full notebook analysis (RFE, Lasso, CV)
```

`train.py` writes a fresh `models/energy_model.joblib`; the running API loads it on startup.

---

## 🛠️ Tech stack

FastAPI · Uvicorn · scikit-learn · pandas · NumPy · Pydantic · joblib

_Refactored from a notebook into a runnable, shareable API. Contributions welcome._
