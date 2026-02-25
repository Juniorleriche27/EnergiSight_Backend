from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "final_models"

ENERGY_META_PATH = MODELS_DIR / "energie_final_v2_nonlog_metadata.json"
CO2_META_PATH = MODELS_DIR / "co2_final_v2_nonlog_metadata.json"


class ModelBundle:
    def __init__(self, meta_path: Path) -> None:
        self.meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self.num_cols = self.meta["num_used"]
        self.cat_cols = self.meta["cat_used"]
        self.feature_cols = self.num_cols + self.cat_cols

        booster_file = self.meta["booster_file"].replace("\\", "/")
        preproc_file = self.meta["preprocessor_file"].replace("\\", "/")

        booster_path = BASE_DIR / booster_file
        preproc_path = BASE_DIR / preproc_file

        self.booster = xgb.Booster()
        self.booster.load_model(str(booster_path))
        self.preprocessor = joblib.load(preproc_path)

    def _normalize_record(self, payload: dict[str, Any]) -> dict[str, Any]:
        row: dict[str, Any] = {}

        for col in self.num_cols:
            val = payload.get(col, None)
            if val in ("", "null"):
                val = None
            row[col] = np.nan if val is None else float(val)

        for col in self.cat_cols:
            val = payload.get(col, None)
            if val is None:
                row[col] = None
            else:
                text = str(val).strip()
                row[col] = text if text else None

        return row

    def predict_one(self, payload: dict[str, Any]) -> float:
        row = self._normalize_record(payload)
        X = pd.DataFrame([row], columns=self.feature_cols)
        Xp = self.preprocessor.transform(X)
        pred = float(self.booster.predict(xgb.DMatrix(Xp))[0])
        return max(pred, 0.0)


energy_model = ModelBundle(ENERGY_META_PATH)
co2_model = ModelBundle(CO2_META_PATH)

app = FastAPI(title="Phase2 Energy/CO2 API", version="1.0.0")

# Comma-separated list, e.g. "https://my-app.vercel.app,https://my-app-git-main.vercel.app"
origins_env = os.getenv("ALLOWED_ORIGINS", "*")
allowed_origins = [origin.strip() for origin in origins_env.split(",") if origin.strip()]
allow_all_origins = len(allowed_origins) == 1 and allowed_origins[0] == "*"

# For wildcard mode, credentials must be false in browsers.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"] if allow_all_origins else allowed_origins,
    allow_credentials=not allow_all_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def root() -> dict[str, str]:
    return {"status": "ok", "message": "Phase2 API running"}


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/sample-input")
def sample_input() -> dict[str, Any]:
    example = {
        "DataYear": 2016,
        "CouncilDistrictCode": 7,
        "Latitude": 47.61,
        "Longitude": -122.33,
        "NumberofBuildings": 1,
        "NumberofFloors": 12,
        "PropertyGFATotal": 180000,
        "PropertyGFAParking": 20000,
        "LargestPropertyUseTypeGFA": 130000,
        "SecondLargestPropertyUseTypeGFA": 30000,
        "ENERGYSTARScore": 72,
        "HasSecondProperty": 1,
        "BuildingAge": 28,
        "GFA_per_floor": 15000,
        "Floors_is_zero": 0,
        "BuildingType": "NonResidential",
        "PrimaryPropertyType": "Office",
        "Neighborhood": "DOWNTOWN",
        "LargestPropertyUseType": "Office",
        "SecondLargestPropertyUseType": "Parking",
        "ComplianceStatus": "Compliant",
    }
    return {
        "required_features": energy_model.feature_cols,
        "example": example,
    }


@app.post("/predict/energy")
def predict_energy(payload: dict[str, Any]) -> dict[str, float]:
    try:
        pred = energy_model.predict_one(payload)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=f"Prediction error (energy): {exc}")
    return {"energy_kbtu": pred}


@app.post("/predict/co2")
def predict_co2(payload: dict[str, Any]) -> dict[str, float]:
    try:
        pred = co2_model.predict_one(payload)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=f"Prediction error (co2): {exc}")
    return {"co2_tons": pred}


@app.post("/predict/both")
def predict_both(payload: dict[str, Any]) -> dict[str, float]:
    try:
        energy = energy_model.predict_one(payload)
        co2 = co2_model.predict_one(payload)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=f"Prediction error: {exc}")
    return {
        "energy_kbtu": energy,
        "co2_tons": co2,
    }
