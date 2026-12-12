"""
ensemble_ml_model.py
Ensemble Model A: Combines 4 Machine Learning models into a unified ensemble
for Strava / IoT Human Activity Recognition (HAR) telemetry, with built-in
dataset loading (public or combined private/named folder) and telemetry analytics.
"""

from __future__ import annotations

import glob
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import (
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    IsolationForest,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler

FEATURE_COLUMNS: List[str] = [
    "distance_km",
    "moving_time_min",
    "speed_kmh",
    "max_speed_kmh",
    "elevation_gain_m",
    "pace_min_per_km",
    "vertical_rate_m_per_hr",
    "elev_per_km",
    "elapsed_to_moving_ratio",
]

DEFAULT_PUBLIC_DIRS: List[str] = ["Public dataset", "public_folder"]
DEFAULT_PRIVATE_DIRS: List[str] = ["Private dataset", "private_folder"]


def resolve_dataset_folder(choice: str, custom_dir: Optional[str] = None) -> str:
    """Resolve folder path for 'public' or 'private' (supporting spaced or underscore folder names)."""
    if custom_dir and os.path.isdir(custom_dir):
        return custom_dir
    norm = choice.strip().lower()
    candidates = DEFAULT_PUBLIC_DIRS if norm in {"public", "pub"} else DEFAULT_PRIVATE_DIRS
    for c in candidates:
        if os.path.isdir(c):
            return c
    raise FileNotFoundError(f"Could not find folder for '{choice}'. Tried: {candidates}")


def list_excel_files(folder_path: str) -> List[str]:
    if not os.path.isdir(folder_path):
        raise FileNotFoundError(f"Folder not found: {folder_path}")
    files = sorted(
        f for f in glob.glob(os.path.join(folder_path, "*"))
        if f.lower().endswith((".xlsx", ".xls")) and not os.path.basename(f).startswith("~$")
    )
    if not files:
        raise FileNotFoundError(f"No Excel files found in '{folder_path}'")
    return files


def parse_pace_to_min_per_km(val) -> float:
    """Convert Strava pace strings like '4:15' (min:sec/km) or numeric values to float min/km."""
    if pd.isna(val):
        return np.nan
    if isinstance(val, (int, float, np.number)):
        v = float(val)
        return v if np.isfinite(v) and v > 0 else np.nan
    s = str(val).strip()
    if not s or s.lower() in {"nan", "none", "-", "n/a", "inf"}:
        return np.nan
    if ":" in s:
        parts = s.split(":")
        try:
            mins = float(parts[0])
            secs = float(parts[1]) if len(parts) > 1 else 0.0
            total = mins + secs / 60.0
            return total if total > 0 else np.nan
        except ValueError:
            return np.nan
    try:
        v = float(s)
        return v if np.isfinite(v) and v > 0 else np.nan
    except ValueError:
        return np.nan


def standardize_strava_dataframe(df: pd.DataFrame, dataset_label: str = "dataset") -> pd.DataFrame:
    """
    Normalize either the Public Strava schema (meters, seconds, m/s) or the
    Named/Private Strava schema (km, min, km/h) into a unified analytical schema.
    """
    out = df.copy()
    out["dataset_source"] = dataset_label

    if "start_date_local" in out.columns:
        dt = pd.to_datetime(out["start_date_local"], errors="coerce")
    elif "start_date" in out.columns:
        dt = pd.to_datetime(out["start_date"], errors="coerce")
    elif "Date" in out.columns:
        dt = pd.to_datetime(out["Date"], errors="coerce")
    else:
        dt = pd.Series(pd.NaT, index=out.index)
    out["timestamp"] = dt

    if "Activity type" in out.columns:
        raw_type = out["Activity type"].astype(str).str.strip()
    elif "sport_type" in out.columns:
        raw_type = out["sport_type"].astype(str).str.strip()
    elif "type" in out.columns:
        raw_type = out["type"].astype(str).str.strip()
    else:
        raw_type = pd.Series(["Unknown"] * len(out), index=out.index)
    out["raw_activity_type"] = raw_type.replace({"": "Unknown", "nan": "Unknown"})

    if "Distance (km)" in out.columns:
        out["distance_km"] = pd.to_numeric(out["Distance (km)"], errors="coerce")
    elif "distance" in out.columns:
        out["distance_km"] = pd.to_numeric(out["distance"], errors="coerce") / 1000.0
    else:
        out["distance_km"] = 0.0

    if "Moving time (min)" in out.columns:
        out["moving_time_min"] = pd.to_numeric(out["Moving time (min)"], errors="coerce")
    elif "moving_time" in out.columns:
        out["moving_time_min"] = pd.to_numeric(out["moving_time"], errors="coerce") / 60.0
    else:
        out["moving_time_min"] = 0.0

    if "elapsed_time" in out.columns:
        elapsed_min = pd.to_numeric(out["elapsed_time"], errors="coerce") / 60.0
    else:
        elapsed_min = out["moving_time_min"]
    out["elapsed_time_min"] = elapsed_min
    out["elapsed_to_moving_ratio"] = np.where(
        out["moving_time_min"] > 0,
        out["elapsed_time_min"] / out["moving_time_min"],
        np.nan,
    )

    if "Elevation gain (m)" in out.columns:
        out["elevation_gain_m"] = pd.to_numeric(out["Elevation gain (m)"], errors="coerce")
    elif "total_elevation_gain" in out.columns:
        out["elevation_gain_m"] = pd.to_numeric(out["total_elevation_gain"], errors="coerce")
    else:
        out["elevation_gain_m"] = 0.0

    if "Speed (km/h)" in out.columns:
        speed_kmh = pd.to_numeric(out["Speed (km/h)"], errors="coerce")
    elif "average_speed" in out.columns:
        speed_kmh = pd.to_numeric(out["average_speed"], errors="coerce") * 3.6
    else:
        speed_kmh = pd.Series(np.nan, index=out.index)

    derived_speed = np.where(
        (out["distance_km"] > 0) & (out["moving_time_min"] > 0),
        out["distance_km"] / (out["moving_time_min"] / 60.0),
        np.where(out["moving_time_min"] > 0, 0.0, np.nan),
    )
    out["speed_kmh"] = speed_kmh.fillna(pd.Series(derived_speed, index=out.index))

    if "max_speed" in out.columns:
        out["max_speed_kmh"] = pd.to_numeric(out["max_speed"], errors="coerce") * 3.6
    else:
        out["max_speed_kmh"] = out["speed_kmh"]

    if "Pace (min/km)" in out.columns:
        parsed_pace = out["Pace (min/km)"].apply(parse_pace_to_min_per_km)
    else:
        parsed_pace = pd.Series(np.nan, index=out.index)

    derived_pace = np.where(
        (out["distance_km"] > 0.01) & (out["moving_time_min"] > 0),
        out["moving_time_min"] / out["distance_km"],
        np.nan,
    )
    out["pace_min_per_km"] = parsed_pace.fillna(pd.Series(derived_pace, index=out.index))

    hours = np.where(out["moving_time_min"] > 0, out["moving_time_min"] / 60.0, np.nan)
    out["vertical_rate_m_per_hr"] = np.where(
        pd.notna(hours) & (hours > 0),
        out["elevation_gain_m"].fillna(0.0) / hours,
        0.0,
    )
    out["elev_per_km"] = np.where(
        out["distance_km"] > 0.05,
        out["elevation_gain_m"].fillna(0.0) / out["distance_km"],
        0.0,
    )
    return out


def load_strava_dataset(
    dataset_choice: str = "public",
    custom_folder: Optional[str] = None,
    deduplicate: bool = True,
) -> Tuple[pd.DataFrame, Dict]:
    """
    Dataset loader handled by the ensemble models:
      - dataset_choice='public': loads all Excel files from Public dataset/ (or public_folder/)
      - dataset_choice='private': loads and combines all named Excel files from Private dataset/ (or private_folder/)
    Returns (standardized_df, summary_meta).
    """
    folder = resolve_dataset_folder(dataset_choice, custom_folder)
    files = list_excel_files(folder)
    norm_choice = dataset_choice.strip().lower()
    is_private = norm_choice in {"private", "priv", "named"}

    frames: List[pd.DataFrame] = []
    for fp in files:
        xls = pd.ExcelFile(fp)
        sheet = "Activities" if "Activities" in xls.sheet_names else xls.sheet_names[0]
        raw_df = pd.read_excel(fp, sheet_name=sheet)
        std_df = standardize_strava_dataframe(raw_df, dataset_label="Private_Combined" if is_private else "Public")
        base = os.path.basename(fp)
        std_df["source_file"] = base
        if is_private:
            lower_b = base.lower()
            for candidate in ["damikah", "kirsten", "ian", "gabriel", "jheirom"]:
                if candidate in lower_b:
                    std_df["participant"] = candidate.capitalize()
                    break
            else:
                std_df["participant"] = os.path.splitext(base)[0]
        frames.append(std_df)

    combined = pd.concat(frames, ignore_index=True)
    dup_cols = [
        c for c in ["raw_activity_type", "Date", "distance_km", "moving_time_min", "elevation_gain_m", "speed_kmh"]
        if c in combined.columns
    ]
    combined["is_exact_duplicate_entry"] = combined.duplicated(subset=dup_cols, keep="first")
    dup_count = int(combined["is_exact_duplicate_entry"].sum())

    if deduplicate and dup_count > 0:
        final_df = combined[~combined["is_exact_duplicate_entry"]].copy().reset_index(drop=True)
    else:
        final_df = combined.copy().reset_index(drop=True)

    meta = {
        "dataset_choice": "private" if is_private else "public",
        "folder": folder,
        "files": [os.path.basename(f) for f in files],
        "raw_rows": len(combined),
        "duplicates_flagged": dup_count,
        "final_rows": len(final_df),
    }
    return final_df, meta


def classify_true_motion_activity(row: pd.Series) -> str:
    """Infer physical motion class to catch car/motorized logs, zero-movement logs, walks, runs, and rides."""
    spd = float(row["speed_kmh"]) if pd.notna(row["speed_kmh"]) else 0.0
    dist = float(row["distance_km"]) if pd.notna(row["distance_km"]) else 0.0
    dur = float(row["moving_time_min"]) if pd.notna(row["moving_time_min"]) else 0.0
    raw_t = str(row.get("raw_activity_type", "")).lower()

    if dur <= 0.0 or (dist <= 0.001 and spd <= 0.05):
        return "Stationary_Error"
    if ("walk" in raw_t and spd >= 22.0) or spd >= 45.0:
        return "Motorized_Car_Suspected"
    if "ride" in raw_t or "bike" in raw_t or "cycling" in raw_t:
        if spd >= 45.0:
            return "Motorized_Car_Suspected"
        return "Virtual_Ride" if "virtual" in raw_t else "Cycling"
    if spd < 7.5:
        return "Walking"
    if spd < 22.0:
        return "Running"
    return "Motorized_Car_Suspected"


@dataclass
class MLActivityEnsemble:
    """Ensemble Model A combining RandomForest, GradientBoosting, HistGradientBoosting, and MLPClassifier."""

    random_state: int = 42
    n_estimators: int = 150

    def __post_init__(self) -> None:
        self.label_encoder = LabelEncoder()
        self.classes_: np.ndarray = np.array([])
        self.models: Dict[str, Pipeline] = {}
        self.model_weights: Dict[str, float] = {
            "random_forest": 0.25,
            "gradient_boosting": 0.25,
            "hist_gradient_boosting": 0.25,
            "mlp_classifier": 0.25,
        }
        self._build_models()

    def _build_models(self) -> None:
        prep = [("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]
        self.models = {
            "random_forest": Pipeline(
                prep + [("clf", RandomForestClassifier(n_estimators=self.n_estimators, random_state=self.random_state, class_weight="balanced_subsample"))]
            ),
            "gradient_boosting": Pipeline(
                [("imputer", SimpleImputer(strategy="median")), ("clf", GradientBoostingClassifier(n_estimators=self.n_estimators, learning_rate=0.05, max_depth=3, random_state=self.random_state))]
            ),
            "hist_gradient_boosting": Pipeline(
                [("clf", HistGradientBoostingClassifier(max_iter=self.n_estimators, learning_rate=0.05, max_depth=4, random_state=self.random_state))]
            ),
            "mlp_classifier": Pipeline(
                prep + [("clf", MLPClassifier(hidden_layer_sizes=(64, 32), activation="relu", alpha=1e-3, max_iter=500, early_stopping=True, n_iter_no_change=15, random_state=self.random_state))]
            ),
        }

    def load_dataset(self, dataset_choice: str = "public", custom_folder: Optional[str] = None, deduplicate: bool = True) -> Tuple[pd.DataFrame, Dict]:
        """Allows Ensemble Model A to directly load 'public' or 'private' datasets."""
        return load_strava_dataset(dataset_choice=dataset_choice, custom_folder=custom_folder, deduplicate=deduplicate)

    def _get_features(self, df: pd.DataFrame) -> np.ndarray:
        cols = [c for c in FEATURE_COLUMNS if c in df.columns]
        X = df[cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
        return np.where(np.isfinite(X), X, np.nan)

    def fit(self, df: pd.DataFrame, y_labels: pd.Series) -> "MLActivityEnsemble":
        X = self._get_features(df)
        y_enc = self.label_encoder.fit_transform(y_labels.astype(str))
        self.classes_ = self.label_encoder.classes_
        for pipe in self.models.values():
            pipe.fit(X, y_enc)
        return self

    def fit_from_dataset(
        self,
        dataset_choice: str = "public",
        target_col: str = "raw_activity_type",
        custom_folder: Optional[str] = None,
        deduplicate: bool = True,
    ) -> Tuple["MLActivityEnsemble", pd.DataFrame, Dict]:
        df, meta = self.load_dataset(dataset_choice=dataset_choice, custom_folder=custom_folder, deduplicate=deduplicate)
        self.fit(df, df[target_col])
        return self, df, meta

    def predict_proba_per_model(self, df: pd.DataFrame) -> Dict[str, np.ndarray]:
        X = self._get_features(df)
        n_samples, n_classes = len(df), len(self.classes_)
        out: Dict[str, np.ndarray] = {}
        for name, pipe in self.models.items():
            proba = pipe.predict_proba(X)
            clf_classes = pipe.named_steps["clf"].classes_
            aligned = np.zeros((n_samples, n_classes), dtype=np.float64)
            for idx, cls_idx in enumerate(clf_classes):
                aligned[:, int(cls_idx)] = proba[:, idx]
            row_sums = aligned.sum(axis=1, keepdims=True)
            out[name] = np.where(row_sums > 0, aligned / np.maximum(row_sums, 1e-12), 1.0 / n_classes)
        return out

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        per_model = self.predict_proba_per_model(df)
        total_w = sum(self.model_weights.values())
        agg = np.zeros((len(df), len(self.classes_)), dtype=np.float64)
        for name, proba in per_model.items():
            agg += (self.model_weights.get(name, 1.0) / total_w) * proba
        return agg

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return self.label_encoder.inverse_transform(np.argmax(self.predict_proba(df), axis=1))

    def predict_from_dataset(
        self,
        dataset_choice: str = "private",
        custom_folder: Optional[str] = None,
        deduplicate: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame, Dict]:
        df, meta = self.load_dataset(dataset_choice=dataset_choice, custom_folder=custom_folder, deduplicate=deduplicate)
        proba = self.predict_proba(df)
        preds = self.label_encoder.inverse_transform(np.argmax(proba, axis=1))
        return preds, proba, df, meta


def run_behavioral_and_telemetry_analysis(df: pd.DataFrame, n_clusters: int = 4) -> pd.DataFrame:
    """Compute activity clusters, anomalies/errors, effort zones, and time-ordered fatigue/efficiency drift."""
    res = standardize_strava_dataframe(df)
    res["true_motion_class"] = res.apply(classify_true_motion_activity, axis=1)
    res["suspected_car_or_motorized"] = res["true_motion_class"] == "Motorized_Car_Suspected"

    cluster_cols = ["distance_km", "moving_time_min", "speed_kmh", "elevation_gain_m"]
    c_mat = res[cluster_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    c_scaled = StandardScaler().fit_transform(c_mat)
    res["activity_cluster"] = KMeans(n_clusters=min(n_clusters, max(2, len(res))), n_init=10, random_state=42).fit_predict(c_scaled)

    res["ml_outlier_flag"] = IsolationForest(contamination=0.12, random_state=42).fit_predict(c_scaled) == -1

    reasons: List[List[str]] = [[] for _ in range(len(res))]
    for i, row in res.iterrows():
        pos = res.index.get_loc(i)
        spd = float(row["speed_kmh"]) if pd.notna(row["speed_kmh"]) else 0.0
        dist = float(row["distance_km"]) if pd.notna(row["distance_km"]) else 0.0
        dur = float(row["moving_time_min"]) if pd.notna(row["moving_time_min"]) else 0.0
        ratio = float(row["elapsed_to_moving_ratio"]) if pd.notna(row["elapsed_to_moving_ratio"]) else 1.0
        raw_t = str(row["raw_activity_type"]).lower()

        if dur <= 0.0:
            reasons[pos].append("zero_moving_time")
        if dist <= 0.001 and "workout" not in raw_t:
            reasons[pos].append("zero_distance")
        if spd > 45.0:
            reasons[pos].append("extreme_speed_gt_45kmh_car_suspected")
        elif "walk" in raw_t and spd > 18.0:
            reasons[pos].append("high_speed_for_walk_car_or_vehicle")
        elif "run" in raw_t and spd > 28.0:
            reasons[pos].append("high_speed_for_run")
        if ratio > 2.5:
            reasons[pos].append("long_elapsed_pause_ratio")
        if res.loc[i, "ml_outlier_flag"]:
            reasons[pos].append("isolation_forest_outlier")

    res["anomaly_reasons"] = ["; ".join(r) if r else "normal" for r in reasons]
    res["is_anomaly_or_error"] = res["anomaly_reasons"] != "normal"

    def map_effort_zone(row: pd.Series) -> Tuple[int, str]:
        spd = float(row["speed_kmh"]) if pd.notna(row["speed_kmh"]) else 0.0
        vrate = float(row["vertical_rate_m_per_hr"]) if pd.notna(row["vertical_rate_m_per_hr"]) else 0.0
        effort_idx = spd + 0.015 * max(vrate, 0.0)
        if spd <= 0.1 and vrate < 50:
            return 1, "Zone 1: Recovery / Stationary"
        if effort_idx < 7.0:
            return 2, "Zone 2: Light / Aerobic Base"
        if effort_idx < 13.0:
            return 3, "Zone 3: Moderate / Tempo"
        if effort_idx < 22.0:
            return 4, "Zone 4: Vigorous / Threshold"
        return 5, "Zone 5: Peak / High-Speed or Motorized"

    zones = res.apply(map_effort_zone, axis=1)
    res["effort_zone"] = [z[0] for z in zones]
    res["effort_zone_label"] = [z[1] for z in zones]

    res_sorted = res.sort_values("timestamp", na_position="last").copy()
    elev_factor = 1.0 + res_sorted["elevation_gain_m"].fillna(0.0) / np.maximum(res_sorted["distance_km"].fillna(0.5), 0.5)
    res_sorted["efficiency_index"] = res_sorted["speed_kmh"].fillna(0.0) / elev_factor
    res_sorted["rolling_speed_kmh"] = res_sorted["speed_kmh"].rolling(window=5, min_periods=1).mean()
    res_sorted["rolling_efficiency"] = res_sorted["efficiency_index"].rolling(window=5, min_periods=1).mean()

    valid_eff = res_sorted["efficiency_index"].dropna()
    if len(valid_eff) >= 2:
        slope, _ = np.polyfit(np.arange(len(valid_eff), dtype=np.float64), valid_eff.to_numpy(dtype=np.float64), 1)
    else:
        slope = 0.0
    res_sorted["efficiency_drift_slope_per_session"] = float(slope)

    half = max(1, len(res_sorted) // 2)
    first_half_eff = res_sorted["efficiency_index"].iloc[:half].mean()
    second_half_eff = res_sorted["efficiency_index"].iloc[half:].mean()
    res_sorted["fatigue_drift_pct"] = (
        ((second_half_eff - first_half_eff) / max(abs(first_half_eff), 1e-6)) * 100.0
        if pd.notna(first_half_eff) and pd.notna(second_half_eff)
        else 0.0
    )
    return res_sorted.reindex(res.index)