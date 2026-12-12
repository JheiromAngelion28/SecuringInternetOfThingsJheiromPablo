"""
evaluate_ensembles.py
Evaluates Ensemble Model A (4 ML models) and Ensemble Model B (4 DL models)
using Confusion Matrix, F1 Score, ROC AUC Curve, and Precision-Recall.
"""

from __future__ import annotations

import os
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import label_binarize

from ensemble_dl_model import DLActivityEnsemble
from ensemble_ml_model import (
    MLActivityEnsemble,
    run_behavioral_and_telemetry_analysis,
    standardize_strava_dataframe,
)

PUBLIC_FILE = "Strava Running Data - PUBLIC RUN.xlsx"
NAMED_FILES: List[Tuple[str, str]] = [
    ("Damikah", "ibex-iq-activities-2026-11-05 damikah.xlsx"),
    ("Kirsten", "ibex-iq-activities-2026-11-05 kirsten.xlsx"),
    ("Ian", "ibex-iq-activities-2026-11-12 - Ian Strava Dataset.xlsx"),
    ("Gabriel_Part1", "ibex-iq-activities-2026-11-12 gabriel part 1.xlsx"),
    ("Gabriel_Part2", "ibex-iq-activities-2026-11-12 gabriel part 2.xlsx"),
    ("Jheirom", "ibex-iq-activities-2026-12-09 Jheirom .xlsx"),
]


def load_public_dataset(path: str = PUBLIC_FILE) -> pd.DataFrame:
    xls = pd.ExcelFile(path)
    df = pd.read_excel(path, sheet_name=xls.sheet_names[0])
    return standardize_strava_dataframe(df, dataset_label="Public_Strava")


def load_and_combine_named_datasets(named_files: List[Tuple[str, str]] = NAMED_FILES) -> Tuple[pd.DataFrame, pd.DataFrame]:
    frames: List[pd.DataFrame] = []
    for participant, fname in named_files:
        if not os.path.exists(fname):
            print(f"[WARN] File not found: {fname}")
            continue
        xls = pd.ExcelFile(fname)
        sheet = "Activities" if "Activities" in xls.sheet_names else xls.sheet_names[0]
        raw_df = pd.read_excel(fname, sheet_name=sheet)
        std_df = standardize_strava_dataframe(raw_df, dataset_label="Named_Combined")
        std_df["participant"] = participant
        std_df["source_file"] = fname
        frames.append(std_df)

    combined = pd.concat(frames, ignore_index=True)
    dup_cols = [c for c in ["raw_activity_type", "Date", "distance_km", "moving_time_min", "elevation_gain_m", "speed_kmh"] if c in combined.columns]
    combined["is_exact_duplicate_entry"] = combined.duplicated(subset=dup_cols, keep="first")
    deduped = combined[~combined["is_exact_duplicate_entry"]].copy().reset_index(drop=True)
    return combined, deduped


def out_of_fold_probabilities(df: pd.DataFrame, y_labels: pd.Series, model_builder, n_splits: int = 5, random_state: int = 42):
    y_str = y_labels.astype(str).reset_index(drop=True)
    df_reset = df.reset_index(drop=True)
    counts = y_str.value_counts()
    min_count = int(counts.min()) if len(counts) > 0 else 0

    if min_count >= n_splits and len(counts) >= 2:
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        probe = model_builder().fit(df_reset, y_str)
        classes = probe.classes_
        oof_proba = np.zeros((len(df_reset), len(classes)), dtype=np.float64)
        for tr_idx, va_idx in skf.split(df_reset, y_str):
            m = model_builder().fit(df_reset.iloc[tr_idx], y_str.iloc[tr_idx])
            p = m.predict_proba(df_reset.iloc[va_idx])
            for j, c in enumerate(m.classes_):
                oof_proba[va_idx, int(np.where(classes == c)[0][0])] = p[:, j]
        return y_str.to_numpy(), oof_proba, classes

    tr_idx, te_idx = train_test_split(np.arange(len(df_reset)), test_size=0.3, random_state=random_state)
    model = model_builder().fit(df_reset.iloc[tr_idx], y_str.iloc[tr_idx])
    return y_str.iloc[te_idx].to_numpy(), model.predict_proba(df_reset.iloc[te_idx]), model.classes_


def compute_classification_metrics(y_true: np.ndarray, proba: np.ndarray, classes: np.ndarray, ensemble_name: str) -> Dict:
    y_pred = classes[np.argmax(proba, axis=1)]
    cm = confusion_matrix(y_true, y_pred, labels=classes)
    f1_macro = f1_score(y_true, y_pred, labels=classes, average="macro", zero_division=0)
    f1_weighted = f1_score(y_true, y_pred, labels=classes, average="weighted", zero_division=0)
    y_bin = label_binarize(y_true, classes=classes)
    if y_bin.shape[1] == 1:
        y_bin = np.hstack([1 - y_bin, y_bin])

    present_cols = [i for i in range(y_bin.shape[1]) if len(np.unique(y_bin[:, i])) > 1]
    roc_auc_ovr = roc_auc_score(y_bin[:, present_cols], proba[:, present_cols], average="macro", multi_class="ovr") if len(present_cols) >= 2 else np.nan
    ap_macro = float(np.mean([average_precision_score(y_bin[:, i], proba[:, i]) for i in present_cols])) if len(present_cols) >= 1 else np.nan

    print(f"\n--- {ensemble_name} ---")
    print("Confusion Matrix:\n", cm)
    print(f"F1 Macro: {f1_macro:.4f} | F1 Weighted: {f1_weighted:.4f} | ROC AUC (OvR): {roc_auc_ovr:.4f} | PR AP: {ap_macro:.4f}")
    return {
        "ensemble": ensemble_name,
        "classes": classes,
        "y_true": y_true,
        "y_pred": y_pred,
        "proba": proba,
        "y_bin": y_bin,
        "confusion_matrix": cm,
        "f1_macro": float(f1_macro),
        "f1_weighted": float(f1_weighted),
        "roc_auc_macro": float(roc_auc_ovr) if np.isfinite(roc_auc_ovr) else None,
        "pr_ap_macro": float(ap_macro) if np.isfinite(ap_macro) else None,
    }


def plot_evaluation_suite(pub_ml: Dict, pub_dl: Dict, named_ml: Dict, named_dl: Dict, pub_analyzed: pd.DataFrame, named_analyzed: pd.DataFrame) -> None:
    sns.set_theme(style="whitegrid")

    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    for ax, res, title in [
        (axes[0, 0], pub_ml, "Public - Ensemble A (ML)"),
        (axes[0, 1], pub_dl, "Public - Ensemble B (DL)"),
        (axes[1, 0], named_ml, "Named Combined - Ensemble A (ML)"),
        (axes[1, 1], named_dl, "Named Combined - Ensemble B (DL)"),
    ]:
        sns.heatmap(res["confusion_matrix"], annot=True, fmt="d", cmap="Blues", xticklabels=res["classes"], yticklabels=res["classes"], ax=ax)
        ax.set_title(f"{title}\nMacro F1: {res['f1_macro']:.3f}")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
    plt.tight_layout()
    plt.savefig("evaluation_confusion_matrices.png", dpi=160)
    plt.close()

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, (ml_r, dl_r, ds_label) in zip(axes, [(pub_ml, pub_dl, "Public"), (named_ml, named_dl, "Named Combined")]):
        for res, ls in [(ml_r, "-"), (dl_r, "--")]:
            for idx, cls_name in enumerate(res["classes"]):
                if len(np.unique(res["y_bin"][:, idx])) > 1:
                    fpr, tpr, _ = roc_curve(res["y_bin"][:, idx], res["proba"][:, idx])
                    auc_val = roc_auc_score(res["y_bin"][:, idx], res["proba"][:, idx])
                    ax.plot(fpr, tpr, linestyle=ls, label=f"{res['ensemble'][:10]} [{cls_name}] ({auc_val:.2f})")
        ax.plot([0, 1], [0, 1], "k:", alpha=0.6)
        ax.set_title(f"ROC Curves - {ds_label}")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.legend(fontsize=8, loc="lower right")
    plt.tight_layout()
    plt.savefig("evaluation_roc_auc_curves.png", dpi=160)
    plt.close()

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, (ml_r, dl_r, ds_label) in zip(axes, [(pub_ml, pub_dl, "Public"), (named_ml, named_dl, "Named Combined")]):
        for res, ls in [(ml_r, "-"), (dl_r, "--")]:
            for idx, cls_name in enumerate(res["classes"]):
                if len(np.unique(res["y_bin"][:, idx])) > 1:
                    prec, rec, _ = precision_recall_curve(res["y_bin"][:, idx], res["proba"][:, idx])
                    ap_val = average_precision_score(res["y_bin"][:, idx], res["proba"][:, idx])
                    ax.plot(rec, prec, linestyle=ls, label=f"{res['ensemble'][:10]} [{cls_name}] ({ap_val:.2f})")
        ax.set_title(f"Precision-Recall Curves - {ds_label}")
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.legend(fontsize=8, loc="lower left")
    plt.tight_layout()
    plt.savefig("evaluation_precision_recall_curves.png", dpi=160)
    plt.close()

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    combined_vis = pd.concat([pub_analyzed.assign(group="Public"), named_analyzed.assign(group="Named_Combined")], ignore_index=True)
    sns.boxplot(data=combined_vis, x="group", y="speed_kmh", hue="true_motion_class", ax=axes[0])
    axes[0].set_title("Speed by Motion Class (Car/Motorized Detection)")
    axes[0].set_ylabel("Speed (km/h)")

    named_time = named_analyzed.sort_values("timestamp", na_position="last").reset_index(drop=True)
    axes[1].plot(named_time.index + 1, named_time["efficiency_index"], marker="o", alpha=0.7, label="Efficiency Index")
    axes[1].plot(named_time.index + 1, named_time["rolling_efficiency"], linewidth=2.2, label="5-Session Rolling Efficiency")
    axes[1].set_title("Named Dataset: Chronological Efficiency / Fatigue Drift")
    axes[1].set_xlabel("Chronological Activity Order")
    axes[1].set_ylabel("Efficiency Index")
    axes[1].legend()
    plt.tight_layout()
    plt.savefig("telemetry_drift_anomalies_zones.png", dpi=160)
    plt.close()


def main() -> None:
    print("=== STEP 1: PUBLIC DATASET FIRST ===")
    pub_df = load_public_dataset(PUBLIC_FILE)
    vc_pub = pub_df["raw_activity_type"].value_counts()
    pub_clf_df = pub_df[pub_df["raw_activity_type"].isin(vc_pub[vc_pub >= 2].index)].copy()
    pub_clf_y = pub_clf_df["raw_activity_type"]

    y_t_ml, p_ml, c_ml = out_of_fold_probabilities(pub_clf_df, pub_clf_y, lambda: MLActivityEnsemble(random_state=42))
    pub_ml_metrics = compute_classification_metrics(y_t_ml, p_ml, c_ml, "Ensemble_A_ML (Public)")

    y_t_dl, p_dl, c_dl = out_of_fold_probabilities(pub_clf_df, pub_clf_y, lambda: DLActivityEnsemble(epochs=50, random_state=42))
    pub_dl_metrics = compute_classification_metrics(y_t_dl, p_dl, c_dl, "Ensemble_B_DL (Public)")

    pub_analyzed = run_behavioral_and_telemetry_analysis(pub_df, n_clusters=4)

    print("\n=== STEP 2: COMBINE NAMED FILES & COMPARE TO PUBLIC ===")
    named_raw, named_dedup = load_and_combine_named_datasets(NAMED_FILES)
    print(f"Named raw rows: {len(named_raw)} | Exact duplicates flagged: {int(named_raw['is_exact_duplicate_entry'].sum())} | Unique rows: {len(named_dedup)}")

    named_analyzed = run_behavioral_and_telemetry_analysis(named_dedup, n_clusters=4)
    print("Named true motion classes:", named_analyzed["true_motion_class"].value_counts().to_dict())
    print("Named anomalies/errors:", int(named_analyzed["is_anomaly_or_error"].sum()))
    print("Named effort zones:", named_analyzed["effort_zone_label"].value_counts().to_dict())

    vc_named = named_dedup["raw_activity_type"].value_counts()
    named_clf_df = named_dedup[named_dedup["raw_activity_type"].isin(vc_named[vc_named >= 2].index)].copy()
    named_clf_y = named_clf_df["raw_activity_type"]
    shared = set(pub_clf_y.unique()).intersection(set(named_clf_y.unique()))

    if len(shared) >= 2:
        tr_pub = pub_clf_df[pub_clf_y.isin(shared)]
        tr_pub_y = pub_clf_y[pub_clf_y.isin(shared)]
        te_named = named_clf_df[named_clf_y.isin(shared)]
        te_named_y = named_clf_y[named_clf_y.isin(shared)]
        named_ml_metrics = compute_classification_metrics(te_named_y.to_numpy(), MLActivityEnsemble(random_state=42).fit(tr_pub, tr_pub_y).predict_proba(te_named), np.array(sorted(shared)), "Ensemble_A_ML (Public->Named)")
        named_dl_metrics = compute_classification_metrics(te_named_y.to_numpy(), DLActivityEnsemble(epochs=50, random_state=42).fit(tr_pub, tr_pub_y).predict_proba(te_named), np.array(sorted(shared)), "Ensemble_B_DL (Public->Named)")
    else:
        n_t_ml, p_ml_n, c_ml_n = out_of_fold_probabilities(named_clf_df, named_clf_y, lambda: MLActivityEnsemble(random_state=42), n_splits=3)
        named_ml_metrics = compute_classification_metrics(n_t_ml, p_ml_n, c_ml_n, "Ensemble_A_ML (Named)")
        n_t_dl, p_dl_n, c_dl_n = out_of_fold_probabilities(named_clf_df, named_clf_y, lambda: DLActivityEnsemble(epochs=50, random_state=42), n_splits=3)
        named_dl_metrics = compute_classification_metrics(n_t_dl, p_dl_n, c_dl_n, "Ensemble_B_DL (Named)")

    plot_evaluation_suite(pub_ml_metrics, pub_dl_metrics, named_ml_metrics, named_dl_metrics, pub_analyzed, named_analyzed)


if __name__ == "__main__":
    main()