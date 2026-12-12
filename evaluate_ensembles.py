"""
evaluate_ensembles.py
Runs Ensemble Model A (ML) and Ensemble Model B (DL) with full control over:
  - Dataset selection: 'public' or 'private' (or 'both' for comparison)
  - Train-test split ratio (e.g. test_size=0.25 or train_size=0.75) & random_state
  - Target label column ('raw_activity_type' or 'true_motion_class')

Supports both 'Public dataset'/'Private dataset' and 'public_folder'/'private_folder'.
"""

from __future__ import annotations

import argparse
from typing import Dict, Optional, Tuple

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
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import label_binarize

from ensemble_dl_model import DLActivityEnsemble
from ensemble_ml_model import (
    MLActivityEnsemble,
    run_behavioral_and_telemetry_analysis,
)

# ==============================================================================
# USER CONFIGURATION CONTROLS (edit here or pass CLI flags like --dataset private --test-size 0.25)
# ==============================================================================
SELECTED_DATASET: str = "public"          # "public" | "private" | "both"
TEST_SIZE: float = 0.25                   # Fraction held out for testing (e.g., 0.25 => 75% train / 25% test)
TRAIN_SIZE: Optional[float] = None        # Optional explicit train_size (overrides TEST_SIZE if set)
RANDOM_STATE: int = 42
TARGET_COLUMN: str = "raw_activity_type"  # "raw_activity_type" or "true_motion_class"
DEDUPLICATE_PRIVATE: bool = True
CUSTOM_PUBLIC_FOLDER: Optional[str] = None
CUSTOM_PRIVATE_FOLDER: Optional[str] = None


def split_dataset_controlled(
    df: pd.DataFrame,
    target_col: str = TARGET_COLUMN,
    test_size: float = TEST_SIZE,
    train_size: Optional[float] = TRAIN_SIZE,
    random_state: int = RANDOM_STATE,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Prepares features/labels and performs a controlled train-test split,
    filtering out single-sample classes when stratified splitting is used.
    """
    work_df = df.copy()
    if target_col == "true_motion_class" and target_col not in work_df.columns:
        work_df = run_behavioral_and_telemetry_analysis(work_df)

    y = work_df[target_col].astype(str)
    vc = y.value_counts()
    valid_classes = vc[vc >= 2].index
    filtered_df = work_df[y.isin(valid_classes)].copy()
    filtered_y = y[y.isin(valid_classes)]

    split_kwargs = {
        "test_size": test_size if train_size is None else None,
        "train_size": train_size,
        "random_state": random_state,
    }
    can_stratify = filtered_y.value_counts().min() >= 2 and len(filtered_y.value_counts()) >= 2

    try:
        X_tr, X_te, y_tr, y_te = train_test_split(
            filtered_df,
            filtered_y,
            stratify=filtered_y if can_stratify else None,
            **split_kwargs,
        )
    except ValueError:
        X_tr, X_te, y_tr, y_te = train_test_split(
            filtered_df,
            filtered_y,
            stratify=None,
            **split_kwargs,
        )
    return X_tr, X_te, y_tr, y_te


def evaluate_predictions(y_true: np.ndarray, proba: np.ndarray, classes: np.ndarray, label: str) -> Dict:
    y_pred = classes[np.argmax(proba, axis=1)]
    cm = confusion_matrix(y_true, y_pred, labels=classes)
    f1_macro = f1_score(y_true, y_pred, labels=classes, average="macro", zero_division=0)
    f1_weighted = f1_score(y_true, y_pred, labels=classes, average="weighted", zero_division=0)

    y_bin = label_binarize(y_true, classes=classes)
    if y_bin.shape[1] == 1:
        y_bin = np.hstack([1 - y_bin, y_bin])

    present_cols = [i for i in range(y_bin.shape[1]) if len(np.unique(y_bin[:, i])) > 1]
    roc_auc_ovr = (
        roc_auc_score(y_bin[:, present_cols], proba[:, present_cols], average="macro", multi_class="ovr")
        if len(present_cols) >= 2
        else np.nan
    )
    ap_macro = (
        float(np.mean([average_precision_score(y_bin[:, i], proba[:, i]) for i in present_cols]))
        if len(present_cols) >= 1
        else np.nan
    )

    print(f"\n--- {label} ---")
    print("Classes:", list(classes))
    print("Confusion Matrix (rows=true, cols=pred):\n", cm)
    print(
        f"F1 (Macro): {f1_macro:.4f} | F1 (Weighted): {f1_weighted:.4f} | "
        f"ROC AUC (OvR): {roc_auc_ovr if np.isfinite(roc_auc_ovr) else 'N/A'} | "
        f"PR AP: {ap_macro if np.isfinite(ap_macro) else 'N/A'}"
    )
    return {
        "label": label,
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


def save_plots(ml_res: Dict, dl_res: Dict, analyzed_df: pd.DataFrame, prefix: str) -> None:
    sns.set_theme(style="whitegrid")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for ax, res in [(axes[0], ml_res), (axes[1], dl_res)]:
        sns.heatmap(
            res["confusion_matrix"],
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=res["classes"],
            yticklabels=res["classes"],
            ax=ax,
        )
        ax.set_title(f"{res['label']}\nMacro F1: {res['f1_macro']:.3f}")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
    plt.tight_layout()
    plt.savefig(f"{prefix}_confusion_matrix.png", dpi=160)
    plt.close()

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for res, ls in [(ml_res, "-"), (dl_res, "--")]:
        for idx, cls_name in enumerate(res["classes"]):
            if len(np.unique(res["y_bin"][:, idx])) > 1:
                fpr, tpr, _ = roc_curve(res["y_bin"][:, idx], res["proba"][:, idx])
                auc_val = roc_auc_score(res["y_bin"][:, idx], res["proba"][:, idx])
                axes[0].plot(fpr, tpr, linestyle=ls, label=f"{res['label'].split(' ')[0]} [{cls_name}] ({auc_val:.2f})")
            prec, rec, _ = precision_recall_curve(res["y_bin"][:, idx], res["proba"][:, idx])
            ap_val = average_precision_score(res["y_bin"][:, idx], res["proba"][:, idx])
            axes[1].plot(rec, prec, linestyle=ls, label=f"{res['label'].split(' ')[0]} [{cls_name}] ({ap_val:.2f})")

    axes[0].plot([0, 1], [0, 1], "k:", alpha=0.6)
    axes[0].set_title(f"ROC AUC Curve ({prefix})")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(fontsize=8, loc="lower right")

    axes[1].set_title(f"Precision-Recall Curve ({prefix})")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(fontsize=8, loc="lower left")
    plt.tight_layout()
    plt.savefig(f"{prefix}_roc_pr_curves.png", dpi=160)
    plt.close()

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    sns.boxplot(data=analyzed_df, x="true_motion_class", y="speed_kmh", ax=axes[0])
    axes[0].set_title(f"Speed by Motion Class ({prefix})")
    axes[0].tick_params(axis="x", rotation=20)

    ordered = analyzed_df.sort_values("timestamp", na_position="last").reset_index(drop=True)
    axes[1].plot(ordered.index + 1, ordered["efficiency_index"], marker="o", alpha=0.65, label="Efficiency Index")
    axes[1].plot(ordered.index + 1, ordered["rolling_efficiency"], linewidth=2.2, label="Rolling Efficiency")
    axes[1].set_title(f"Time-Ordered Fatigue / Efficiency Drift ({prefix})")
    axes[1].set_xlabel("Chronological Order")
    axes[1].set_ylabel("Efficiency Index")
    axes[1].legend()
    plt.tight_layout()
    plt.savefig(f"{prefix}_telemetry_drift.png", dpi=160)
    plt.close()


def run_for_dataset(
    dataset_choice: str,
    test_size: float = TEST_SIZE,
    train_size: Optional[float] = TRAIN_SIZE,
    random_state: int = RANDOM_STATE,
    target_col: str = TARGET_COLUMN,
) -> None:
    ml_ensemble = MLActivityEnsemble(random_state=random_state, n_estimators=150)
    dl_ensemble = DLActivityEnsemble(epochs=60, batch_size=16, lr=1e-3, random_state=random_state)

    custom_dir = CUSTOM_PUBLIC_FOLDER if dataset_choice.lower() == "public" else CUSTOM_PRIVATE_FOLDER
    df, meta = ml_ensemble.load_dataset(
        dataset_choice=dataset_choice,
        custom_folder=custom_dir,
        deduplicate=DEDUPLICATE_PRIVATE if dataset_choice.lower() == "private" else False,
    )

    print(f"\n==========================================================")
    print(f"DATASET: {meta['dataset_choice'].upper()} | Folder: '{meta['folder']}' | Files: {meta['files']}")
    print(f"Rows: {meta['final_rows']} (raw={meta['raw_rows']}, duplicates_flagged={meta['duplicates_flagged']})")
    print(f"Split Config -> test_size={test_size}, train_size={train_size}, random_state={random_state}, target={target_col}")
    print(f"==========================================================")

    X_tr, X_te, y_tr, y_te = split_dataset_controlled(
        df,
        target_col=target_col,
        test_size=test_size,
        train_size=train_size,
        random_state=random_state,
    )
    print(f"Train samples: {len(X_tr)} | Test samples: {len(X_te)}")

    ml_ensemble.fit(X_tr, y_tr)
    ml_proba = ml_ensemble.predict_proba(X_te)
    ml_metrics = evaluate_predictions(y_te.to_numpy(), ml_proba, ml_ensemble.classes_, f"Ensemble_A_ML [{dataset_choice}]")

    dl_ensemble.fit(X_tr, y_tr)
    dl_proba = dl_ensemble.predict_proba(X_te)
    dl_metrics = evaluate_predictions(y_te.to_numpy(), dl_proba, dl_ensemble.classes_, f"Ensemble_B_DL [{dataset_choice}]")

    analyzed = run_behavioral_and_telemetry_analysis(df, n_clusters=4)
    print("\nMotion / Car-Suspected Breakdown:", analyzed["true_motion_class"].value_counts().to_dict())
    print("Anomalies / Errors Flagged:", int(analyzed["is_anomaly_or_error"].sum()))
    print("Effort Zones:", analyzed["effort_zone_label"].value_counts().to_dict())
    print(f"Fatigue / Efficiency Drift (2nd vs 1st half): {analyzed['fatigue_drift_pct'].iloc[0]:+.2f}%")

    save_plots(ml_metrics, dl_metrics, analyzed, prefix=f"{dataset_choice.lower()}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run ML and DL ensembles on public or private Strava dataset.")
    parser.add_argument("--dataset", choices=["public", "private", "both"], default=SELECTED_DATASET)
    parser.add_argument("--test-size", type=float, default=TEST_SIZE)
    parser.add_argument("--train-size", type=float, default=TRAIN_SIZE)
    parser.add_argument("--random-state", type=int, default=RANDOM_STATE)
    parser.add_argument("--target", choices=["raw_activity_type", "true_motion_class"], default=TARGET_COLUMN)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    targets = ["public", "private"] if args.dataset == "both" else [args.dataset]
    for ds in targets:
        run_for_dataset(
            dataset_choice=ds,
            test_size=args.test_size,
            train_size=args.train_size,
            random_state=args.random_state,
            target_col=args.target,
        )


if __name__ == "__main__":
    main()