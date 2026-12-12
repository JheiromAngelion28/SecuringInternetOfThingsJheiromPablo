"""
evaluate_ensembles.py
Runs Ensemble Model A (ML) and Ensemble Model B (DL) with full control over:
  - Dataset selection: 'public', 'private', or 'both'
  - Train-test split ratio (test_size / train_size) & random_state
  - Proper ROC curve & ROC AUC calculation (only over classes present in y_true with both positives and negatives,
    and using boundary points (0.0, 0.0) and (1.0, 1.0) so curves render smoothly and accurately)
  - Proper Precision-Recall curve & AP calculation over classes present in y_true
"""

from __future__ import annotations

import argparse
from typing import Dict, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    auc,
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
# USER CONFIGURATION CONTROLS
# ==============================================================================
SELECTED_DATASET: str = "both"            # "public" | "private" | "both"
TEST_SIZE: float = 0.25                   # Fraction held out for testing (e.g., 0.25 => 75% train / 25% test)
TRAIN_SIZE: Optional[float] = None        # Optional explicit train_size (overrides TEST_SIZE if set)
RANDOM_STATE: int = 42
TARGET_COLUMN: str = "raw_activity_type"  # "raw_activity_type" or "true_motion_class"
DEDUPLICATE_PRIVATE: bool = False         # False => keep all rows from every file; True => drop exact duplicate rows
RETAIN_RARE_CLASSES: bool = True          # True => keep 1-sample classes (e.g. Hike, Tennis, Workout) in train set
CUSTOM_PUBLIC_FOLDER: Optional[str] = None
CUSTOM_PRIVATE_FOLDER: Optional[str] = None


def split_dataset_controlled(
    df: pd.DataFrame,
    target_col: str = TARGET_COLUMN,
    test_size: float = TEST_SIZE,
    train_size: Optional[float] = TRAIN_SIZE,
    random_state: int = RANDOM_STATE,
    retain_rare_classes: bool = RETAIN_RARE_CLASSES,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Performs a controlled train-test split while preserving all rows:
      - Classes with >= 2 samples are split via stratified train_test_split.
      - Single-sample classes (count == 1) are placed into the training split when
        retain_rare_classes=True so no rows are silently discarded.
    """
    work_df = df.copy()
    if target_col == "true_motion_class" and target_col not in work_df.columns:
        work_df = run_behavioral_and_telemetry_analysis(work_df)

    y = work_df[target_col].astype(str)
    vc = y.value_counts()
    multi_classes = vc[vc >= 2].index
    rare_classes = vc[vc < 2].index

    multi_df = work_df[y.isin(multi_classes)].copy()
    multi_y = y[y.isin(multi_classes)]

    split_kwargs = {
        "test_size": test_size if train_size is None else None,
        "train_size": train_size,
        "random_state": random_state,
    }
    can_stratify = len(multi_y) > 0 and multi_y.value_counts().min() >= 2 and len(multi_y.value_counts()) >= 2

    try:
        X_tr, X_te, y_tr, y_te = train_test_split(
            multi_df,
            multi_y,
            stratify=multi_y if can_stratify else None,
            **split_kwargs,
        )
    except ValueError:
        X_tr, X_te, y_tr, y_te = train_test_split(
            multi_df,
            multi_y,
            stratify=None,
            **split_kwargs,
        )

    if retain_rare_classes and len(rare_classes) > 0:
        rare_df = work_df[y.isin(rare_classes)].copy()
        rare_y = y[y.isin(rare_classes)]
        X_tr = pd.concat([X_tr, rare_df], axis=0)
        y_tr = pd.concat([y_tr, rare_y], axis=0)

    return X_tr, X_te, y_tr, y_te


def _has_both_classes(y_true_col: np.ndarray) -> bool:
    """Return True only when a binary target vector contains both 0s and 1s (required for valid ROC/AP)."""
    uniq = np.unique(y_true_col)
    return len(uniq) == 2 and int(uniq.sum()) > 0 and int(uniq.sum()) < len(y_true_col)


def evaluate_predictions(y_true: np.ndarray, proba: np.ndarray, classes: np.ndarray, label: str) -> Dict:
    y_pred = classes[np.argmax(proba, axis=1)]
    cm = confusion_matrix(y_true, y_pred, labels=classes)
    f1_macro = f1_score(y_true, y_pred, labels=classes, average="macro", zero_division=0)
    f1_weighted = f1_score(y_true, y_pred, labels=classes, average="weighted", zero_division=0)

    y_bin = label_binarize(y_true, classes=classes)
    if y_bin.shape[1] == 1:
        y_bin = np.hstack([1 - y_bin, y_bin])

    valid_cols = [i for i in range(len(classes)) if _has_both_classes(y_bin[:, i])]
    roc_auc_ovr = (
        float(np.mean([roc_auc_score(y_bin[:, i], proba[:, i]) for i in valid_cols]))
        if len(valid_cols) >= 1
        else np.nan
    )
    ap_macro = (
        float(np.mean([average_precision_score(y_bin[:, i], proba[:, i]) for i in valid_cols]))
        if len(valid_cols) >= 1
        else np.nan
    )

    print(f"\n--- {label} ---")
    print("Classes:", list(classes))
    print("Evaluated ROC/AP classes (present with pos & neg in test):", [str(classes[i]) for i in valid_cols])
    print("Confusion Matrix (rows=true, cols=pred):\n", cm)
    print(
        f"F1 (Macro): {f1_macro:.4f} | F1 (Weighted): {f1_weighted:.4f} | "
        f"ROC AUC (Macro): {roc_auc_ovr if np.isfinite(roc_auc_ovr) else 'N/A'} | "
        f"PR AP (Macro): {ap_macro if np.isfinite(ap_macro) else 'N/A'}"
    )
    return {
        "label": label,
        "classes": classes,
        "y_true": y_true,
        "y_pred": y_pred,
        "proba": proba,
        "y_bin": y_bin,
        "valid_cols": valid_cols,
        "confusion_matrix": cm,
        "f1_macro": float(f1_macro),
        "f1_weighted": float(f1_weighted),
        "roc_auc_macro": float(roc_auc_ovr) if np.isfinite(roc_auc_ovr) else None,
        "pr_ap_macro": float(ap_macro) if np.isfinite(ap_macro) else None,
    }


def save_plots(ml_res: Dict, dl_res: Dict, analyzed_df: pd.DataFrame, prefix: str) -> None:
    sns.set_theme(style="whitegrid")

    # 1. Confusion Matrices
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

    # 2. ROC AUC Curves & Precision-Recall Curves (only classes present with positives & negatives in y_test)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.0))
    for res, ls in [(ml_res, "-"), (dl_res, "--")]:
        model_short = res["label"].split(" ")[0]
        for idx in res["valid_cols"]:
            cls_name = str(res["classes"][idx])
            y_c = res["y_bin"][:, idx]
            p_c = np.clip(res["proba"][:, idx], 0.0, 1.0)

            fpr, tpr, _ = roc_curve(y_c, p_c)
            if fpr[0] > 0.0 or tpr[0] > 0.0:
                fpr = np.concatenate([[0.0], fpr])
                tpr = np.concatenate([[0.0], tpr])
            if fpr[-1] < 1.0 or tpr[-1] < 1.0:
                fpr = np.concatenate([fpr, [1.0]])
                tpr = np.concatenate([tpr, [1.0]])
            auc_val = auc(fpr, tpr)
            axes[0].plot(fpr, tpr, linestyle=ls, marker="o", markersize=3, label=f"{model_short} [{cls_name}] (AUC={auc_val:.2f})")

            prec, rec, _ = precision_recall_curve(y_c, p_c)
            ap_val = average_precision_score(y_c, p_c)
            axes[1].plot(rec, prec, linestyle=ls, marker="o", markersize=3, label=f"{model_short} [{cls_name}] (AP={ap_val:.2f})")

    axes[0].plot([0, 1], [0, 1], "k:", alpha=0.6, label="Random Chance (0.50)")
    axes[0].set_xlim([-0.02, 1.02])
    axes[0].set_ylim([-0.02, 1.04])
    axes[0].set_title(f"ROC AUC Curve ({prefix})")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(fontsize=7.5, loc="lower right")

    axes[1].set_xlim([-0.02, 1.02])
    axes[1].set_ylim([-0.02, 1.04])
    axes[1].set_title(f"Precision-Recall Curve ({prefix})")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(fontsize=7.5, loc="lower left")
    plt.tight_layout()
    plt.savefig(f"{prefix}_roc_pr_curves.png", dpi=160)
    plt.close()

    # 3. Telemetry Drift & Motion Speeds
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
    deduplicate: bool = DEDUPLICATE_PRIVATE,
) -> pd.DataFrame:
    ml_ensemble = MLActivityEnsemble(random_state=random_state, n_estimators=150)
    dl_ensemble = DLActivityEnsemble(epochs=60, batch_size=16, lr=1e-3, random_state=random_state)

    custom_dir = CUSTOM_PUBLIC_FOLDER if dataset_choice.lower() == "public" else CUSTOM_PRIVATE_FOLDER
    df, meta = ml_ensemble.load_dataset(
        dataset_choice=dataset_choice,
        custom_folder=custom_dir,
        deduplicate=deduplicate if dataset_choice.lower() == "private" else False,
    )

    print(f"\n==========================================================")
    print(f"DATASET: {meta['dataset_choice'].upper()} | Folder: '{meta['folder']}'")
    print(f"Per-File Row Breakdown: {meta['per_file_rows']}")
    print(f"Total Rows Flowing Through: {meta['final_rows']} (raw={meta['raw_rows']}, duplicates_flagged={meta['duplicates_flagged']}, deduplicated={meta['deduplicated']})")
    print(f"Split Config -> test_size={test_size}, train_size={train_size}, random_state={random_state}, target={target_col}")
    print(f"==========================================================")

    X_tr, X_te, y_tr, y_te = split_dataset_controlled(
        df,
        target_col=target_col,
        test_size=test_size,
        train_size=train_size,
        random_state=random_state,
    )
    print(f"Train samples: {len(X_tr)} | Test samples: {len(X_te)} | Combined Split Total: {len(X_tr) + len(X_te)}")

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
    return analyzed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run ML and DL ensembles on public or private Strava dataset.")
    parser.add_argument("--dataset", choices=["public", "private", "both"], default=SELECTED_DATASET)
    parser.add_argument("--test-size", type=float, default=TEST_SIZE)
    parser.add_argument("--train-size", type=float, default=TRAIN_SIZE)
    parser.add_argument("--random-state", type=int, default=RANDOM_STATE)
    parser.add_argument("--target", choices=["raw_activity_type", "true_motion_class"], default=TARGET_COLUMN)
    parser.add_argument("--deduplicate", action="store_true", default=DEDUPLICATE_PRIVATE, help="Remove exact duplicate rows in private dataset")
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
            deduplicate=args.deduplicate,
        )


if __name__ == "__main__":
    main()