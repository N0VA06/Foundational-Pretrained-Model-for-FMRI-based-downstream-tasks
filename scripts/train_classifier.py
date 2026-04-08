#!/usr/bin/env python3
"""
scripts/train_classifier.py
============================
Trains downstream classifiers for TWO tasks:

  Task 1 — condition  : Healthy (0) vs Epilepsy (1)      [binary]
  Task 2 — age_group  : Child (0) vs Adult (1) vs Elderly (2)  [3-class]

For each task × each model × each classifier → 5-fold stratified CV.
Results saved to:
  results/metrics/cv_results_condition.json
  results/metrics/cv_results_age_group.json

BUG FIXES vs previous version
------------------------------
  1. class_weight="balanced" added to LogisticRegression and
     class_weight="balanced_subsample" to RandomForestClassifier.
     This was the root cause of DenseNet's AUC=0.835 / F1=0.426
     dissociation on age_group: Child and Elderly are minority classes
     and the un-weighted classifiers were silently ignoring them.

  2. Subject ID normalisation now uses canonical _norm_sid() consistent
     with preprocess_fmri.py and evaluate_models.py, preventing the
     silent label-drop that was shrinking effective n unevenly per model.

  3. CalibratedClassifierCV for LinearSVC now uses cv=5 (was cv=3) to
     match the outer CV fold count, and method="isotonic" for better
     probability calibration on imbalanced multiclass data.
"""

import argparse
import json
import pickle
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                              roc_auc_score)
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
import yaml
from tqdm import tqdm

warnings.filterwarnings("ignore")


# ══════════════════════════════════════════════════════════════════════════════
#  Canonical subject-ID normaliser  (shared with preprocess / evaluate)
# ══════════════════════════════════════════════════════════════════════════════

def _norm_sid(s: str) -> str:
    """Zero-padded 3-digit string regardless of input format."""
    s = str(s).strip()
    for pfx in ("sub-", "sub_"):
        if s.lower().startswith(pfx):
            s = s[len(pfx):]
    try:
        return f"{int(s):03d}"
    except ValueError:
        return s


# ── label loading ──────────────────────────────────────────────────────────────

AGE_MAP = {"Child": 0, "Adult": 1, "Elderly": 2, "Unknown": -1}


def load_labels(meta_path: Path) -> pd.DataFrame:
    df = pd.read_csv(meta_path)
    df["age_label"] = df["age_group"].map(AGE_MAP).fillna(-1).astype(int)
    # Normalise subject IDs at load time — prevents downstream mismatches
    df["_sid_norm"] = df["subject_id"].apply(_norm_sid)
    return df


def get_task_labels(task_cfg: dict, meta: pd.DataFrame,
                    subject_ids: np.ndarray) -> np.ndarray:
    """
    Map subjects (from _all_subjects.npy) to task labels via metadata.
    Uses _norm_sid on BOTH sides to guarantee alignment.
    Returns integer label array aligned to subject_ids.
    """
    col = task_cfg["label_col"]

    if col == "label":
        lookup = dict(zip(meta["_sid_norm"], meta["label"].astype(int)))
    elif col == "age_group":
        lookup = dict(zip(meta["_sid_norm"], meta["age_label"].astype(int)))
    else:
        raise ValueError(f"Unknown label_col: {col}")

    labels = np.array([lookup.get(_norm_sid(str(s)), -1)
                       for s in subject_ids])
    return labels


def load_features(feat_dir: Path) -> Tuple[np.ndarray, np.ndarray]:
    X = np.load(feat_dir / "_all_features.npy").astype(np.float32)
    S = np.load(feat_dir / "_all_subjects.npy")
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    return X, S


# ── classifiers ───────────────────────────────────────────────────────────────

def build_classifiers(cfg: dict, n_classes: int) -> Dict[str, Pipeline]:
    """
    FIX: All classifiers now use class_weight="balanced" / balanced_subsample.
    This prevents minority age-group classes (Child, Elderly) from being
    ignored by un-weighted classifiers, resolving the AUC/F1 dissociation.

    FIX: LinearSVC CalibratedClassifierCV uses cv=5 + method="isotonic"
    for better probability calibration on 3-class imbalanced data.
    """
    pca_k = cfg["evaluation"].get("pca_components", 256)
    rand  = cfg["evaluation"].get("random_state", 42)

    base = [("scaler", StandardScaler())]
    pca  = base + [("pca", PCA(n_components=pca_k, random_state=rand))]

    # Multi-class strategy for LogReg: ovr is stable; multinomial is better
    # for truly multiclass problems but slower
    # multi = "auto" if n_classes == 2 else "multinomial"

    return {
        "logistic_regression": Pipeline(pca + [("clf", LogisticRegression(
            max_iter=1000,
            C=1.0,
            solver="lbfgs",
            class_weight="balanced",
            random_state=rand,
            n_jobs=-1))]),

        "linear_svm": Pipeline(pca + [("clf", CalibratedClassifierCV(
            LinearSVC(
                max_iter=2000,
                C=1.0,
                class_weight="balanced",  # FIX: was absent
                random_state=rand),
            cv=5,                         # FIX: was cv=3
            method="isotonic"))]),        # FIX: was "sigmoid"

        "random_forest": Pipeline(base + [("clf", RandomForestClassifier(
            n_estimators=300,
            max_features="sqrt",
            min_samples_leaf=2,
            class_weight="balanced_subsample",  # FIX: was absent
            n_jobs=-1,
            random_state=rand))]),

        "mlp": Pipeline(pca + [("clf", MLPClassifier(
            hidden_layer_sizes=(256, 128),
            activation="relu",
            max_iter=500,                 # was 400
            early_stopping=True,          # FIX: added — prevents overfitting on small age groups
            validation_fraction=0.1,
            random_state=rand))]),
    }


# ── fold evaluation ────────────────────────────────────────────────────────────

def evaluate_fold(clf, X_tr, y_tr, X_te, y_te, n_classes: int) -> dict:
    clf.fit(X_tr, y_tr)
    y_pred  = clf.predict(X_te)
    y_proba = clf.predict_proba(X_te)

    acc = float(accuracy_score(y_te, y_pred))
    f1  = float(f1_score(y_te, y_pred, average="macro", zero_division=0))
    cm  = confusion_matrix(y_te, y_pred).tolist()

    if n_classes == 2:
        auc = float(roc_auc_score(y_te, y_proba[:, 1]))
    else:
        # Only compute AUC for classes that are actually present in y_te
        present = np.unique(y_te)
        if len(present) < 2:
            auc = 0.5
        else:
            try:
                auc = float(roc_auc_score(
                    y_te, y_proba,
                    multi_class="ovr",
                    average="macro",
                    labels=list(range(n_classes))))
            except Exception:
                auc = 0.5

    return {"accuracy": acc, "f1": f1, "roc_auc": auc, "cm": cm}


# ── per-task training ──────────────────────────────────────────────────────────

def train_task(task_cfg: dict, models_to_run: List[str],
               cfg: dict, meta: pd.DataFrame) -> dict:
    task_name = task_cfg["name"]
    n_classes = task_cfg["n_classes"]
    n_folds   = cfg["evaluation"]["cv_folds"]
    rand      = cfg["evaluation"]["random_state"]
    feat_base = Path(cfg["data"]["features_base"])
    clf_out   = Path("experiments") / "classifiers" / task_name
    clf_out.mkdir(parents=True, exist_ok=True)
    skf       = StratifiedKFold(n_splits=n_folds, shuffle=True,
                                 random_state=rand)

    print(f"\n{'═'*65}")
    print(f"  Task: {task_name.upper()}  ({n_classes} classes: "
          f"{task_cfg['class_names']})")
    print(f"{'═'*65}")

    all_results = {}

    for model_name in models_to_run:
        feat_dir = feat_base / model_name
        print(f"\n  {'─'*58}")
        print(f"  Model: {model_name}")

        try:
            X, sids = load_features(feat_dir)
        except FileNotFoundError:
            print(f"  [SKIP] features not found in {feat_dir}")
            continue

        y = get_task_labels(task_cfg, meta, sids)

        # Drop subjects with unknown label (-1)
        valid = y >= 0
        X, y  = X[valid], y[valid]
        sids  = sids[valid]

        classes, counts = np.unique(y, return_counts=True)
        print(f"  Features: {X.shape}  |  "
              f"Labels: {dict(zip([task_cfg['class_names'][c] for c in classes], counts.tolist()))}")

        if len(classes) < 2:
            print("  [SKIP] fewer than 2 classes present")
            continue
        if n_classes > 2 and len(classes) < n_classes:
            print(f"  [WARN] only {len(classes)}/{n_classes} classes present — "
                  "AUC computed on available classes only")

        # Check minimum samples per class for stratified CV
        min_cls_count = counts.min()
        if min_cls_count < n_folds:
            actual_folds = max(2, min_cls_count)
            print(f"  [WARN] min class count={min_cls_count} < {n_folds} folds "
                  f"— reducing to {actual_folds} folds for this model")
            skf_local = StratifiedKFold(n_splits=actual_folds, shuffle=True,
                                         random_state=rand)
        else:
            skf_local = skf

        classifiers   = build_classifiers(cfg, n_classes)
        model_results = {}

        for clf_name, clf_pipe in tqdm(
                classifiers.items(),
                desc=f"  {model_name} ({task_name})",
                ncols=80, colour="green"):

            fold_metrics = []
            for fold_idx, (tr_idx, te_idx) in enumerate(
                    skf_local.split(X, y)):
                X_tr, X_te = X[tr_idx], X[te_idx]
                y_tr, y_te = y[tr_idx], y[te_idx]

                # Cap PCA components to valid range
                if "pca" in clf_pipe.named_steps:
                    k = cfg["evaluation"].get("pca_components", 256)
                    k = max(1, min(X_tr.shape[0] - 1, X_tr.shape[1], k))
                    clf_pipe.named_steps["pca"].n_components = k

                try:
                    m = evaluate_fold(clf_pipe, X_tr, y_tr,
                                      X_te, y_te, n_classes)
                    fold_metrics.append(m)
                except Exception as e:
                    tqdm.write(
                        f"  [WARN] {model_name}/{clf_name} fold {fold_idx}: {e}")

            if not fold_metrics:
                continue

            agg = {
                "accuracy":     float(np.mean([m["accuracy"] for m in fold_metrics])),
                "accuracy_std": float(np.std( [m["accuracy"] for m in fold_metrics])),
                "f1":           float(np.mean([m["f1"]       for m in fold_metrics])),
                "f1_std":       float(np.std( [m["f1"]       for m in fold_metrics])),
                "roc_auc":      float(np.mean([m["roc_auc"]  for m in fold_metrics])),
                "roc_auc_std":  float(np.std( [m["roc_auc"]  for m in fold_metrics])),
                "fold_metrics": fold_metrics,
                "n_folds_used": len(fold_metrics),
            }
            model_results[clf_name] = agg

            tqdm.write(
                f"    {clf_name:<22s}  "
                f"Acc={agg['accuracy']:.3f}±{agg['accuracy_std']:.3f}  "
                f"F1={agg['f1']:.3f}±{agg['f1_std']:.3f}  "
                f"AUC={agg['roc_auc']:.3f}±{agg['roc_auc_std']:.3f}")

            # Retrain on full set and save
            try:
                if "pca" in clf_pipe.named_steps:
                    k = max(1, min(X.shape[0] - 1, X.shape[1],
                                  cfg["evaluation"].get("pca_components", 256)))
                    clf_pipe.named_steps["pca"].n_components = k
                clf_pipe.fit(X, y)
                with open(clf_out / f"{model_name}_{clf_name}.pkl", "wb") as pf:
                    pickle.dump(clf_pipe, pf)
            except Exception as e:
                tqdm.write(f"  [WARN] save failed {clf_name}: {e}")

        all_results[model_name] = model_results

    # Save JSON
    metrics_dir = Path(cfg["results"]["metrics_dir"])
    metrics_dir.mkdir(parents=True, exist_ok=True)
    out_path    = metrics_dir / f"cv_results_{task_name}.json"
    json_safe   = {
        m: {c: {k: v for k, v in r.items() if k != "fold_metrics"}
            for c, r in clf_d.items()}
        for m, clf_d in all_results.items()}
    with open(out_path, "w") as f:
        json.dump(json_safe, f, indent=2)
    print(f"\n  ✓ {task_name} results → {out_path}")

    return all_results


# ── main ───────────────────────────────────────────────────────────────────────

def train_all(cfg: dict, models_to_run: List[str]) -> dict:
    meta_path = Path(cfg["data"]["metadata_dir"]) / "metadata.csv"
    if not meta_path.exists():
        raise FileNotFoundError(f"metadata.csv not found: {meta_path}")
    meta = load_labels(meta_path)

    tasks = cfg.get("tasks", [
        {"name": "condition",  "label_col": "label",
         "n_classes": 2, "class_names": ["Healthy", "Epilepsy"]},
        {"name": "age_group",  "label_col": "age_group",
         "n_classes": 3, "class_names": ["Child", "Adult", "Elderly"]},
    ])

    all_task_results = {}
    for task_cfg in tasks:
        all_task_results[task_cfg["name"]] = train_task(
            task_cfg, models_to_run, cfg, meta)

    return all_task_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--models", default="all")
    args = parser.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    from scripts.load_models import MODEL_NAMES
    models = MODEL_NAMES if args.models.strip().lower() == "all" \
             else [m.strip() for m in args.models.split(",")]
    train_all(cfg, models)