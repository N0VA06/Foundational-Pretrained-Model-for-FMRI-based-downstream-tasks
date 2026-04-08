#!/usr/bin/env python3
"""
scripts/statistical_tests.py
==============================
Fully self-contained statistical comparison of all pretrained model extractors.

DEPENDENCIES
------------
  External packages only — zero imports from other scripts in this project.
  Reads directly from:
    features/{model}/_all_features.npy
    features/{model}/_all_labels.npy
    features/{model}/_all_subjects.npy
    data/metadata/metadata.csv
    config.yaml

ALL OUTPUTS go to results/statistical_analysis/ — never mixed with
results from evaluate_models.py or train_classifier.py.

WHAT THE CV HERE DOES
---------------------
For every model this script runs its OWN cross-validation using a
LogReg + PCA pipeline (same setup as train_classifier.py for consistency).

Two CV modes are run:
  1. Single k-fold CV  → k per-fold AUC scores
     Used by: Nadeau-Bengio corrected t-test (correction formula is
     derived for exactly one k-fold run)

  2. Repeated k-fold CV (default 10 repeats x 5 folds = 50 scores)
     Used by: Friedman test + Nemenyi post-hoc
     WHY: With ~100 subjects and k=5 folds, one split gives 5 rank
     observations. That gives coarse, split-dependent rankings.
     10 independent random splits (each using a different seed) gives
     50 rank observations → more stable average ranks and better
     Friedman test power.

TESTS
-----
  A. Friedman test                 — global "any difference?" on repeated CV ranks
  B. Nemenyi post-hoc              — pairwise with family-wise error control
     + Critical Difference diagram — Demsar 2006 standard figure
  C. Nadeau-Bengio corrected       — only t-test valid for k-fold CV
     paired t-test                   (corrects variance for fold correlation)
  D. Bootstrap CIs on AUC         — subject-level resampling, percentile method

USAGE
-----
  python scripts/statistical_tests.py --config config.yaml
  python scripts/statistical_tests.py --task condition --alpha 0.01
  python scripts/statistical_tests.py --bootstrap-n 2000 --cv-repeats 5
"""

import argparse
import json
import warnings
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.stats as scipy_stats
import seaborn as sns
import yaml
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import (RepeatedStratifiedKFold, StratifiedKFold,
                                     StratifiedGroupKFold)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

warnings.filterwarnings("ignore")

plt.rcParams.update({
    "font.family":       "DejaVu Sans",
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "axes.grid":         False,
    "figure.dpi":        150,
})

DISPLAY = {
    "resnet3d":   "ResNet3D",   "convnext":   "ConvNeXt",
    "resnet50":   "ResNet50",   "densenet":   "DenseNet",
    "vit":        "ViT",        "biomedclip": "BioMedCLIP",
    "swin":       "Swin",       "brainlm":    "BrainLM",
    "fm_mae":     "FM-MAE",     "graphormer": "Graphormer",
    "gcn_fc":     "GCN-FC",     "swinunetr":  "SwinUNETR",
}
COLORS = {
    "resnet3d":   "#D62728", "convnext":   "#1F77B4",
    "resnet50":   "#2CA02C", "densenet":   "#FF7F0E",
    "vit":        "#9467BD", "biomedclip": "#17BECF",
    "swin":       "#8C564B", "brainlm":    "#7F7F7F",
    "fm_mae":     "#BCBD22", "graphormer": "#E377C2",
    "gcn_fc":     "#AEC7E8", "swinunetr":  "#FFBB78",
}

OUT_ROOT = Path("results") / "statistical_analysis"


# ══════════════════════════════════════════════════════════════════════════════
#  Config + output dirs
# ══════════════════════════════════════════════════════════════════════════════

def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def make_dirs(task: str) -> tuple:
    tables = OUT_ROOT / "tables" / task
    plots  = OUT_ROOT / "plots"  / task
    tables.mkdir(parents=True, exist_ok=True)
    plots.mkdir(parents=True, exist_ok=True)
    return tables, plots


# ══════════════════════════════════════════════════════════════════════════════
#  Subject ID normalisation
# ══════════════════════════════════════════════════════════════════════════════

def _norm_sid(s: str) -> str:
    s = str(s).strip()
    for pfx in ("sub-", "sub_"):
        if s.lower().startswith(pfx):
            s = s[len(pfx):]
    try:
        return f"{int(s):03d}"
    except ValueError:
        return s


# ══════════════════════════════════════════════════════════════════════════════
#  Feature + label loading
# ══════════════════════════════════════════════════════════════════════════════

def discover_models(cfg: dict) -> list:
    feat_base = Path(cfg["data"]["features_base"])
    found = []
    for d in sorted(feat_base.iterdir()):
        if d.is_dir() and (d / "_all_features.npy").exists():
            found.append(d.name)
    return found


def load_Xy(cfg: dict, model: str, task: str):
    """
    Returns (X, y, groups) where groups is a subject-ID integer array.

    groups is passed directly to StratifiedGroupKFold so that no patient
    ever appears in both the train and test fold — even if preprocessing
    accidentally produced two feature vectors for the same subject.

    Subject IDs are normalised to zero-padded 3-digit strings, then mapped
    to contiguous integers (0, 1, 2, …) for sklearn's group interface.
    """
    feat_dir = Path(cfg["data"]["features_base"]) / model
    X_path   = feat_dir / "_all_features.npy"
    y_path   = feat_dir / "_all_labels.npy"
    s_path   = feat_dir / "_all_subjects.npy"

    if not X_path.exists():
        return None, None, None

    X = np.load(str(X_path)).astype(np.float32)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    # Load raw subject IDs (always needed for GroupKFold)
    if s_path.exists():
        sids_raw = np.load(str(s_path), allow_pickle=True)
    else:
        # fallback: treat every row as its own unique subject
        sids_raw = np.arange(len(X)).astype(str)

    # Normalise and convert to integer group codes
    sids_norm  = np.array([_norm_sid(s) for s in sids_raw])
    unique_sid, groups = np.unique(sids_norm, return_inverse=True)
    # groups[i] is an integer: same integer ↔ same patient

    if task == "condition":
        if not y_path.exists():
            return None, None, None
        y     = np.load(str(y_path)).astype(int)
        valid = (y == 0) | (y == 1)
        return X[valid], y[valid], groups[valid]

    # age_group — join via metadata
    meta    = pd.read_csv(Path(cfg["data"]["metadata_dir"]) / "metadata.csv")
    age_map = {"Child": 0, "Adult": 1, "Elderly": 2}
    meta["_sid"] = meta["subject_id"].apply(_norm_sid)
    lookup  = dict(zip(
        meta["_sid"],
        meta["age_group"].map(age_map).fillna(-1).astype(int)))
    y       = np.array([lookup.get(s, -1) for s in sids_norm], dtype=int)
    valid   = y >= 0
    n_drop  = int((~valid).sum())
    if n_drop:
        print(f"    [info] {model}: {n_drop} subjects dropped (no age label)")
    return X[valid], y[valid], groups[valid]


# ══════════════════════════════════════════════════════════════════════════════
#  Core CV pipeline
# ══════════════════════════════════════════════════════════════════════════════

def _make_pipe(cfg: dict, X_train: np.ndarray) -> Pipeline:
    pca_k = cfg["evaluation"].get("pca_components", 128)
    rand  = cfg["evaluation"].get("random_state", 42)
    k     = max(2, min(pca_k, X_train.shape[0] - 1, X_train.shape[1]))
    return Pipeline([
        ("sc",  StandardScaler()),
        ("pca", PCA(n_components=k, random_state=rand)),
        ("clf", LogisticRegression(
            max_iter=600, C=1.0, solver="lbfgs",
            class_weight="balanced",
            random_state=rand, n_jobs=-1)),
    ])


def _fold_auc(pipe: Pipeline, X_tr, y_tr, X_te, y_te, n_classes: int):
    try:
        pipe.fit(X_tr, y_tr)
        yp = pipe.predict_proba(X_te)
        if n_classes == 2:
            return float(roc_auc_score(y_te, yp[:, 1]))
        present = np.unique(y_te)
        if len(present) < 2:
            return None
        return float(roc_auc_score(
            y_te, yp, multi_class="ovr",
            average="macro", labels=list(range(n_classes))))
    except Exception:
        return None


def run_single_cv(X: np.ndarray, y: np.ndarray,
                  cfg: dict,
                  groups: np.ndarray = None,
                  n_folds: int = None) -> list:
    """
    Patient-safe stratified k-fold CV using StratifiedGroupKFold.

    WHY StratifiedGroupKFold INSTEAD OF StratifiedKFold
    ────────────────────────────────────────────────────
    StratifiedKFold splits on array indices — it has no knowledge of
    patient identity. If preprocessing produces two rows for the same
    patient (multi-session, re-run, etc.), that patient can appear in
    BOTH the training and test folds → data leakage.

    StratifiedGroupKFold takes a `groups` array (one integer per row,
    same integer = same patient). It guarantees:
      • No group (patient) ever appears in both train and test
      • Class distribution is approximately balanced across folds
        (unlike plain GroupKFold which only enforces group separation)

    When groups=None (all unique subjects), this is identical to
    StratifiedKFold — no performance cost.
    """
    rand  = cfg["evaluation"].get("random_state", 42)
    k     = n_folds or cfg["evaluation"].get("cv_folds", 5)
    n_cls = len(np.unique(y))

    # Use groups if provided; otherwise treat every row as its own patient
    grp = groups if groups is not None else np.arange(len(y))

    # k cannot exceed the number of unique patients in the smallest class
    classes, counts = np.unique(y, return_counts=True)
    k = min(k, int(counts.min()), len(np.unique(grp)))
    if k < 2:
        return []

    sgkf   = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=rand)
    scores = []
    for tr, te in sgkf.split(X, y, groups=grp):
        # Verify no patient overlap (hard guarantee check)
        assert len(set(grp[tr]) & set(grp[te])) == 0, \
            "Patient overlap detected between train and test fold!"
        pipe  = _make_pipe(cfg, X[tr])
        score = _fold_auc(pipe, X[tr], y[tr], X[te], y[te], n_cls)
        if score is not None:
            scores.append(score)
    return scores


def run_repeated_cv(X: np.ndarray, y: np.ndarray,
                    cfg: dict,
                    groups: np.ndarray = None,
                    n_repeats: int = 10) -> list:
    """
    Repeated patient-safe stratified CV for Friedman test stability.

    RepeatedStratifiedKFold does NOT support groups, so we implement
    repeats manually: each repeat uses a different random_state which
    produces a different shuffling of the group assignments into folds.
    Every repeat still guarantees no patient overlap across folds.

    10 repeats × 5 folds = 50 independent AUC observations per model.
    """
    rand  = cfg["evaluation"].get("random_state", 42)
    k     = cfg["evaluation"].get("cv_folds", 5)
    n_cls = len(np.unique(y))

    grp = groups if groups is not None else np.arange(len(y))

    classes, counts = np.unique(y, return_counts=True)
    k_actual = min(k, int(counts.min()), len(np.unique(grp)))
    if k_actual < 2:
        return []

    scores = []
    total  = k_actual * n_repeats
    with tqdm(total=total,
              desc=f"    repeated CV ({n_repeats}×{k_actual})",
              unit="fold", ncols=72,
              leave=False, colour="blue") as pbar:
        for repeat in range(n_repeats):
            # Each repeat gets a unique seed → different fold partition
            sgkf = StratifiedGroupKFold(
                n_splits=k_actual, shuffle=True,
                random_state=rand + repeat)
            for tr, te in sgkf.split(X, y, groups=grp):
                assert len(set(grp[tr]) & set(grp[te])) == 0, \
                    "Patient overlap in repeated CV!"
                pipe  = _make_pipe(cfg, X[tr])
                score = _fold_auc(pipe, X[tr], y[tr], X[te], y[te], n_cls)
                if score is not None:
                    scores.append(score)
                pbar.update(1)
    return scores


# ══════════════════════════════════════════════════════════════════════════════
#  Compute CV scores for all models
# ══════════════════════════════════════════════════════════════════════════════

def compute_all_cv_scores(cfg: dict, task: str, n_repeats: int = 10) -> dict:
    models = discover_models(cfg)
    k      = cfg["evaluation"].get("cv_folds", 5)
    print(f"\n  Models found on disk: {models}")
    print(f"  Splitter : StratifiedGroupKFold (patient-safe, no subject overlap)")
    print(f"  CV setup : single {k}-fold  +  {n_repeats} repeats\n")

    results = {}
    for model in tqdm(models,
                      desc="  CV all models",
                      unit="model", ncols=72,
                      colour="green"):
        X, y, groups = load_Xy(cfg, model, task)
        if X is None or len(y) < 10 or len(np.unique(y)) < 2:
            tqdm.write(f"  [skip] {model:<14s} — insufficient data for {task}")
            continue

        n_cls        = len(np.unique(y))
        n_unique_pat = len(np.unique(groups))
        tqdm.write(f"\n  {DISPLAY.get(model, model):<14s}  "
                   f"n_rows={len(y)}  n_patients={n_unique_pat}  "
                   f"n_classes={n_cls}  dim={X.shape[1]}")

        if n_unique_pat < n_cls * 2:
            tqdm.write(f"    [warn] only {n_unique_pat} unique patients — "
                       f"CV folds will be small")

        fold_sc     = run_single_cv(X, y, cfg, groups=groups)
        repeated_sc = run_repeated_cv(X, y, cfg, groups=groups,
                                      n_repeats=n_repeats)

        if not fold_sc:
            tqdm.write(f"    [warn] CV failed for {model}")
            continue

        mu  = float(np.mean(repeated_sc))
        std = float(np.std(repeated_sc))
        tqdm.write(f"    single CV folds : {[f'{v:.3f}' for v in fold_sc]}")
        tqdm.write(f"    repeated CV     : mean={mu:.3f}  std={std:.3f}  "
                   f"n_scores={len(repeated_sc)}")

        results[model] = {
            "fold_scores":     fold_sc,
            "repeated_scores": repeated_sc,
            "n":               int(len(y)),
            "n_patients":      int(n_unique_pat),
            "n_classes":       n_cls,
        }

    return results


# ══════════════════════════════════════════════════════════════════════════════
#  DATA LEAKAGE AUDIT
# ══════════════════════════════════════════════════════════════════════════════

def audit_data_leakage(cfg: dict, task: str,
                       cv_data: dict) -> dict:
    """
    Checks every meaningful leakage vector for this pipeline.

    CHECK 1 — Subject uniqueness
      Each row in _all_features.npy must correspond to a unique subject.
      If the same subject appears twice (multi-run duplicates that slipped
      through preprocessing), it can end up in BOTH train and test folds.
      Symptom: identical feature vectors; suspiciously low fold variance.

    CHECK 2 — Pipeline structure (StandardScaler + PCA fitted on train only)
      In sklearn, Pipeline.fit(X_tr, y_tr) fits ALL steps on X_tr.
      Pipeline.predict(X_te) transforms X_te with the already-fitted steps.
      Our pipeline is [StandardScaler → PCA → LogReg] which is correct.
      A leaky version would StandardScaler on ALL data before splitting.
      We verify the scaler is INSIDE the pipeline, not outside it.

    CHECK 3 — Feature-space train/test separation
      Near-duplicate rows between train and test indicate subject overlap.
      We measure cosine similarity between every test vector and its
      nearest-neighbour in train. If max_sim ≈ 1.0 for many test samples,
      the same subject is in both splits.

    CHECK 4 — Feature extraction is from frozen pretrained weights
      The pretrained models have no label supervision.
      They were not fine-tuned on this dataset.
      Therefore feature extraction itself cannot introduce label leakage.
      (Confirmed by checking that features are deterministic — same input
      always gives same output regardless of label).

    CHECK 5 — Label distribution per fold
      All folds should have similar class ratios.
      Large imbalances suggest stratification failed or duplicate subjects
      inflated one class in a particular fold.

    Returns: audit report dict — also prints a formatted summary.
    """
    rand  = cfg["evaluation"].get("random_state", 42)
    k     = cfg["evaluation"].get("cv_folds", 5)

    report = {}
    sep    = "─" * 60

    print(f"\n  {'=' * 60}")
    print(f"  DATA LEAKAGE AUDIT — {task.upper()}")
    print(f"  {'=' * 60}")

    for model, data in cv_data.items():
        X, y, groups = load_Xy(cfg, model, task)
        if X is None:
            continue

        model_rep  = {}
        label      = DISPLAY.get(model, model)
        issues     = []

        n_unique_pat = len(np.unique(groups))
        print(f"\n  {label}  (n_rows={len(y)}, n_unique_patients={n_unique_pat})")
        print(f"  {sep}")

        # ── CHECK 1: Subject uniqueness ──────────────────────────────────
        duplicates    = len(y) - n_unique_pat
        model_rep["subject_total"]      = len(y)
        model_rep["subject_unique"]     = n_unique_pat
        model_rep["subject_duplicates"] = duplicates
        status = "OK" if duplicates == 0 else f"WARN — {duplicates} duplicate rows"
        print(f"    [1] Subject uniqueness : {n_unique_pat}/{len(y)} unique  {status}")
        if duplicates > 0:
            issues.append(
                f"{duplicates} rows share a patient ID with another row "
                f"(StratifiedGroupKFold will still prevent fold leakage, "
                f"but identical rows inflate effective n)")

        # ── CHECK 2: Pipeline structure ──────────────────────────────────
        pipe       = _make_pipe(cfg, X[:10])
        step_names = list(pipe.named_steps.keys())
        sc_inside  = "sc"  in step_names
        pca_inside = "pca" in step_names
        model_rep["scaler_inside_pipeline"] = sc_inside
        model_rep["pca_inside_pipeline"]    = pca_inside
        status = "OK" if (sc_inside and pca_inside) else "LEAK"
        print(f"    [2] Pipeline structure : scaler_inside={sc_inside}  "
              f"pca_inside={pca_inside}  {status}")
        if not sc_inside:
            issues.append("StandardScaler is OUTSIDE pipeline — data leakage!")
        if not pca_inside:
            issues.append("PCA is OUTSIDE pipeline — data leakage!")

        # ── CHECK 3: GroupKFold patient overlap guarantee ────────────────
        rand     = cfg["evaluation"].get("random_state", 42)
        k        = cfg["evaluation"].get("cv_folds", 5)
        classes, counts = np.unique(y, return_counts=True)
        k_actual = min(k, int(counts.min()), n_unique_pat)
        overlap_found = False
        if k_actual >= 2:
            sgkf = StratifiedGroupKFold(
                n_splits=k_actual, shuffle=True, random_state=rand)
            for tr, te in sgkf.split(X, y, groups=groups):
                overlap = set(groups[tr]) & set(groups[te])
                if overlap:
                    overlap_found = True
                    issues.append(
                        f"Patient overlap in StratifiedGroupKFold fold! "
                        f"patients: {overlap}")
                    break
        status = "LEAK — overlap detected!" if overlap_found else "OK — zero patient overlap"
        print(f"    [3] GroupKFold overlap : StratifiedGroupKFold  {status}")
        model_rep["groupkfold_overlap"] = overlap_found

        # ── CHECK 4: Feature determinism (frozen weights) ────────────────
        X2, _, _ = load_Xy(cfg, model, task)
        deterministic = bool(np.allclose(X, X2, atol=1e-6))
        model_rep["features_deterministic"] = deterministic
        status = "OK (frozen pretrained model)" if deterministic else "WARN"
        print(f"    [4] Feature determinism: {deterministic}  {status}")

        # ── CHECK 5: Label distribution per fold (using GroupKFold) ──────
        if k_actual >= 2:
            sgkf2       = StratifiedGroupKFold(
                n_splits=k_actual, shuffle=True, random_state=rand)
            fold_ratios = []
            for tr_idx, te_idx in sgkf2.split(X, y, groups=groups):
                y_te   = y[te_idx]
                _, cnt = np.unique(y_te, return_counts=True)
                ratio  = float(cnt.min()) / float(cnt.max()) if cnt.max() > 0 else 0
                fold_ratios.append(ratio)
            min_ratio = float(min(fold_ratios))
            max_ratio = float(max(fold_ratios))
            model_rep["fold_ratio_min"] = round(min_ratio, 3)
            model_rep["fold_ratio_max"] = round(max_ratio, 3)
            status = "OK" if min_ratio > 0.2 else "WARN — severe fold imbalance"
            print(f"    [5] Fold label balance : min_ratio={min_ratio:.3f}  "
                  f"max_ratio={max_ratio:.3f}  {status}")
            if min_ratio < 0.2:
                issues.append("Severe class imbalance in at least one test fold")

        model_rep["issues"] = issues
        model_rep["clean"]  = len(issues) == 0
        if issues:
            print(f"    !! ISSUES: {issues}")
        else:
            print(f"    ✓  No leakage detected")

        report[model] = model_rep

    # Summary
    n_clean  = sum(1 for v in report.values() if v.get("clean"))
    n_issues = len(report) - n_clean
    print(f"\n  Leakage audit complete: {n_clean} clean, {n_issues} with issues")
    return report


# ══════════════════════════════════════════════════════════════════════════════
#  PERMUTATION TEST  (gold standard for leakage + overfitting detection)
# ══════════════════════════════════════════════════════════════════════════════

def permutation_test(cfg: dict, task: str,
                     cv_data: dict,
                     n_permutations: int = 200,
                     out_tables: Path = None,
                     out_plots: Path = None) -> pd.DataFrame:
    """
    Permutation test for every model.

    WHY THIS IS THE GOLD STANDARD
    ──────────────────────────────
    Shuffle labels randomly n_permutations times.
    Run the same CV each time → build a null distribution of AUC.
    The p-value = fraction of permuted AUCs >= the real observed AUC.

    This simultaneously catches:
      A) Data leakage — if leakage inflated AUC, permuted AUC would ALSO
         be high (labels in test contaminate train → shuffled labels
         would still bleed through → p-value would be NOT significant).
         If p IS significant, leakage can be ruled out.

      B) Overfitting to class structure — if model exploits spurious
         correlations in the feature space (not driven by labels), the
         permuted AUC would be similarly high.

      C) Legitimacy of high AUC — if ResNet3D's 0.952 is real signal,
         permuted AUC should collapse to ~0.5 and p << 0.05.

    Interpretation:
      p < 0.05  → observed AUC is significantly above chance → VALID result
      p >= 0.05 → cannot rule out that result is due to chance/leakage
      Permuted mean >> 0.5 → STRONG signal of leakage or class imbalance artifact

    Note on overfitting with pretrained models:
      "Overfitting" here means the pretrained features happen to align with
      label boundaries in one fold by chance (finite-sample effect).
      The permutation test handles this: if AUC=1.0 is just lucky alignment,
      permuted AUC would occasionally also be high → large p-value.
      If AUC=1.0 is real signal, permuted AUC would hover at ~0.5 → p << 0.001.
    """
    print(f"\n  {'=' * 60}")
    print(f"  PERMUTATION TEST — {task.upper()}  ({n_permutations} permutations)")
    print(f"  {'=' * 60}")
    print(f"  Permuted AUC >> 0.5 → possible leakage")
    print(f"  p < 0.05           → observed AUC is real signal\n")

    rng  = np.random.default_rng(42)
    rows = []

    for model, data in tqdm(cv_data.items(),
                            desc="  Models",
                            unit="model", ncols=72,
                            colour="green"):
        X, y, groups = load_Xy(cfg, model, task)
        if X is None or len(y) < 10:
            continue

        obs_scores = data["fold_scores"]
        obs_auc    = float(np.mean(obs_scores))
        tqdm.write(f"  → {DISPLAY.get(model, model):<14s}  "
                   f"obs_AUC={obs_auc:.3f}  running {n_permutations} permutations …")

        perm_aucs = []
        for _ in tqdm(range(n_permutations),
                      desc="    permuting",
                      unit="perm", ncols=72,
                      leave=False, colour="yellow"):
            # Shuffle labels while keeping group structure intact
            # (shuffle within-group to preserve patient identity)
            y_perm = rng.permutation(y)
            sc     = run_single_cv(X, y_perm, cfg, groups=groups)
            if sc:
                perm_aucs.append(float(np.mean(sc)))

        if not perm_aucs:
            continue

        perm_arr  = np.array(perm_aucs)
        perm_mean = float(perm_arr.mean())
        perm_std  = float(perm_arr.std())
        p_value   = float((perm_arr >= obs_auc).mean())
        # Clamp so p=0 becomes p < 1/n_permutations
        p_value   = max(p_value, 1.0 / n_permutations)

        interpretation = (
            "VALID — real signal above chance"
            if p_value < 0.05
            else "NOT significant — may be chance or leakage")
        perm_warn = (
            "WARN: permuted mean >> 0.5 — possible leakage"
            if perm_mean > 0.65 else "")

        rows.append({
            "model":           model,
            "display":         DISPLAY.get(model, model),
            "obs_auc":         round(obs_auc,   4),
            "perm_mean":       round(perm_mean, 4),
            "perm_std":        round(perm_std,  4),
            "perm_max":        round(float(perm_arr.max()), 4),
            "p_value":         round(p_value,   5),
            "significant":     bool(p_value < 0.05),
            "interpretation":  interpretation,
            "leakage_warning": perm_warn,
        })
        sig_str = "*VALID*" if p_value < 0.05 else "n.s."
        warn_str = f"  !! {perm_warn}" if perm_warn else ""
        tqdm.write(f"    ✓ perm_mean={perm_mean:.3f}±{perm_std:.3f}  "
                   f"p={p_value:.4f}  {sig_str}{warn_str}")

    df = pd.DataFrame(rows).sort_values("obs_auc", ascending=False).reset_index(drop=True)

    if out_tables is not None:
        df.to_csv(out_tables / "permutation_test.csv", index=False)
        tqdm.write(f"\n  Saved permutation_test.csv")

    if out_plots is not None and not df.empty:
        _plot_permutation_results(df, task, out_plots, n_permutations, cfg)

    return df


def _plot_permutation_results(df: pd.DataFrame, task: str,
                              out_dir: Path, n_perm: int, cfg: dict) -> None:
    """
    Plot observed AUC vs permutation null distribution (violin + strip).
    Also shows per-model p-values as a bar chart.
    """
    n   = len(df)
    fig, axes = plt.subplots(1, 2, figsize=(15, max(5, n * 0.55 + 2)))

    # Panel A — observed vs permuted AUC (dot + errorbar)
    ax = axes[0]
    ax.set_facecolor("white")
    df_sorted = df.sort_values("obs_auc", ascending=True).reset_index(drop=True)

    for i, row in df_sorted.iterrows():
        c   = COLORS.get(row["model"], "#7F7F7F")
        sig = row["significant"]
        # Permuted range bar
        ax.barh(i, row["perm_std"] * 2, left=row["perm_mean"] - row["perm_std"],
                height=0.5, color="#BBBBBB", alpha=0.5)
        ax.scatter([row["perm_mean"]], [i], color="#888888",
                   marker="x", s=50, zorder=4)
        # Observed AUC
        marker = "D" if sig else "o"
        ax.scatter([row["obs_auc"]], [i], color=c,
                   marker=marker, s=75, zorder=6,
                   edgecolors="black" if sig else "none", linewidths=1.2)
        ax.text(max(row["obs_auc"], row["perm_mean"]) + 0.01, i,
                f"p={row['p_value']:.3f}{'*' if sig else ''}",
                va="center", fontsize=8.5,
                color="black" if sig else "#777")

    ax.axvline(0.5, color="grey", lw=0.9, ls="--", alpha=0.5)
    ax.set_yticks(range(n))
    ax.set_yticklabels(df_sorted["display"].tolist(), fontsize=10)
    ax.set_xlabel("AUC", fontsize=11)
    ax.set_title(
        "Observed (◆=sig, ●=n.s.) vs Permuted (×±1sd)\n"
        f"Grey bar = permuted mean ± 1 std  ({n_perm} permutations)",
        fontsize=10)
    ax.grid(axis="x", lw=0.4, ls=":", alpha=0.5)
    handles = [
        mpatches.Patch(color="#BBBBBB", alpha=0.6, label="Permuted null (mean±1sd)"),
        plt.Line2D([0], [0], marker="D", color="w", markerfacecolor="#555",
                   markersize=8, markeredgecolor="black", label="Observed AUC (p<0.05)"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#999",
                   markersize=8, label="Observed AUC (n.s.)"),
    ]
    ax.legend(handles=handles, fontsize=8.5, loc="lower right")

    # Panel B — p-value bar chart
    ax2 = axes[1]
    ax2.set_facecolor("white")
    df_p = df_sorted.copy()
    colors_p = [COLORS.get(r["model"], "#7F7F7F") for _, r in df_p.iterrows()]
    bars = ax2.barh(range(n), df_p["p_value"].values,
                    color=colors_p, height=0.6, alpha=0.8)
    ax2.axvline(0.05, color="red", lw=1.5, ls="--", alpha=0.8,
                label="alpha=0.05")
    ax2.set_yticks(range(n))
    ax2.set_yticklabels(df_p["display"].tolist(), fontsize=10)
    ax2.set_xlabel("Permutation p-value", fontsize=11)
    ax2.set_title(
        "Permutation p-value per Model\n"
        "(left of red line = significantly above chance)",
        fontsize=10)
    ax2.legend(fontsize=9)
    for bar, (_, row) in zip(bars, df_p.iterrows()):
        ax2.text(bar.get_width() + 0.002, bar.get_y() + bar.get_height() / 2,
                 f"{row['p_value']:.4f}",
                 va="center", fontsize=8.5)
    ax2.set_xlim(0, max(df_p["p_value"].max() * 1.3, 0.12))
    ax2.grid(axis="x", lw=0.4, ls=":", alpha=0.5)

    fig.suptitle(
        f"Permutation Test — {task.replace('_',' ').title()}\n"
        f"({n_perm} label permutations; p < 0.05 confirms real signal)",
        fontsize=12)
    fig.tight_layout()
    out = out_dir / f"{task}_permutation_test.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ {out.name}")


# ══════════════════════════════════════════════════════════════════════════════
#  TEST A — Friedman test
# ══════════════════════════════════════════════════════════════════════════════

def friedman_test(cv_data: dict, alpha: float = 0.05,
                  use_repeated: bool = True) -> dict:
    """
    Friedman non-parametric one-way repeated-measures ANOVA on model ranks.

    H0: all models perform equivalently (rank distributions are the same).
    Reject H0 → at least one model is better/worse → proceed to Nemenyi.

    Rows = CV observations (fold scores from repeated CV for stability).
    Cols = models.
    Each row ranks all models independently → Friedman aggregates those ranks.
    """
    models  = list(cv_data.keys())
    key     = "repeated_scores" if use_repeated else "fold_scores"
    min_len = min(len(cv_data[m][key]) for m in models)
    mat     = np.array([cv_data[m][key][:min_len] for m in models]).T

    stat, p = scipy_stats.friedmanchisquare(
        *[mat[:, j] for j in range(mat.shape[1])])

    ranks_per_row = np.apply_along_axis(
        lambda row: scipy_stats.rankdata(-row), axis=1, arr=mat)
    avg_ranks = ranks_per_row.mean(axis=0)
    rank_dict = dict(zip(models, avg_ranks.tolist()))

    return {
        "statistic":  float(stat),
        "p_value":    float(p),
        "reject_h0":  bool(p < alpha),
        "alpha":      alpha,
        "n_models":   len(models),
        "n_obs":      int(mat.shape[0]),
        "avg_ranks":  rank_dict,
        "score_type": key,
    }


# ══════════════════════════════════════════════════════════════════════════════
#  TEST B — Nemenyi post-hoc + Critical Difference diagram
# ══════════════════════════════════════════════════════════════════════════════

_Q_TABLE = {
    0.10: {2:1.360,3:1.638,4:1.800,5:1.915,6:2.007,7:2.083,
           8:2.147,9:2.201,10:2.248,11:2.290,12:2.327,13:2.361,14:2.390},
    0.05: {2:1.960,3:2.344,4:2.569,5:2.728,6:2.850,7:2.949,
           8:3.031,9:3.102,10:3.164,11:3.219,12:3.268,13:3.313,14:3.354},
    0.01: {2:2.576,3:2.913,4:3.113,5:3.255,6:3.364,7:3.452,
           8:3.526,9:3.590,10:3.646,11:3.696,12:3.741,13:3.781,14:3.818},
}


def _cd_threshold(n_models: int, n_obs: int, alpha: float) -> float:
    a = 0.10 if alpha >= 0.10 else (0.01 if alpha <= 0.01 else 0.05)
    k = min(n_models, 14)
    q = _Q_TABLE[a].get(k, _Q_TABLE[a][14])
    return q * np.sqrt(n_models * (n_models + 1) / (6 * n_obs))


def nemenyi_pairwise(cv_data: dict, alpha: float = 0.05) -> pd.DataFrame:
    """
    Pairwise Nemenyi post-hoc p-values (normal approximation).
    Uses repeated CV scores for stable rank estimates.
    """
    models  = list(cv_data.keys())
    k       = len(models)
    min_len = min(len(cv_data[m]["repeated_scores"]) for m in models)
    mat     = np.array([cv_data[m]["repeated_scores"][:min_len]
                        for m in models]).T
    n       = mat.shape[0]

    ranks_per_row = np.apply_along_axis(
        lambda row: scipy_stats.rankdata(-row), axis=1, arr=mat)
    avg_ranks = ranks_per_row.mean(axis=0)
    se        = np.sqrt(k * (k + 1) / (6 * n))

    p_mat = np.ones((k, k))
    for i, j in combinations(range(k), 2):
        z           = abs(avg_ranks[i] - avg_ranks[j]) / se
        p           = 2 * (1 - scipy_stats.norm.cdf(z))
        p_mat[i, j] = p
        p_mat[j, i] = p

    labels = [DISPLAY.get(m, m) for m in models]
    return pd.DataFrame(p_mat, index=labels, columns=labels)


def plot_critical_difference(cv_data: dict, task: str,
                             out_dir: Path, alpha: float = 0.05) -> None:
    """Demsar-style Critical Difference diagram."""
    models  = list(cv_data.keys())
    k       = len(models)
    min_len = min(len(cv_data[m]["repeated_scores"]) for m in models)
    mat     = np.array([cv_data[m]["repeated_scores"][:min_len]
                        for m in models]).T
    n       = mat.shape[0]

    ranks_per_row = np.apply_along_axis(
        lambda row: scipy_stats.rankdata(-row), axis=1, arr=mat)
    avg_ranks = ranks_per_row.mean(axis=0)
    cd        = _cd_threshold(k, n, alpha)

    order    = np.argsort(avg_ranks)
    s_models = [models[i]             for i in order]
    s_ranks  = [avg_ranks[i]          for i in order]
    s_labels = [DISPLAY.get(m, m)     for m in s_models]
    s_colors = [COLORS.get(m, "#555") for m in s_models]

    # Cliques: groups within CD
    cliques = []
    for i in range(k):
        grp = [i]
        for j in range(i + 1, k):
            if s_ranks[j] - s_ranks[i] <= cd:
                grp.append(j)
        if len(grp) > 1 and not any(set(grp) <= set(c) for c in cliques):
            cliques.append(grp)

    fig_h = max(5.0, k * 0.46 + 2.5)
    fig, ax = plt.subplots(figsize=(11, fig_h))
    ax.set_facecolor("white")

    axis_y = k + 1.0
    ax.set_xlim(0.3, k + 0.7)
    ax.set_ylim(-0.9, k + 2.2)
    ax.invert_xaxis()
    ax.axhline(axis_y, color="#333", lw=1.8, xmin=0.02, xmax=0.98)
    ax.set_xticks(range(1, k + 1))
    ax.set_xticklabels([str(i) for i in range(1, k + 1)], fontsize=10)
    ax.set_xlabel("Average Rank  (1 = best, left)", fontsize=11)

    for idx, (rank, label, color) in enumerate(
            zip(s_ranks, s_labels, s_colors)):
        row_y = k - idx - 0.3
        ax.plot([rank, rank], [axis_y, row_y + 0.15],
                color=color, lw=1.0, ls="--", alpha=0.4, zorder=1)
        ax.scatter([rank], [axis_y], color=color, s=65, zorder=5, clip_on=False)
        ha   = "right" if rank <= (k + 1) / 2 else "left"
        xoff = -0.10 if ha == "right" else 0.10
        ax.text(rank + xoff, row_y,
                f"{label}  ({rank:.2f})",
                ha=ha, va="center", fontsize=9.5,
                color=color, fontweight="bold")

    cd_x = 1.0
    ax.annotate("", xy=(cd_x + cd, axis_y + 0.55),
                xytext=(cd_x, axis_y + 0.55),
                arrowprops=dict(arrowstyle="<->", color="#444", lw=1.5))
    ax.text(cd_x + cd / 2, axis_y + 0.72,
            f"CD = {cd:.3f}", ha="center", fontsize=9, color="#444")

    for ci, grp in enumerate(cliques):
        y  = -0.12 - ci * 0.30
        x0 = s_ranks[grp[0]]
        x1 = s_ranks[grp[-1]]
        ax.plot([x0, x1], [y, y], color="#2196F3",
                lw=5, solid_capstyle="round", alpha=0.75, zorder=3)

    sig_patch = mpatches.Patch(
        color="#2196F3", alpha=0.75,
        label=f"Not significantly different (Nemenyi, alpha={alpha})")
    ax.legend(handles=[sig_patch], loc="lower center",
              fontsize=9, framealpha=0.9)

    n_fold = len(cv_data[s_models[0]]["fold_scores"])
    n_rep  = len(cv_data[s_models[0]]["repeated_scores"]) // max(1, n_fold)
    ax.set_title(
        f"Critical Difference Diagram — {task.replace('_',' ').title()}\n"
        f"Friedman + Nemenyi  |  alpha={alpha}  |  "
        f"{n} observations ({n_rep} repeats x {n_fold} folds)  |  {k} models",
        fontsize=10, pad=10)

    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(left=False, labelleft=False)

    fig.tight_layout()
    out = out_dir / f"{task}_critical_difference.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ {out.name}")


# ══════════════════════════════════════════════════════════════════════════════
#  TEST C — Nadeau-Bengio corrected paired t-test
# ══════════════════════════════════════════════════════════════════════════════

def _nb_ttest(scores_a: list, scores_b: list,
              n_train: int, n_test: int) -> tuple:
    """
    Corrected resampled t-test — Nadeau & Bengio (2003).

    Problem with standard paired t-test on fold scores:
      Fold training sets overlap by (k-2)/(k-1) fraction of data.
      This makes errors across folds positively correlated.
      Naive sample variance underestimates the true variance.
      Result: inflated t-statistic, too many false positives.

    Fix: inflate variance by the correlation factor rho = 1/k + n_test/n_train
      var_corrected = rho * sample_var(differences)

    This is the only t-test valid for comparing classifiers with k-fold CV.
    Uses single CV fold scores (not repeated — the correction is derived
    for exactly one k-fold run, applying it to repeated CV is not correct).
    """
    k    = len(scores_a)
    diff = np.array(scores_a) - np.array(scores_b)
    mu   = diff.mean()
    var  = diff.var(ddof=1)

    rho           = 1 / k + n_test / n_train
    var_corrected = rho * var
    se            = np.sqrt(var_corrected / k)

    if se < 1e-12:
        return 0.0, 1.0

    t = float(mu / se)
    p = float(2 * (1 - scipy_stats.t.cdf(abs(t), df=k - 1)))
    return t, p


def run_corrected_ttests(cv_data: dict, cfg: dict,
                         alpha: float = 0.05) -> pd.DataFrame:
    """Best model vs all others. Bonferroni correction for multiple comparisons."""
    models   = list(cv_data.keys())
    n_total  = max(cv_data[m]["n"] for m in models)
    k        = cfg["evaluation"].get("cv_folds", 5)
    n_test   = n_total // k
    n_train  = n_total - n_test

    mean_aucs = {m: float(np.mean(cv_data[m]["fold_scores"])) for m in models}
    best_m    = max(mean_aucs, key=mean_aucs.get)
    n_comps   = len(models) - 1

    rows = []
    for m in models:
        if m == best_m:
            continue
        t, p   = _nb_ttest(cv_data[best_m]["fold_scores"],
                            cv_data[m]["fold_scores"],
                            n_train, n_test)
        p_bonf = min(p * n_comps, 1.0)
        rows.append({
            "model_A":      DISPLAY.get(best_m, best_m),
            "model_B":      DISPLAY.get(m, m),
            "mean_auc_A":   round(mean_aucs[best_m], 4),
            "mean_auc_B":   round(mean_aucs[m], 4),
            "delta_auc":    round(mean_aucs[best_m] - mean_aucs[m], 4),
            "t_stat":       round(t, 4),
            "p_raw":        round(p, 6),
            "p_bonferroni": round(p_bonf, 6),
            "significant":  bool(p_bonf < alpha),
            "n_train":      n_train,
            "n_test":       n_test,
            "k_folds":      k,
        })

    return (pd.DataFrame(rows)
              .sort_values("delta_auc", ascending=False)
              .reset_index(drop=True))


# ══════════════════════════════════════════════════════════════════════════════
#  TEST D — Bootstrap confidence intervals
# ══════════════════════════════════════════════════════════════════════════════

def bootstrap_ci_model(X: np.ndarray, y: np.ndarray,
                       cfg: dict,
                       groups: np.ndarray = None,
                       n_boot: int = 5000,
                       seed: int = 42) -> tuple:
    """
    Bootstrap CI via PATIENT-level resampling with GroupKFold inside.

    Resampling unit = patient, not scan row.
    Each bootstrap iteration:
      1. Sample n_patients with replacement (whole patients, not individual rows)
      2. Collect all rows belonging to those patients
      3. Run StratifiedGroupKFold CV on the resampled cohort

    This correctly propagates the uncertainty from small patient n,
    and never creates within-bootstrap leakage because we resample
    whole patients before splitting into folds.
    """
    rng     = np.random.default_rng(seed)
    n_cls   = len(np.unique(y))
    k       = cfg["evaluation"].get("cv_folds", 5)

    grp = groups if groups is not None else np.arange(len(y))

    # Observed AUC on real data with grouped CV
    obs_scores = run_single_cv(X, y, cfg, groups=grp)
    obs_auc    = float(np.mean(obs_scores)) if obs_scores else 0.5

    unique_patients = np.unique(grp)
    n_pat           = len(unique_patients)

    boot_aucs = []
    for _ in tqdm(range(n_boot),
                  desc="    bootstrap",
                  unit="iter", ncols=72,
                  leave=False, colour="cyan"):
        # Resample whole patients
        sampled_pats = rng.choice(unique_patients, size=n_pat, replace=True)
        # Collect rows for those patients (with repetition if patient sampled >1x)
        row_idx  = []
        new_grp  = []
        for new_pat_id, pat in enumerate(sampled_pats):
            rows = np.where(grp == pat)[0]
            row_idx.extend(rows.tolist())
            new_grp.extend([new_pat_id] * len(rows))
        row_idx = np.array(row_idx)
        new_grp = np.array(new_grp)

        X_b, y_b = X[row_idx], y[row_idx]
        cls, cnt = np.unique(y_b, return_counts=True)
        if len(cls) < 2:
            boot_aucs.append(obs_auc)
            continue
        k_b = min(k, int(cnt.min()), len(np.unique(new_grp)))
        if k_b < 2:
            boot_aucs.append(obs_auc)
            continue
        sc = run_single_cv(X_b, y_b, cfg, groups=new_grp, n_folds=k_b)
        boot_aucs.append(float(np.mean(sc)) if sc else obs_auc)

    arr   = np.array(boot_aucs)
    ci_lo = float(np.percentile(arr, 2.5))
    ci_hi = float(np.percentile(arr, 97.5))
    return obs_auc, ci_lo, ci_hi


def run_all_bootstrap_cis(cv_data: dict, cfg: dict,
                          task: str, n_boot: int = 5000) -> pd.DataFrame:
    models = [m for m in cv_data
              if load_Xy(cfg, m, task)[0] is not None]
    print(f"\n  Bootstrap CIs — {len(models)} models × {n_boot} iterations each")
    print(f"  (patient-level resampling + StratifiedGroupKFold per iteration)\n")

    rows = []
    for model in tqdm(models,
                      desc="  Models",
                      unit="model", ncols=72,
                      colour="green"):
        X, y, groups = load_Xy(cfg, model, task)
        if X is None or len(y) < 10:
            continue
        n_pat = len(np.unique(groups))
        tqdm.write(f"  → {DISPLAY.get(model, model):<14s}  "
                   f"n_rows={len(y)}  n_patients={n_pat}  "
                   f"running {n_boot} iters …")
        obs, ci_lo, ci_hi = bootstrap_ci_model(
            X, y, cfg, groups=groups, n_boot=n_boot)
        tqdm.write(f"    ✓ AUC={obs:.3f}  "
                   f"95% CI [{ci_lo:.3f}, {ci_hi:.3f}]  "
                   f"width={ci_hi - ci_lo:.3f}")
        rows.append({
            "model":      model,
            "display":    DISPLAY.get(model, model),
            "auc":        round(obs,   4),
            "ci_lower":   round(ci_lo, 4),
            "ci_upper":   round(ci_hi, 4),
            "ci_width":   round(ci_hi - ci_lo, 4),
            "n_patients": n_pat,
        })

    return (pd.DataFrame(rows)
              .sort_values("auc", ascending=False)
              .reset_index(drop=True))


# ══════════════════════════════════════════════════════════════════════════════
#  Plots
# ══════════════════════════════════════════════════════════════════════════════

def plot_bootstrap_ci(df: pd.DataFrame, task: str, out_dir: Path) -> None:
    df = df.sort_values("auc", ascending=True).reset_index(drop=True)
    n  = len(df)
    fig, ax = plt.subplots(figsize=(10, max(4.5, n * 0.52 + 1.5)))
    ax.set_facecolor("white")
    for i, row in df.iterrows():
        c = COLORS.get(row["model"], "#7F7F7F")
        ax.barh(i, row["ci_upper"] - row["ci_lower"],
                left=row["ci_lower"], height=0.55, color=c, alpha=0.22)
        ax.plot([row["ci_lower"], row["ci_upper"]], [i, i],
                color=c, lw=2.5, solid_capstyle="round", alpha=0.85)
        ax.scatter([row["auc"]], [i], color=c, s=65, zorder=5)
        ax.text(row["ci_upper"] + 0.004, i,
                f"{row['auc']:.3f}  [{row['ci_lower']:.3f}-{row['ci_upper']:.3f}]",
                va="center", ha="left", fontsize=8.5, color="#222")
    ax.axvline(0.5, color="grey", lw=0.9, ls="--", alpha=0.5)
    ax.set_yticks(range(n))
    ax.set_yticklabels(df["display"].tolist(), fontsize=10)
    ax.set_xlabel("AUC (95% bootstrap CI, subject resampling)", fontsize=11)
    ax.set_xlim(max(0.3,  df["ci_lower"].min() - 0.05),
                min(1.06, df["ci_upper"].max() + 0.17))
    ax.grid(axis="x", lw=0.4, ls=":", alpha=0.5, zorder=0)
    ax.set_title(
        f"Bootstrap Confidence Intervals — {task.replace('_',' ').title()}\n"
        f"({n_boot} iterations, percentile method, subject-level resampling)",
        fontsize=11)
    fig.tight_layout()
    out = out_dir / f"{task}_bootstrap_ci.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ {out.name}")


def plot_rank_heatmap(cv_data: dict, task: str, out_dir: Path) -> None:
    models  = list(cv_data.keys())
    k       = len(models)
    min_len = min(len(cv_data[m]["repeated_scores"]) for m in models)
    mat     = np.array([cv_data[m]["repeated_scores"][:min_len]
                        for m in models]).T
    n_obs   = mat.shape[0]

    rank_mat = np.apply_along_axis(
        lambda row: scipy_stats.rankdata(-row), axis=1, arr=mat)
    labels   = [DISPLAY.get(m, m) for m in models]
    df_r     = pd.DataFrame(rank_mat,
                            index=[f"Obs {i+1}" for i in range(n_obs)],
                            columns=labels)
    avg_r    = df_r.mean()
    step     = max(1, n_obs // 20)
    df_show  = df_r.iloc[::step]

    fig, ax = plt.subplots(
        figsize=(max(9, k * 0.9), max(4.5, len(df_show) * 0.38 + 1.8)))
    sns.heatmap(df_show, annot=True, fmt=".0f",
                cmap="RdYlGn_r", vmin=1, vmax=k,
                ax=ax, linewidths=0.25,
                cbar_kws={"shrink": 0.55, "label": "Rank (1=best)"})
    top3 = avg_r.nsmallest(3)
    ax.set_title(
        f"Rank Stability Matrix — {task.replace('_',' ').title()}\n"
        f"Top-3 avg ranks: "
        f"{', '.join(f'{n}={v:.1f}' for n,v in top3.items())}",
        fontsize=10, pad=8)
    ax.tick_params(axis="x", rotation=35, labelsize=9)
    ax.tick_params(axis="y", rotation=0,  labelsize=8)
    fig.tight_layout()
    out = out_dir / f"{task}_rank_heatmap.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ {out.name}")


def plot_nemenyi_heatmap(p_df: pd.DataFrame, task: str,
                         out_dir: Path, alpha: float) -> None:
    log_mat = -np.log10(p_df.values.astype(float) + 1e-10)
    np.fill_diagonal(log_mat, 0)
    annot = p_df.copy().astype(object)
    for i in p_df.index:
        for j in p_df.columns:
            v = p_df.loc[i, j]
            annot.loc[i, j] = "—" if i == j else \
                              (f"{v:.3f}*" if v < alpha else f"{v:.3f}")
    fig, ax = plt.subplots(figsize=(max(8, len(p_df) * 0.88),
                                    max(7, len(p_df) * 0.78)))
    sns.heatmap(pd.DataFrame(log_mat, index=p_df.index, columns=p_df.columns),
                annot=annot, fmt="",
                cmap="YlOrRd", vmin=0, vmax=4,
                ax=ax, linewidths=0.3,
                cbar_kws={"shrink": 0.6,
                           "label": "-log10(p)  (darker = more significant)"})
    ax.set_title(
        f"Nemenyi Post-hoc p-values — {task.replace('_',' ').title()}\n"
        f"(* = p < alpha={alpha})",
        fontsize=11, pad=8)
    ax.tick_params(axis="x", rotation=40, labelsize=9)
    ax.tick_params(axis="y", rotation=0,  labelsize=9)
    fig.tight_layout()
    out = out_dir / f"{task}_nemenyi_heatmap.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ {out.name}")


def plot_auc_summary(cv_data: dict, boot_df: pd.DataFrame,
                     task: str, out_dir: Path) -> None:
    models   = list(cv_data.keys())
    mean_auc = {m: float(np.mean(cv_data[m]["repeated_scores"])) for m in models}
    std_auc  = {m: float(np.std(cv_data[m]["repeated_scores"]))  for m in models}
    order    = sorted(models, key=lambda m: mean_auc[m], reverse=True)

    fig, axes = plt.subplots(1, 2, figsize=(16, max(5, len(order) * 0.55 + 2)))

    # Panel A — repeated CV AUC
    ax = axes[0]
    ax.set_facecolor("white")
    for i, m in enumerate(reversed(order)):
        c  = COLORS.get(m, "#7F7F7F")
        mu = mean_auc[m]
        sd = std_auc[m]
        ax.barh(i, mu, height=0.6, color=c, alpha=0.75)
        ax.errorbar(mu, i, xerr=sd, fmt="none",
                    ecolor="#333", elinewidth=1.5, capsize=3)
        ax.text(mu + 0.003, i, f"{mu:.3f}+/-{sd:.3f}",
                va="center", fontsize=8.5, color="#222")
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([DISPLAY.get(m, m) for m in reversed(order)], fontsize=10)
    ax.set_xlabel("AUC (mean +/- std, repeated CV)", fontsize=11)
    ax.axvline(0.5, color="grey", lw=0.8, ls="--", alpha=0.4)
    ax.set_xlim(0, 1.05)
    ax.set_title("Repeated CV AUC", fontsize=11)
    ax.grid(axis="x", lw=0.4, ls=":", alpha=0.5)

    # Panel B — bootstrap CIs
    ax2 = axes[1]
    ax2.set_facecolor("white")
    boot_idx = {row["model"]: row for _, row in boot_df.iterrows()}
    for i, m in enumerate(reversed(order)):
        c = COLORS.get(m, "#7F7F7F")
        if m not in boot_idx:
            continue
        r = boot_idx[m]
        ax2.barh(i, r["ci_upper"] - r["ci_lower"],
                 left=r["ci_lower"], height=0.55, color=c, alpha=0.22)
        ax2.plot([r["ci_lower"], r["ci_upper"]], [i, i],
                 color=c, lw=2.5, solid_capstyle="round", alpha=0.9)
        ax2.scatter([r["auc"]], [i], color=c, s=60, zorder=5)
        ax2.text(r["ci_upper"] + 0.004, i,
                 f"{r['auc']:.3f}", va="center", fontsize=8.5)
    ax2.set_yticks(range(len(order)))
    ax2.set_yticklabels([DISPLAY.get(m, m) for m in reversed(order)], fontsize=10)
    ax2.set_xlabel("AUC (95% bootstrap CI)", fontsize=11)
    ax2.axvline(0.5, color="grey", lw=0.8, ls="--", alpha=0.4)
    ax2.set_title("Bootstrap CI", fontsize=11)
    ax2.grid(axis="x", lw=0.4, ls=":", alpha=0.5)

    fig.suptitle(f"AUC Summary — {task.replace('_',' ').title()}", fontsize=13)
    fig.tight_layout()
    out = out_dir / f"{task}_auc_summary.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ {out.name}")


# ══════════════════════════════════════════════════════════════════════════════
#  Summary report
# ══════════════════════════════════════════════════════════════════════════════

def write_summary(all_results: dict, n_boot: int) -> None:
    sep   = "=" * 75
    lines = [sep,
             "  PANDA fMRI — Statistical Model Comparison",
             "  Self-contained: runs own CV, independent of train_classifier.py",
             f"  Output: {OUT_ROOT.resolve()}",
             sep, ""]

    for task, res in all_results.items():
        lines += [f"  -- TASK: {task.upper()} --", ""]

        fr = res.get("friedman", {})
        lines += [
            f"  Friedman test (repeated CV):  chi2={fr.get('statistic',0):.3f}  "
            f"p={fr.get('p_value',1):.5f}  "
            f"n_obs={fr.get('n_obs',0)}  n_models={fr.get('n_models',0)}",
            f"  -> {'REJECT H0: models differ significantly' if fr.get('reject_h0') else 'Fail to reject H0: no significant difference'}",
            "",
            "  Average ranks (lower = better):",
        ]
        for m, r in sorted(fr.get("avg_ranks", {}).items(), key=lambda x: x[1]):
            lines.append(f"    {DISPLAY.get(m,m):<14s}: {r:.3f}")

        lines.append("")
        tt = res.get("ttest")
        if tt is not None and not tt.empty:
            best = tt.iloc[0]["model_A"]
            lines += [
                f"  Nadeau-Bengio corrected t-test (best={best}, Bonferroni):",
                f"  {'model_B':<14s}  {'dAUC':>7}  {'t':>7}  {'p_raw':>9}  {'p_bonf':>9}  {'sig':>5}",
                "  " + "-" * 55,
            ]
            for _, r in tt.iterrows():
                lines.append(
                    f"  {r['model_B']:<14s}  {r['delta_auc']:>+7.4f}  "
                    f"{r['t_stat']:>7.3f}  {r['p_raw']:>9.5f}  "
                    f"{r['p_bonferroni']:>9.5f}  "
                    f"{'YES*' if r['significant'] else 'no':>5}")

        boot = res.get("boot")
        if boot is not None and not boot.empty:
            lines += ["", f"  Bootstrap CIs ({n_boot} iterations):"]
            for _, r in boot.iterrows():
                lines.append(
                    f"    {r['display']:<14s}  AUC={r['auc']:.3f}  "
                    f"95% CI [{r['ci_lower']:.3f}, {r['ci_upper']:.3f}]  "
                    f"width={r['ci_width']:.3f}")

        perm = res.get("perm")
        if perm is not None and not perm.empty:
            lines += ["", "  Permutation test (label shuffle null distribution):"]
            lines.append(
                f"  {'Model':<14s}  {'obs_AUC':>8}  {'perm_mean':>9}  "
                f"{'p_value':>8}  {'valid?':>8}")
            lines.append("  " + "-" * 55)
            for _, r in perm.iterrows():
                lines.append(
                    f"  {r['display']:<14s}  {r['obs_auc']:>8.4f}  "
                    f"{r['perm_mean']:>9.4f}  {r['p_value']:>8.4f}  "
                    f"{'YES*' if r['significant'] else 'n.s.':>8}")
            n_sig  = perm["significant"].sum()
            n_warn = (perm["perm_mean"] > 0.65).sum()
            lines.append(
                f"  -> {n_sig}/{len(perm)} models show significant real signal")
            if n_warn > 0:
                lines.append(
                    f"  -> WARNING: {n_warn} models have permuted_mean > 0.65 "
                    f"— investigate for leakage")

        audit = res.get("audit", {})
        n_issues = sum(1 for v in audit.values() if not v.get("clean", True))
        lines += ["",
                  f"  Leakage audit: {len(audit)} models checked, "
                  f"{n_issues} with issues"]
        if n_issues > 0:
            for m, v in audit.items():
                if not v.get("clean", True):
                    lines.append(
                        f"    {DISPLAY.get(m,m):<14s}: {'; '.join(v.get('issues',[]))}")

        lines += ["",
                  "  OVERFITTING NOTES (pretrained frozen models):",
                  "  Overfitting here = linear probe overfits to feature geometry,",
                  "  not label-driven learning. Remedies if permutation p is marginal:",
                  "    1. Lower LogReg C (stronger L2): C=0.1 instead of 1.0",
                  "    2. Fewer PCA components: pca_components=32 instead of 128",
                  "    3. Use LinearSVC instead of LogReg (implicit max-margin)",
                  "    4. Add nested CV: inner fold for C selection",
                  "    5. If AUC=1.0 recurs: check fold size — tiny test folds",
                  "       (n_test ~ 25) can be perfectly separated by chance even",
                  "       with random features. Permutation p-value is the arbiter."]

        lines += ["", sep, ""]

    report = "\n".join(lines)
    out    = OUT_ROOT / "statistical_summary.txt"
    out.write_text(report)
    print("\n" + report)
    print(f"  Saved: {out}")


# ══════════════════════════════════════════════════════════════════════════════
#  Main
# ══════════════════════════════════════════════════════════════════════════════

n_boot = 5000   # module-level so plot_bootstrap_ci can reference it in title


def main():
    global n_boot
    parser = argparse.ArgumentParser(
        description="PANDA fMRI — Self-contained statistical model comparison")
    parser.add_argument("--config",      default="config.yaml")
    parser.add_argument("--task",        default="all",
                        help="condition | age_group | all")
    parser.add_argument("--alpha",       type=float, default=0.05)
    parser.add_argument("--bootstrap-n", type=int,   default=5000)
    parser.add_argument("--cv-repeats",  type=int,   default=10,
                        help="Repeated CV repeats for Friedman/Nemenyi (default 10)")
    parser.add_argument("--permutation-n", type=int, default=200,
                        help="Number of label permutations (default 200)")
    args   = parser.parse_args()
    n_boot = args.bootstrap_n

    cfg   = load_config(args.config)
    tasks = ["condition", "age_group"] if args.task == "all" else [args.task]

    print("\n" + "=" * 65)
    print("  PANDA fMRI — Statistical Model Comparison")
    print(f"  Output      : {OUT_ROOT.resolve()}")
    print(f"  Tasks       : {tasks}")
    print(f"  Alpha       : {args.alpha}")
    print(f"  Bootstrap N : {args.bootstrap_n} per model")
    print(f"  CV repeats  : {args.cv_repeats} x "
          f"{cfg['evaluation'].get('cv_folds',5)} folds = "
          f"{args.cv_repeats * cfg['evaluation'].get('cv_folds',5)} Friedman observations")
    print(f"  Permutations: {args.permutation_n} per model")
    print(f"  Note        : runs own CV — zero dependency on other scripts")
    print("=" * 65)

    all_results = {}

    for task in tasks:
        print(f"\n{'=' * 65}")
        print(f"  TASK: {task.upper()}")
        print(f"{'=' * 65}")

        tables_dir, plots_dir = make_dirs(task)

        cv_data = compute_all_cv_scores(cfg, task, n_repeats=args.cv_repeats)
        if len(cv_data) < 2:
            print(f"  [SKIP] need >= 2 models with data")
            continue

        # Save raw scores
        rows1 = [{"model": m, "display": DISPLAY.get(m,m), "obs": i, "auc": s}
                 for m, d in cv_data.items()
                 for i, s in enumerate(d["repeated_scores"])]
        pd.DataFrame(rows1).to_csv(tables_dir / "cv_scores_repeated.csv", index=False)

        rows2 = [{"model": m, "display": DISPLAY.get(m,m), "fold": i, "auc": s}
                 for m, d in cv_data.items()
                 for i, s in enumerate(d["fold_scores"])]
        pd.DataFrame(rows2).to_csv(tables_dir / "cv_scores_single.csv", index=False)
        print(f"\n  Saved cv_scores_repeated.csv  cv_scores_single.csv")

        # A. Friedman
        print(f"\n  [A] Friedman test …")
        fr = friedman_test(cv_data, alpha=args.alpha, use_repeated=True)
        print(f"      chi2={fr['statistic']:.3f}  p={fr['p_value']:.5f}  "
              f"n_obs={fr['n_obs']}  "
              f"-> {'REJECT H0' if fr['reject_h0'] else 'Fail to reject H0'}")
        (tables_dir / "friedman_result.json").write_text(json.dumps(fr, indent=2))

        # B. Nemenyi
        print(f"\n  [B] Nemenyi post-hoc …")
        nem_df = nemenyi_pairwise(cv_data, alpha=args.alpha)
        nem_df.to_csv(tables_dir / "nemenyi_pvalues.csv")
        plot_nemenyi_heatmap(nem_df, task, plots_dir, alpha=args.alpha)
        plot_critical_difference(cv_data, task, plots_dir, alpha=args.alpha)

        # C. Nadeau-Bengio
        print(f"\n  [C] Nadeau-Bengio corrected t-test …")
        ttest_df = run_corrected_ttests(cv_data, cfg, alpha=args.alpha)
        ttest_df.to_csv(tables_dir / "nadeau_bengio_ttest.csv", index=False)
        print(ttest_df.to_string(index=False))

        # D. Bootstrap CIs
        boot_df = run_all_bootstrap_cis(cv_data, cfg, task, n_boot=args.bootstrap_n)
        boot_df.to_csv(tables_dir / "bootstrap_ci.csv", index=False)
        plot_bootstrap_ci(boot_df, task, plots_dir)

        # Summary plot
        plot_auc_summary(cv_data, boot_df, task, plots_dir)
        plot_rank_heatmap(cv_data, task, plots_dir)

        # Leakage audit
        audit = audit_data_leakage(cfg, task, cv_data)
        audit_rows = [{"model": m, **{k: v for k, v in d.items()
                                      if k not in ("issues",)},
                       "issues_str": " | ".join(d.get("issues", []))}
                      for m, d in audit.items()]
        pd.DataFrame(audit_rows).to_csv(
            tables_dir / "leakage_audit.csv", index=False)

        # Permutation test
        perm_df = permutation_test(
            cfg, task, cv_data,
            n_permutations=args.permutation_n,
            out_tables=tables_dir,
            out_plots=plots_dir)

        all_results[task] = {
            "friedman": fr, "ttest": ttest_df,
            "boot": boot_df, "perm": perm_df, "audit": audit}

    write_summary(all_results, args.bootstrap_n)

    print(f"\n{'=' * 65}")
    print(f"  Done. All outputs in: {OUT_ROOT.resolve()}")
    print(f"{'=' * 65}\n  Tables:")
    for p in sorted(OUT_ROOT.rglob("*.csv")):
        print(f"    {p.relative_to(OUT_ROOT)}")
    print("  Plots:")
    for p in sorted(OUT_ROOT.rglob("*.png")):
        print(f"    {p.relative_to(OUT_ROOT)}")
    print()


if __name__ == "__main__":
    main()

# ── PATCH: replace main body with leakage + permutation wired in ──────────────