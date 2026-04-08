#!/usr/bin/env python3
"""
scripts/information_loss.py
============================
Four targeted experiments to localise where pretrained models lose
age-group information relative to condition (epilepsy/healthy).

Experiments
-----------
1. layer_probe  — ResNet3D intermediate-layer linear probing
                  Plots AUC vs depth for both tasks separately;
                  the gap between the two curves at each depth shows
                  exactly when age info diverges from condition info.

2. cka          — Pairwise linear CKA across all model pairs
                  Models that are CKA-similar despite rank inversions
                  (Graphormer vs ResNet3D on age) are encoding orthogonal
                  signals — that's evidence of complementarity.

3. mi           — Mutual information probe
                  Estimates I(features; condition) and I(features; age_group)
                  per model via sklearn's k-NN MI estimator.
                  The ratio I(feat;age) / I(feat;cond) directly quantifies
                  how much age signal survives the representation bottleneck.

4. fusion       — Feature concatenation experiments
                  Tests ResNet3D + Graphormer / BrainLM / GCN-FC.
                  If fusion recovers age AUC, the models are genuinely
                  complementary and neither alone is sufficient.

Usage
-----
    python scripts/information_loss.py --config config.yaml --exp all
    python scripts/information_loss.py --exp layer_probe,cka
    python scripts/information_loss.py --exp mi,fusion --device cuda
"""

import argparse
import json
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import yaml
from matplotlib.patches import Patch
from sklearn.decomposition import PCA
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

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

TASK_COLORS = {
    "condition": "#D62728",
    "age_group": "#1F77B4",
}


# ══════════════════════════════════════════════════════════════════════════════
#  Shared helpers
# ══════════════════════════════════════════════════════════════════════════════

def _norm_sid(s: str) -> str:
    """Normalise any subject-ID variant to zero-padded 3-digit string."""
    s = str(s).strip()
    for pfx in ("sub-", "sub_"):
        if s.lower().startswith(pfx):
            s = s[len(pfx):]
    try:
        return f"{int(s):03d}"
    except ValueError:
        return s


def load_meta(cfg: dict) -> pd.DataFrame:
    meta = pd.read_csv(Path(cfg["data"]["metadata_dir"]) / "metadata.csv")
    meta["age_label"] = (
        meta["age_group"].map({"Child": 0, "Adult": 1, "Elderly": 2})
        .fillna(-1).astype(int)
    )
    meta["_sid"] = meta["subject_id"].apply(_norm_sid)
    return meta


def load_all_features(cfg: dict, models=None) -> dict:
    """
    Returns {model_name: (X, y_cond, y_age, sids)} for all available models.
    y_cond : 0=Healthy, 1=Epilepsy, -1=unknown
    y_age  : 0=Child, 1=Adult, 2=Elderly, -1=unknown
    """
    from scripts.load_models import MODEL_NAMES
    if models is None:
        models = MODEL_NAMES

    meta    = load_meta(cfg)
    age_lut = dict(zip(meta["_sid"], meta["age_label"]))

    result = {}
    for name in models:
        feat_dir = Path(cfg["data"]["features_base"]) / name
        feat_path = feat_dir / "_all_features.npy"
        if not feat_path.exists():
            print(f"  [skip] {name}: {feat_path} missing")
            continue

        X      = np.load(str(feat_path)).astype(np.float32)
        X      = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        sids   = np.load(str(feat_dir / "_all_subjects.npy"), allow_pickle=True)
        y_cond = np.load(str(feat_dir / "_all_labels.npy")).astype(int)
        y_age  = np.array([age_lut.get(_norm_sid(s), -1) for s in sids], dtype=int)

        result[name] = (X, y_cond, y_age, sids)
        n_cond = ((y_cond == 0) | (y_cond == 1)).sum()
        n_age  = (y_age >= 0).sum()
        print(f"  {name:<14s}  shape={X.shape}  "
              f"cond_n={n_cond}  age_n={n_age}")

    return result


def _quick_cv_auc(X: np.ndarray, y: np.ndarray, n_classes: int,
                  cfg: dict, verbose: bool = False) -> tuple[float, float]:
    """
    5-fold stratified LogReg AUC.

    FIX 1 — PCA k computed INSIDE the fold loop from training fold size.
    Original used X.shape[0]-1 (=126) but training folds only have ~101
    samples, so PCA(126) raised ValueError every fold and the bare except
    swallowed it silently → all folds returned nothing → (0.5, 0.0).

    FIX 2 — roc_auc_score for 3-class tasks is skipped when a test fold
    does not contain all classes (common with small/imbalanced age groups).

    FIX 3 — Exceptions are now printed so failures are visible.
    """
    rand    = cfg["evaluation"]["random_state"]
    n_folds = cfg["evaluation"]["cv_folds"]
    pca_k   = cfg["evaluation"].get("pca_components", 256)

    # Reduce folds if any class has fewer samples than n_folds
    classes, counts = np.unique(y, return_counts=True)
    min_count    = int(counts.min())
    actual_folds = min(n_folds, min_count)
    if actual_folds < 2:
        return 0.5, 0.0

    skf  = StratifiedKFold(n_splits=actual_folds, shuffle=True, random_state=rand)
    aucs = []

    for fold_idx, (tr, te) in enumerate(skf.split(X, y)):
        # FIX 1: k capped to training fold size
        k = max(2, min(pca_k, X[tr].shape[0] - 1, X.shape[1]))
        pipe = Pipeline([
            ("sc",  StandardScaler()),
            ("pca", PCA(n_components=k, random_state=rand)),
            ("clf", LogisticRegression(max_iter=600, random_state=rand,
                                       class_weight="balanced")),
        ])
        try:
            pipe.fit(X[tr], y[tr])
            yp = pipe.predict_proba(X[te])
            if n_classes == 2:
                a = roc_auc_score(y[te], yp[:, 1])
            else:
                # Use only classes present in BOTH train and test for OvR AUC.
                # Skipping folds that miss minority classes (Child/Elderly) causes
                # all folds to be discarded when n is small → returns 0.5 always.
                present_in_te  = np.unique(y[te])
                present_in_tr  = np.unique(y[tr])
                usable_classes = sorted(set(present_in_te) & set(present_in_tr))
                if len(usable_classes) < 2:
                    if verbose:
                        print(f"    [CV] fold {fold_idx}: only "
                              f"{len(usable_classes)} usable classes — skipped")
                    continue
                if len(usable_classes) < n_classes and verbose:
                    print(f"    [CV] fold {fold_idx}: {len(usable_classes)}/"
                          f"{n_classes} classes — using subset OvR AUC")
                # Subset rows and probability columns to usable classes only
                mask_te = np.isin(y[te], usable_classes)
                y_sub   = y[te][mask_te]
                # remap labels to 0..k-1 for roc_auc_score
                lbl_map = {c: i for i, c in enumerate(usable_classes)}
                y_sub_r = np.array([lbl_map[v] for v in y_sub])
                # columns of yp correspond to classes seen during fit (y[tr] classes)
                tr_classes = list(pipe.named_steps["clf"].classes_)
                col_idx    = [tr_classes.index(c) for c in usable_classes
                              if c in tr_classes]
                if len(col_idx) < 2:
                    continue
                yp_sub = yp[mask_te][:, col_idx]
                # renormalise rows so they sum to 1
                row_sums = yp_sub.sum(axis=1, keepdims=True).clip(min=1e-9)
                yp_sub   = yp_sub / row_sums
                if len(usable_classes) == 2:
                    a = roc_auc_score(y_sub_r, yp_sub[:, 1])
                else:
                    a = roc_auc_score(y_sub_r, yp_sub,
                                      multi_class="ovr", average="macro")
            aucs.append(a)
        except Exception as e:
            if verbose:
                print(f"    [CV warn] fold {fold_idx}: {type(e).__name__}: {e}")
            continue

    if not aucs:
        return 0.5, 0.0
    return float(np.mean(aucs)), float(np.std(aucs))


def _align_sids(sids_a, X_a, sids_b, X_b):
    """Return aligned (X_a_sub, X_b_sub) for the subject intersection."""
    norm_a = [_norm_sid(s) for s in sids_a]
    norm_b = [_norm_sid(s) for s in sids_b]
    common = sorted(set(norm_a) & set(norm_b))
    if not common:
        return None, None
    ia = {s: i for i, s in enumerate(norm_a)}
    ib = {s: i for i, s in enumerate(norm_b)}
    rows_a = [ia[s] for s in common]
    rows_b = [ib[s] for s in common]
    return X_a[rows_a], X_b[rows_b], len(common)


# ══════════════════════════════════════════════════════════════════════════════
#  Experiment 1 — Layer-wise linear probing  (ResNet3D)
# ══════════════════════════════════════════════════════════════════════════════

def _extract_resnet3d_layers(cfg: dict, device: str = "cpu") -> dict:
    """
    Register forward hooks on each stage of r3d_18 and extract pooled
    intermediate features for every subject volume.

    Returns {layer_name: {"X": ndarray, "sids": ndarray}}
    """
    import torch
    import torch.nn.functional as F
    from scripts.load_models import ResNet3DExtractor

    proc_dir = Path(cfg["data"]["processed_dir"])
    meta     = load_meta(cfg)

    model = ResNet3DExtractor(cfg["models"]["resnet3d"], device=device)
    model.to(device)   # FIX: weights must be on the same device as input tensors
    model.eval()
    net = model.net    # reference AFTER .to(device) so net is already on device

    # Hooks: global avg pool the output of each stage
    stage_map = {
        "stem":   net.stem,
        "layer1": net.layer1,
        "layer2": net.layer2,
        "layer3": net.layer3,
        "layer4": net.layer4,
    }

    activations: dict[str, list] = {k: [] for k in stage_map}
    handles = []

    def _make_hook(lname: str):
        def _hook(module, inp, out):
            if isinstance(out, torch.Tensor):
                pooled = F.adaptive_avg_pool3d(out, 1).flatten(1)
                activations[lname].append(pooled.detach().cpu().numpy()[0])
        return _hook

    for lname, mod in stage_map.items():
        handles.append(mod.register_forward_hook(_make_hook(lname)))

    valid_sids = []

    with torch.no_grad():
        for _, row in meta.iterrows():
            vol_path = proc_dir / f"{row['subject_id']}_vol.npy"
            if not vol_path.exists():
                continue
            vol = np.load(str(vol_path)).astype(np.float32)
            x   = torch.from_numpy(vol[None, None]).to(device)  # (1,1,D,H,W)
            try:
                _ = model(x)
                valid_sids.append(row["subject_id"])
            except Exception as e:
                print(f"  [WARN] layer probe skip {row['subject_id']}: {e}")

    for h in handles:
        h.remove()

    # Free GPU memory
    del model
    if device == "cuda":
        torch.cuda.empty_cache()

    result = {}
    for lname in stage_map:
        if activations[lname]:
            result[lname] = {
                "X":    np.array(activations[lname]),
                "sids": np.array(valid_sids),
            }
            print(f"  {lname:<8s}  dim={result[lname]['X'].shape[1]}")

    return result


def layer_probe(cfg: dict, out_dir: Path, device: str = "cpu") -> dict:
    """
    Linear probe at each ResNet3D stage for condition and age_group.
    The depth at which the condition curve peaks and the age_group curve
    begins to fall tells you where age info gets overwritten.
    """
    print("\n" + "═" * 65)
    print("  Experiment 1 — Layer-wise Linear Probing (ResNet3D)")
    print("═" * 65)

    meta     = load_meta(cfg)
    # FIX: pd.to_numeric handles nullable Int64/float from newer pandas;
    # .tolist() forces plain Python ints so dict keys are consistently typed.
    if "label" in meta.columns:
        raw_cond = pd.to_numeric(meta["label"], errors="coerce").fillna(-1).astype(int)
    else:
        raw_cond = meta["condition"].map({"Healthy": 0, "Epilepsy": 1}).fillna(-1).astype(int)
    cond_lut = dict(zip(meta["_sid"].tolist(), raw_cond.tolist()))
    age_lut  = dict(zip(meta["_sid"].tolist(), meta["age_label"].tolist()))

    # Diagnostic — print class counts so skipped tasks are explainable
    cv = list(cond_lut.values()); av = list(age_lut.values())
    print(f"  [diag] cond: {cv.count(0)} Healthy  {cv.count(1)} Epilepsy  {cv.count(-1)} unknown")
    print(f"  [diag] age:  {av.count(0)} Child  {av.count(1)} Adult  {av.count(2)} Elderly  {av.count(-1)} unknown")

    print("\n  Extracting intermediate features …")
    layer_feats = _extract_resnet3d_layers(cfg, device=device)
    if not layer_feats:
        print("  [ERR] No layer features — check vol paths in processed_dir")
        return {}

    results = {}
    layer_order = ["stem", "layer1", "layer2", "layer3", "layer4"]

    for lname in layer_order:
        if lname not in layer_feats:
            continue
        X    = layer_feats[lname]["X"]
        sids = layer_feats[lname]["sids"]

        y_cond = np.array([cond_lut.get(_norm_sid(s), -1) for s in sids], dtype=int)
        y_age  = np.array([age_lut.get(_norm_sid(s),  -1) for s in sids], dtype=int)

        row = {}
        for task, y, n_cls in [("condition", y_cond, 2), ("age_group", y_age, 3)]:
            valid = (y >= 0) & (y < n_cls)
            n_valid   = int(valid.sum())
            n_uniq    = len(np.unique(y[valid])) if n_valid > 0 else 0
            if n_valid < 10 or n_uniq < 2:
                print(f"  {lname:<8s} {task:<12s} SKIP (n_valid={n_valid}, n_classes={n_uniq})")
                continue
            auc_m, auc_s = _quick_cv_auc(X[valid], y[valid], n_cls, cfg, verbose=True)
            row[task] = {"auc_mean": auc_m, "auc_std": auc_s, "dim": X.shape[1]}
            print(f"  {lname:<8s} {task:<12s} "
                  f"AUC={auc_m:.3f}±{auc_s:.3f}  dim={X.shape[1]}")

        results[lname] = row

    # ── plot ─────────────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.set_facecolor("white")

    for task in ["condition", "age_group"]:
        xs, ys, errs = [], [], []
        for i, lname in enumerate(layer_order):
            if lname in results and task in results[lname]:
                xs.append(i)
                ys.append(results[lname][task]["auc_mean"])
                errs.append(results[lname][task]["auc_std"])
        if xs:
            ax.errorbar(xs, ys, yerr=errs, marker="o", markersize=7,
                        color=TASK_COLORS[task], lw=2.0, capsize=4,
                        label=("Condition (Epilepsy/Healthy)"
                               if task == "condition"
                               else "Age Group (Child/Adult/Elderly)"))

    ax.set_xticks(range(len(layer_order)))
    ax.set_xticklabels(layer_order, fontsize=11)
    ax.set_xlabel("ResNet3D Layer", fontsize=13)
    ax.set_ylabel("Linear Probe AUC (5-fold CV)", fontsize=13)
    ax.set_title("Information Retention by Depth — ResNet3D\n"
                 "Divergence between curves = age-info loss point",
                 fontsize=11, pad=8)
    ax.legend(fontsize=10, framealpha=0.9)
    ax.axhline(0.5, color="grey", lw=0.8, ls="--", alpha=0.5)
    ax.set_ylim(0.40, 1.05)
    ax.grid(axis="y", lw=0.4, ls=":", alpha=0.5)
    fig.tight_layout()

    out = out_dir / "exp1_layer_probe.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"\n  ✓ {out.name}")

    (out_dir / "exp1_layer_probe.json").write_text(json.dumps(results, indent=2))
    return results


# ══════════════════════════════════════════════════════════════════════════════
#  Experiment 2 — Pairwise CKA
# ══════════════════════════════════════════════════════════════════════════════

def _linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    """
    Linear CKA = ||Y^T X||_F^2 / (||X^T X||_F * ||Y^T Y||_F)
    Both X and Y should already be column-centred.
    """
    X = X - X.mean(0)
    Y = Y - Y.mean(0)
    num = float(np.linalg.norm(Y.T @ X, "fro") ** 2)
    den = float(np.linalg.norm(X.T @ X, "fro") *
                np.linalg.norm(Y.T @ Y, "fro"))
    return num / (den + 1e-10)


def compute_pairwise_cka(cfg: dict, all_feats: dict, out_dir: Path) -> tuple:
    """
    Compute pairwise linear CKA after PCA(50) projection.
    High CKA → geometrically similar → competing for the same signal.
    Low CKA between a good and a struggling model → complementary.
    """
    print("\n" + "═" * 65)
    print("  Experiment 2 — Pairwise Linear CKA")
    print("═" * 65)

    rand  = cfg["evaluation"]["random_state"]
    pca_k = 50

    # PCA-reduce each model's features
    reduced: dict[str, tuple] = {}
    for name, (X, _, _, sids) in all_feats.items():
        k  = max(2, min(pca_k, X.shape[0] - 1, X.shape[1]))
        Xr = PCA(n_components=k, random_state=rand).fit_transform(
             StandardScaler().fit_transform(X))
        reduced[name] = (Xr, sids)

    models = list(reduced.keys())
    n      = len(models)
    mat    = np.full((n, n), np.nan)

    print(f"\n  {n*(n-1)//2} pairs …")
    for i in range(n):
        mat[i, i] = 1.0
        for j in range(i + 1, n):
            m_i, m_j = models[i], models[j]
            Xa, Xb, n_common = _align_sids(
                reduced[m_i][1], reduced[m_i][0],
                reduced[m_j][1], reduced[m_j][0])
            if Xa is None or n_common < 5:
                mat[i, j] = mat[j, i] = 0.0
                continue
            val = _linear_cka(Xa, Xb)
            mat[i, j] = mat[j, i] = val
            print(f"  CKA({m_i:<12s}, {m_j:<12s}) = {val:.4f}  n={n_common}")

    # ── heatmap ──────────────────────────────────────────────────────────────
    labels = [DISPLAY.get(m, m) for m in models]
    fig, ax = plt.subplots(figsize=(max(8, n * 0.9), max(7, n * 0.75)))
    sns.heatmap(mat, annot=True, fmt=".3f", cmap="YlOrRd",
                vmin=0, vmax=1,
                xticklabels=labels, yticklabels=labels,
                ax=ax, linewidths=0.3,
                cbar_kws={"shrink": 0.65, "label": "Linear CKA"})
    ax.set_title("Pairwise Linear CKA — Feature Space Similarity\n"
                 "(low CKA between high-performing models = complementary signals)",
                 fontsize=11, pad=8)
    ax.tick_params(axis="x", rotation=40, labelsize=9)
    ax.tick_params(axis="y", rotation=0,  labelsize=9)
    fig.tight_layout()

    out = out_dir / "exp2_cka_heatmap.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"\n  ✓ {out.name}")

    df_cka = pd.DataFrame(mat, index=labels, columns=labels)
    df_cka.to_csv(out_dir / "exp2_cka_matrix.csv")
    print(f"  ✓ exp2_cka_matrix.csv")

    return mat, models


# ══════════════════════════════════════════════════════════════════════════════
#  Experiment 3 — Mutual Information Probe
# ══════════════════════════════════════════════════════════════════════════════

def mi_probe(cfg: dict, all_feats: dict, out_dir: Path) -> dict:
    """
    Estimate I(features; condition) and I(features; age_group) for each model.
    Uses sklearn's mutual_info_classif (non-parametric k-NN estimator).

    Key metric: ratio = I(feat;age) / I(feat;cond)
      ratio → 1.0 : equal retention of both labels
      ratio << 1   : age signal heavily compressed
      ratio > 1    : model encodes more age signal than condition (rare)

    This directly answers the research question:
    "Does the representation bottleneck discard age information faster than
     condition information, and which architectures are worst?"
    """
    print("\n" + "═" * 65)
    print("  Experiment 3 — Mutual Information Probe")
    print("═" * 65)

    rand = cfg["evaluation"]["random_state"]
    np.random.seed(rand)

    mi_results: dict[str, dict] = {}

    for name, (X, y_cond, y_age, _) in all_feats.items():
        # PCA(30) before MI — necessary because MI estimator degrades in high dim
        k  = max(2, min(30, X.shape[0] - 1, X.shape[1]))
        Xp = PCA(n_components=k, random_state=rand).fit_transform(
             StandardScaler().fit_transform(X))

        # condition MI
        vc     = (y_cond == 0) | (y_cond == 1)
        mi_c   = float(mutual_info_classif(
                     Xp[vc], y_cond[vc], random_state=rand).mean())

        # age_group MI
        va     = y_age >= 0
        mi_a   = float(mutual_info_classif(
                     Xp[va], y_age[va], random_state=rand).mean())

        ratio  = mi_a / (mi_c + 1e-8)
        mi_results[name] = {
            "mi_condition": mi_c,
            "mi_age_group": mi_a,
            "ratio":        ratio,
        }
        print(f"  {DISPLAY.get(name, name):<14s}  "
              f"I(X;cond)={mi_c:.4f}  "
              f"I(X;age)={mi_a:.4f}  "
              f"ratio={ratio:.3f}")

    if not mi_results:
        print("  [ERR] No MI results")
        return {}

    # ── plot ─────────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    # Panel A: scatter  I(X;cond) vs I(X;age)
    ax = axes[0]
    ax.set_facecolor("white")
    mi_c_vals = [mi_results[m]["mi_condition"] for m in mi_results]
    mi_a_vals = [mi_results[m]["mi_age_group"] for m in mi_results]
    mx = max(max(mi_c_vals), max(mi_a_vals)) * 1.15
    ax.plot([0, mx], [0, mx], "k--", lw=1, alpha=0.35, label="Equal retention")
    ax.fill_between([0, mx], [0, 0], [0, mx], alpha=0.04, color="#1F77B4")
    for name in mi_results:
        mc = mi_results[name]["mi_condition"]
        ma = mi_results[name]["mi_age_group"]
        color = "#D62728" if ma < mc * 0.6 else ("#FF7F0E" if ma < mc else "#2CA02C")
        ax.scatter(mc, ma, s=70, color=color, zorder=5)
        ax.annotate(DISPLAY.get(name, name), (mc, ma),
                    textcoords="offset points", xytext=(5, 3),
                    fontsize=8.5, color="#222")
    ax.set_xlabel("I(features ; condition)", fontsize=12)
    ax.set_ylabel("I(features ; age group)",  fontsize=12)
    ax.set_title("Mutual Information Probe\n"
                 "Points below diagonal = more age info compressed",
                 fontsize=11)
    ax.legend(fontsize=9)
    ax.set_xlim(left=0); ax.set_ylim(bottom=0)

    # Panel B: ratio bar chart
    ax2 = axes[1]
    ax2.set_facecolor("white")
    sorted_items = sorted(mi_results.items(), key=lambda x: x[1]["ratio"])
    mnames = [DISPLAY.get(k, k) for k, _ in sorted_items]
    ratios = [v["ratio"] for _, v in sorted_items]
    bar_colors = ["#D62728" if r < 0.5
                  else ("#FF7F0E" if r < 0.8 else "#2CA02C")
                  for r in ratios]
    bars = ax2.barh(range(len(mnames)), ratios, color=bar_colors, height=0.6)
    ax2.set_yticks(range(len(mnames)))
    ax2.set_yticklabels(mnames, fontsize=10)
    ax2.set_xlabel("Age-Info Retention  =  I(feat;age) / I(feat;cond)", fontsize=11)
    ax2.axvline(1.0, color="grey", lw=1.0, ls="--", alpha=0.5)
    ax2.axvline(0.5, color="#FF7F0E", lw=1.0, ls=":",  alpha=0.6)
    ax2.set_title("Retention Ratio per Model\n"
                  "1.0 = equal  |  <0.5 = severe age-info loss", fontsize=11)
    for bar, val in zip(bars, ratios):
        ax2.text(val + 0.01, bar.get_y() + bar.get_height() / 2,
                 f"{val:.3f}", va="center", fontsize=8.5)

    fig.tight_layout()
    out = out_dir / "exp3_mi_probe.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"\n  ✓ {out.name}")

    (out_dir / "exp3_mi_results.json").write_text(json.dumps(mi_results, indent=2))
    return mi_results


# ══════════════════════════════════════════════════════════════════════════════
#  Experiment 4 — Feature Fusion
# ══════════════════════════════════════════════════════════════════════════════

def feature_fusion(cfg: dict, all_feats: dict, out_dir: Path) -> dict:
    """
    Concatenate complementary model features and re-evaluate.

    Test pairs chosen based on architectural diversity:
      ResNet3D + Graphormer  — volumetric CNN  + relational graph
      ResNet3D + BrainLM     — volumetric CNN  + temporal timeseries
      ResNet3D + GCN-FC      — volumetric CNN  + FC connectivity
      ResNet3D + SwinUNETR   — video CNN       + medical 3D transformer

    If fusion AUC on age_group exceeds the best individual model, the two
    representations are genuinely complementary — each retains age signal
    that the other discards.
    """
    print("\n" + "═" * 65)
    print("  Experiment 4 — Feature Fusion")
    print("═" * 65)

    pairs = [
        ("resnet3d", "graphormer"),
        ("resnet3d", "brainlm"),
        ("resnet3d", "gcn_fc"),
        ("resnet3d", "swinunetr"),
        ("densenet", "graphormer"),   # 2nd-best condition + top-3 age
    ]
    triples = [
        ("resnet3d", "graphormer", "brainlm"),
    ]

    def _eval_models(model_list: list, task: str) -> tuple | None:
        available = [m for m in model_list if m in all_feats]
        if len(available) < 2:
            return None

        # intersect subjects across all models in the set
        sids_sets = [set(map(_norm_sid, all_feats[m][3])) for m in available]
        common    = sorted(set.intersection(*sids_sets))
        if len(common) < 10:
            return None

        # build fused feature matrix
        Xs = []
        for m in available:
            X, _, _, sids = all_feats[m]
            idx  = {_norm_sid(s): i for i, s in enumerate(sids)}
            rows = [idx[s] for s in common if s in idx]
            Xs.append(X[rows])
        X_fused = np.concatenate(Xs, axis=1)

        # labels from first available model
        _, y_cond, y_age, sids_ref = all_feats[available[0]]
        idx_ref   = {_norm_sid(s): i for i, s in enumerate(sids_ref)}
        rows_ref  = [idx_ref[s] for s in common if s in idx_ref]
        y_c = y_cond[rows_ref]
        y_a = y_age[rows_ref]

        if task == "condition":
            valid = (y_c == 0) | (y_c == 1)
            y, n_cls = y_c[valid], 2
        else:
            valid = y_a >= 0
            y, n_cls = y_a[valid], 3

        Xv = X_fused[valid]
        if len(np.unique(y)) < 2 or len(y) < 10:
            return None

        return _quick_cv_auc(Xv, y, n_cls, cfg)

    # ── baselines ─────────────────────────────────────────────────────────────
    unique_models = sorted({m for pair in pairs for m in pair})
    baselines: dict[str, dict] = {}
    print("\n  Individual baselines:")
    for m in unique_models:
        if m not in all_feats:
            continue
        X, y_cond, y_age, _ = all_feats[m]

        vc = (y_cond == 0) | (y_cond == 1)
        va = y_age >= 0

        auc_c, std_c = _quick_cv_auc(X[vc], y_cond[vc], 2, cfg)
        auc_a, std_a = _quick_cv_auc(X[va], y_age[va],   3, cfg)
        baselines[m] = {"condition": (auc_c, std_c), "age_group": (auc_a, std_a)}
        print(f"  {DISPLAY.get(m,m):<14s}  "
              f"cond={auc_c:.3f}±{std_c:.3f}  age={auc_a:.3f}±{std_a:.3f}")

    # ── fusion pairs ──────────────────────────────────────────────────────────
    fusion_results: dict[str, dict] = {}
    print("\n  Fusion pairs:")
    for m1, m2 in pairs:
        key = f"{m1}+{m2}"
        rc = _eval_models([m1, m2], "condition")
        ra = _eval_models([m1, m2], "age_group")
        fusion_results[key] = {"models": [m1, m2], "condition": rc, "age_group": ra}
        if rc and ra:
            # Δ vs best individual
            best_c = max((baselines.get(m, {}).get("condition", (0, 0))[0]
                          for m in [m1, m2] if m in baselines), default=0)
            best_a = max((baselines.get(m, {}).get("age_group",  (0, 0))[0]
                          for m in [m1, m2] if m in baselines), default=0)
            print(f"  {DISPLAY.get(m1,m1)}+{DISPLAY.get(m2,m2):<20s}  "
                  f"cond={rc[0]:.3f}±{rc[1]:.3f} (Δ{rc[0]-best_c:+.3f})  "
                  f"age={ra[0]:.3f}±{ra[1]:.3f}  (Δ{ra[0]-best_a:+.3f})")

    print("\n  Fusion triples:")
    for triple in triples:
        key = "+".join(triple)
        rc  = _eval_models(list(triple), "condition")
        ra  = _eval_models(list(triple), "age_group")
        fusion_results[key] = {"models": list(triple), "condition": rc, "age_group": ra}
        if rc and ra:
            print(f"  {'+'.join(DISPLAY.get(m,m) for m in triple):<32s}  "
                  f"cond={rc[0]:.3f}  age={ra[0]:.3f}")

    # ── plot ──────────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))

    for ax, task, task_label in zip(
            axes,
            ["condition", "age_group"],
            ["Condition (Epilepsy/Healthy)", "Age Group (Child/Adult/Elderly)"]):

        rows = []
        for m in unique_models:
            if m in baselines:
                auc, std = baselines[m][task]
                rows.append({"name": DISPLAY.get(m, m),
                              "auc": auc, "std": std, "kind": "individual"})
        for key, res in fusion_results.items():
            if res[task] is not None:
                auc, std = res[task]
                label = "+".join(DISPLAY.get(m, m) for m in res["models"])
                rows.append({"name": label, "auc": auc, "std": std, "kind": "fusion"})

        rows  = sorted(rows, key=lambda r: r["auc"])
        names = [r["name"]  for r in rows]
        aucs  = [r["auc"]   for r in rows]
        stds  = [r["std"]   for r in rows]
        clrs  = ["#6B8EB5" if r["kind"] == "individual" else "#D62728"
                 for r in rows]

        bars = ax.barh(range(len(names)), aucs, xerr=stds, color=clrs,
                       height=0.62, capsize=3,
                       error_kw={"elinewidth": 1.4})
        ax.set_yticks(range(len(names)))
        ax.set_yticklabels(names, fontsize=9)
        ax.set_xlabel("AUC (5-fold CV)", fontsize=12)
        ax.set_title(f"Feature Fusion — {task_label}", fontsize=11)
        ax.axvline(0.5, color="grey", lw=0.8, ls="--", alpha=0.4)
        for bar, val in zip(bars, aucs):
            ax.text(val + 0.005, bar.get_y() + bar.get_height() / 2,
                    f"{val:.3f}", va="center", fontsize=8.2)

        legend_elems = [Patch(facecolor="#6B8EB5", label="Individual"),
                        Patch(facecolor="#D62728", label="Fusion")]
        ax.legend(handles=legend_elems, fontsize=9, loc="lower right")

    fig.tight_layout()
    out = out_dir / "exp4_feature_fusion.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"\n  ✓ {out.name}")

    # serialise (tuples → lists)
    serialisable = {
        k: {t: list(v[t]) if v[t] else None
            for t in ["condition", "age_group"]}
        for k, v in fusion_results.items()
    }
    (out_dir / "exp4_fusion_results.json").write_text(
        json.dumps(serialisable, indent=2))

    return fusion_results


# ══════════════════════════════════════════════════════════════════════════════
#  Summary report
# ══════════════════════════════════════════════════════════════════════════════

def write_summary(exp_results: dict, out_dir: Path):
    lines = [
        "═" * 70,
        "  PANDA fMRI — Information Loss Diagnostic Summary",
        "═" * 70, "",
    ]

    if "mi" in exp_results and exp_results["mi"]:
        lines.append("  Mutual Information — Age Retention Ratio (I(feat;age)/I(feat;cond))")
        lines.append("  " + "─" * 60)
        sorted_mi = sorted(exp_results["mi"].items(),
                           key=lambda x: x[1]["ratio"], reverse=True)
        for name, res in sorted_mi:
            flag = ("◀ high loss" if res["ratio"] < 0.5
                    else ("  moderate" if res["ratio"] < 0.8 else "  good"))
            lines.append(f"  {DISPLAY.get(name,name):<14s}  "
                         f"ratio={res['ratio']:.3f}  {flag}")
        lines.append("")

    if "layer_probe" in exp_results and exp_results["layer_probe"]:
        lines.append("  Layer Probe — AUC by Depth")
        lines.append("  " + "─" * 60)
        for lname, tasks in exp_results["layer_probe"].items():
            parts = []
            for t in ["condition", "age_group"]:
                if t in tasks:
                    parts.append(f"{t}={tasks[t]['auc_mean']:.3f}")
            lines.append(f"  {lname:<10s}  " + "  ".join(parts))
        lines.append("")

    lines += ["═" * 70, ""]
    report = "\n".join(lines)
    print("\n" + report)
    (out_dir / "information_loss_summary.txt").write_text(report)
    print(f"  ✓ information_loss_summary.txt")


# ══════════════════════════════════════════════════════════════════════════════
#  Main
# ══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="PANDA fMRI — Information Loss Diagnostics")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--exp",    default="all",
                        help="Comma-separated: layer_probe, cka, mi, fusion, all")
    parser.add_argument("--device", default="cpu",
                        help="cuda or cpu (layer_probe only)")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    out_dir = Path(cfg["results"]["plots_dir"]) / "information_loss"
    out_dir.mkdir(parents=True, exist_ok=True)

    exps    = [e.strip() for e in args.exp.split(",")]
    run_all = "all" in exps

    print("\n" + "═" * 65)
    print("  PANDA fMRI — Information Loss Diagnostics")
    print(f"  Experiments : {exps}")
    print(f"  Output      : {out_dir}")
    print("═" * 65)

    print("\n  Loading all model features …")
    all_feats = load_all_features(cfg)

    exp_results = {}

    if run_all or "layer_probe" in exps:
        exp_results["layer_probe"] = layer_probe(cfg, out_dir, device=args.device)

    if run_all or "cka" in exps:
        exp_results["cka"] = compute_pairwise_cka(cfg, all_feats, out_dir)

    if run_all or "mi" in exps:
        exp_results["mi"] = mi_probe(cfg, all_feats, out_dir)

    if run_all or "fusion" in exps:
        exp_results["fusion"] = feature_fusion(cfg, all_feats, out_dir)

    write_summary(exp_results, out_dir)

    print("\n" + "═" * 65)
    print(f"  Done. All outputs in: {out_dir}")
    print("═" * 65 + "\n")


if __name__ == "__main__":
    main()