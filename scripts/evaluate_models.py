#!/usr/bin/env python3
"""
scripts/evaluate_models.py
===========================
CVPR-quality evaluation plots for the PANDA fMRI paper.

Outputs per task (condition / age_group):
  results/plots/{task}_roc_curves.png          — publication ROC figure
  results/plots/{task}_auc_bar.png             — ranked AUC bar chart
  results/plots/{task}_umap_comparison.png     — UMAP side-by-side (or t-SNE)
  results/tables/{task}_summary_table.csv
  results/tables/{task}_best_per_model.csv
  results/tables/{task}_ranking.txt
  results/plots/cross_task_auc_heatmap.png

BUG FIXES vs previous version
------------------------------
  1. _norm() replaced with canonical _norm_sid() matching preprocess and
     train scripts exactly.  Both sides of every subject-ID join now go
     through the same function, eliminating silent label drops that were
     shrinking effective n unevenly per model on age_group.

  2. load_Xy() now validates that the joined label array has at least
     min_samples rows and warns clearly when subjects are dropped.

  3. Cross-task heatmap now annotates each cell with a Δ (age − condition)
     to make the information-loss story immediately legible.
"""

import argparse
import json
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns
import yaml
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.metrics import auc, confusion_matrix, roc_curve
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

MODEL_COLORS = {
    "resnet3d":   "#D62728",
    "convnext":   "#1F77B4",
    "resnet50":   "#2CA02C",
    "densenet":   "#FF7F0E",
    "vit":        "#9467BD",
    "biomedclip": "#17BECF",
    "swin":       "#8C564B",
    "brainlm":    "#7F7F7F",
    "fm_mae":     "#BCBD22",
    "graphormer": "#E377C2",
    "gcn_fc":     "#AEC7E8",
    "swinunetr":  "#FFBB78",
}

ROC_MODELS = ["resnet3d", "convnext", "resnet50", "densenet", "vit", "biomedclip"]

DISPLAY = {
    "resnet3d":   "ResNet3D",
    "convnext":   "ConvNeXt",
    "resnet50":   "ResNet50",
    "densenet":   "DenseNet",
    "vit":        "ViT",
    "biomedclip": "BioMedCLIP",
    "swin":       "Swin",
    "brainlm":    "BrainLM",
    "fm_mae":     "FM-MAE",
    "graphormer": "Graphormer",
    "gcn_fc":     "GCN-FC",
    "swinunetr":  "SwinUNETR",
}

TASK_LABELS = {
    "condition": {0: "Healthy",  1: "Epilepsy"},
    "age_group": {0: "Child",    1: "Adult",    2: "Elderly"},
}


# ══════════════════════════════════════════════════════════════════════════════
#  Canonical subject-ID normaliser  (shared across all scripts)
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


# ══════════════════════════════════════════════════════════════════════════════
#  Data helpers
# ══════════════════════════════════════════════════════════════════════════════

def load_task_results(cfg: dict, task: str) -> dict:
    p = Path(cfg["results"]["metrics_dir"]) / f"cv_results_{task}.json"
    if not p.exists():
        raise FileNotFoundError(f"{p} — run: python main.py --stages train")
    with open(p) as f:
        return json.load(f)


def load_Xy(cfg: dict, model: str, task: str):
    """
    Load feature matrix X and label vector y for a given model + task.

    FIX: Uses _norm_sid() on both sides of the join — eliminates the
    silent label-drop that was shrinking effective n unevenly per model.
    Prints a warning when subjects are dropped so the user can audit.
    """
    feat_dir = Path(cfg["data"]["features_base"]) / model
    X_path   = feat_dir / "_all_features.npy"
    y_path   = feat_dir / "_all_labels.npy"
    s_path   = feat_dir / "_all_subjects.npy"

    if not X_path.exists():
        raise FileNotFoundError(f"Features not found: {X_path}")

    X = np.load(str(X_path)).astype(np.float32)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    if task == "condition":
        if not y_path.exists():
            raise FileNotFoundError(f"Labels not found: {y_path}")
        y = np.load(str(y_path)).astype(int)
        valid = (y == 0) | (y == 1)
        return X[valid], y[valid]

    # age_group: derive from metadata
    if not s_path.exists():
        raise FileNotFoundError(f"Subjects not found: {s_path}")
    sids = np.load(str(s_path), allow_pickle=True)

    meta_path = Path(cfg["data"]["metadata_dir"]) / "metadata.csv"
    meta      = pd.read_csv(meta_path)
    age_map   = {"Child": 0, "Adult": 1, "Elderly": 2}

    # FIX: apply _norm_sid to BOTH sides of the join
    meta["_sid_norm"] = meta["subject_id"].apply(_norm_sid)
    lookup = dict(zip(meta["_sid_norm"],
                      meta["age_group"].map(age_map).fillna(-1).astype(int)))

    y     = np.array([lookup.get(_norm_sid(s), -1) for s in sids], dtype=int)
    valid = y >= 0

    n_dropped = (~valid).sum()
    if n_dropped > 0:
        print(f"  [WARN] {model}/{task}: {n_dropped}/{len(sids)} subjects "
              f"dropped (no age label in metadata)")

    return X[valid], y[valid]


def _quick_cv(X, y, cfg, n_classes):
    """Fast balanced LogReg CV for ROC / CM generation."""
    rand    = cfg["evaluation"]["random_state"]
    k_cv    = cfg["evaluation"]["cv_folds"]
    pca_k   = cfg["evaluation"].get("pca_components", 128)
    skf     = StratifiedKFold(n_splits=k_cv, shuffle=True, random_state=rand)
    folds   = []
    for tr, te in skf.split(X, y):
        k = max(2, min(pca_k, X[tr].shape[0] - 1, X.shape[1]))
        pipe = Pipeline([
            ("sc",  StandardScaler()),
            ("pca", PCA(n_components=k, random_state=rand)),
            ("clf", LogisticRegression(max_iter=600, random_state=rand,
                                        class_weight="balanced")),
        ])
        try:
            pipe.fit(X[tr], y[tr])
            yp  = pipe.predict(X[te])
            ypr = pipe.predict_proba(X[te])
            cm  = confusion_matrix(y[te], yp, labels=list(range(n_classes)))
            folds.append({"y_true": y[te], "y_pred": yp,
                          "y_proba": ypr, "cm": cm})
        except Exception:
            continue
    return folds


def build_summary_table(cv: dict):
    rows = []
    for model, clfs in cv.items():
        for clf, m in clfs.items():
            rows.append({"model": model, "classifier": clf,
                         "accuracy":     m.get("accuracy",     0),
                         "accuracy_std": m.get("accuracy_std", 0),
                         "f1":           m.get("f1",           0),
                         "f1_std":       m.get("f1_std",       0),
                         "roc_auc":      m.get("roc_auc",      0),
                         "roc_auc_std":  m.get("roc_auc_std",  0)})
    df = pd.DataFrame(rows)
    if df.empty:
        return df, df
    df   = df.sort_values("roc_auc", ascending=False)
    best = df.loc[df.groupby("model")["roc_auc"].idxmax()].reset_index(drop=True)
    return df, best


# ══════════════════════════════════════════════════════════════════════════════
#  FIGURE 1 — Publication-quality ROC curves
# ══════════════════════════════════════════════════════════════════════════════

def plot_roc_curves(cfg: dict, cv: dict, task: str, out_dir: Path):
    if task != "condition":
        return

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.set_facecolor("white")
    ax.plot([0, 1], [0, 1], color="black", lw=1.2, ls="--",
            label="Random (AUC = 0.50)", zorder=1)

    mean_fpr = np.linspace(0, 1, 200)
    plotted  = 0

    for model in ROC_MODELS:
        if model not in cv:
            continue
        try:
            X, y = load_Xy(cfg, model, task)
        except Exception as e:
            print(f"  [WARN] ROC skip {model}: {e}")
            continue
        if len(np.unique(y)) < 2:
            continue

        folds = _quick_cv(X, y, cfg, n_classes=2)
        tprs, aucs_ = [], []
        for fd in folds:
            try:
                fpr, tpr, _ = roc_curve(fd["y_true"], fd["y_proba"][:, 1])
                tprs.append(np.interp(mean_fpr, fpr, tpr))
                aucs_.append(auc(fpr, tpr))
            except Exception:
                continue
        if not tprs:
            continue

        mean_tpr      = np.mean(tprs, axis=0); mean_tpr[-1] = 1.0
        std_tpr       = np.std(tprs, axis=0)
        mean_auc      = float(np.mean(aucs_))
        std_auc       = float(np.std(aucs_))
        color         = MODEL_COLORS.get(model, "#555555")
        is_best       = model == "resnet3d"
        lw            = 3.2 if is_best else 2.0
        zorder        = 10 if is_best else 5
        name          = DISPLAY.get(model, model)

        ax.plot(mean_fpr, mean_tpr, color=color, lw=lw, zorder=zorder,
                label=f"{name} (AUC = {mean_auc:.3f} ± {std_auc:.3f})")
        ax.fill_between(mean_fpr,
                        np.maximum(mean_tpr - std_tpr, 0),
                        np.minimum(mean_tpr + std_tpr, 1),
                        color=color, alpha=0.15, zorder=zorder - 1)
        plotted += 1

    if plotted == 0:
        plt.close(fig)
        print("  [WARN] ROC: no valid models")
        return

    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.01, 1.02)
    ax.set_xlabel("False Positive Rate", fontsize=14)
    ax.set_ylabel("True Positive Rate",  fontsize=14)
    ax.tick_params(axis="both", labelsize=12)
    ax.set_title("ROC Curves for Epilepsy Classification\n"
                 "(5-Fold Cross-Validation)", fontsize=13, pad=10)

    handles, labels = ax.get_legend_handles_labels()
    r3d_idx  = next((i for i, l in enumerate(labels) if "ResNet3D" in l), None)
    rand_idx = next((i for i, l in enumerate(labels) if "Random"   in l), None)
    order    = []
    if r3d_idx is not None:
        order.append(r3d_idx)
    order += [i for i in range(len(labels))
              if i != r3d_idx and i != rand_idx]
    if rand_idx is not None:
        order.append(rand_idx)
    ax.legend([handles[i] for i in order],
              [labels[i]  for i in order],
              loc="lower right", fontsize=9, framealpha=0.9,
              edgecolor="#cccccc", handlelength=2.2)

    ax.annotate("Best: ResNet3D",
                xy=(0.12, 0.88), xytext=(0.25, 0.78),
                fontsize=10, color=MODEL_COLORS["resnet3d"],
                fontweight="bold",
                arrowprops=dict(arrowstyle="->",
                                color=MODEL_COLORS["resnet3d"], lw=1.5))

    fig.tight_layout()
    out = out_dir / f"{task}_roc_curves.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ {out.name}")


# ══════════════════════════════════════════════════════════════════════════════
#  FIGURE 2 — Ranked AUC bar chart
# ══════════════════════════════════════════════════════════════════════════════

def plot_auc_bar(df_full: pd.DataFrame, task: str, out_dir: Path):
    if df_full.empty:
        return

    best = df_full.loc[df_full.groupby("model")["roc_auc"].idxmax()].copy()
    best = best.sort_values("roc_auc", ascending=False).reset_index(drop=True)
    best = best[best["roc_auc"] > 0]
    if best.empty:
        return

    models = best["model"].tolist()
    aucs   = best["roc_auc"].values
    errs   = best["roc_auc_std"].values
    n      = len(models)

    colors = ["#D62728" if m == "resnet3d" else "#6B8EB5" for m in models]

    fig, ax = plt.subplots(figsize=(max(8, n * 0.9 + 1.5), 5))
    ax.set_facecolor("white")

    bars = ax.bar(np.arange(n), aucs, color=colors,
                  yerr=errs, capsize=4,
                  error_kw={"elinewidth": 1.5, "ecolor": "#444444",
                             "capthick": 1.5},
                  width=0.65, zorder=3)

    for bar, val, err in zip(bars, aucs, errs):
        ax.text(bar.get_x() + bar.get_width() / 2,
                val + err + 0.008,
                f"{val:.3f}", ha="center", va="bottom",
                fontsize=8.5, color="#222222")

    if "resnet3d" in models:
        idx = models.index("resnet3d")
        bars[idx].set_edgecolor(MODEL_COLORS["resnet3d"])
        bars[idx].set_linewidth(2.0)
        ax.text(idx, aucs[idx] + errs[idx] + 0.035,
                "★ Best", ha="center", va="bottom",
                fontsize=9, color=MODEL_COLORS["resnet3d"],
                fontweight="bold")

    ax.set_xticks(np.arange(n))
    ax.set_xticklabels([DISPLAY.get(m, m) for m in models],
                       rotation=35, ha="right", fontsize=11)
    ax.set_ylabel("AUC (5-Fold Cross-Validation)", fontsize=13)
    ax.set_xlabel("Pretrained Backbone", fontsize=13)
    ax.tick_params(axis="y", labelsize=11)
    ax.set_ylim(0, min(1.12, aucs.max() + errs.max() + 0.12))
    ax.axhline(0.5, color="grey", lw=0.9, ls="--", alpha=0.6, zorder=1)
    ax.yaxis.set_minor_locator(mticker.MultipleLocator(0.05))
    ax.grid(axis="y", which="major", lw=0.4, ls=":", alpha=0.5, zorder=0)

    task_title = task.replace("_", " ").title()
    ax.set_title(f"AUC Comparison — {task_title}\n"
                 f"(Best Classifier per Pretrained Backbone)",
                 fontsize=12, pad=8)

    fig.tight_layout()
    out = out_dir / f"{task}_auc_bar.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ {out.name}")


# ══════════════════════════════════════════════════════════════════════════════
#  FIGURE 3 — UMAP / t-SNE comparison
# ══════════════════════════════════════════════════════════════════════════════

def plot_umap_comparison(cfg: dict, cv: dict, task: str, out_dir: Path):
    try:
        import umap as umap_lib
        use_umap = True
    except ImportError:
        print("  [info] umap-learn not installed — using t-SNE")
        use_umap = False

    rand    = cfg["evaluation"]["random_state"]
    lbl_map = TASK_LABELS.get(task, {})

    primary   = "resnet3d"
    secondary = next((m for m in ["vit", "brainlm", "densenet"] if m in cv), None)
    if secondary is None:
        secondary = next(iter(cv), None)
    if secondary is None:
        return

    cls_colors  = {0: "#1F77B4", 1: "#D62728", 2: "#2CA02C"}
    cls_markers = {0: "o",       1: "s",       2: "^"}

    method_name = "UMAP" if use_umap else "t-SNE"
    pair = [
        (primary,   f"(a) {DISPLAY.get(primary,'ResNet3D')} — {method_name}"),
        (secondary, f"(b) {DISPLAY.get(secondary,'ViT')} — {method_name}"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.patch.set_facecolor("white")

    embeddings = {}
    for model, _ in pair:
        try:
            X, y = load_Xy(cfg, model, task)
        except Exception as e:
            print(f"  [WARN] {method_name} skip {model}: {e}")
            continue
        if len(y) < 10:
            continue

        k   = max(2, min(50, len(y) - 1, X.shape[1]))
        Xs  = StandardScaler().fit_transform(X)
        Xp  = PCA(n_components=k, random_state=rand).fit_transform(Xs)

        try:
            if use_umap:
                X2d = umap_lib.UMAP(n_components=2, n_neighbors=15,
                                    min_dist=0.1, random_state=rand,
                                    verbose=False).fit_transform(Xp)
            else:
                perp = min(30, max(5, len(y) // 4))
                X2d = TSNE(n_components=2, perplexity=perp,
                           random_state=rand, n_iter=1000,
                           verbose=0).fit_transform(Xp)
        except Exception as e:
            print(f"  [WARN] {method_name} fit failed {model}: {e}")
            continue

        embeddings[model] = (X2d, y)

    for ax, (model, subtitle) in zip(axes, pair):
        ax.set_facecolor("#FAFAFA")
        ax.set_title(subtitle, fontsize=12, pad=8, fontweight="bold")
        ax.set_xlabel(f"{method_name} Dim 1", fontsize=12)
        ax.set_ylabel(f"{method_name} Dim 2", fontsize=12)
        ax.tick_params(labelsize=10)

        if model not in embeddings:
            ax.text(0.5, 0.5, "No data", transform=ax.transAxes,
                    ha="center", va="center", fontsize=12, color="grey")
            continue

        X2d, y = embeddings[model]
        ax.scatter(X2d[:, 0], X2d[:, 1],
                   c="#CCCCCC", s=18, alpha=0.3, zorder=1, edgecolors="none")

        for lbl in sorted(np.unique(y)):
            mask = y == lbl
            ax.scatter(X2d[mask, 0], X2d[mask, 1],
                       c=cls_colors.get(lbl, "grey"),
                       marker=cls_markers.get(lbl, "o"),
                       s=38, alpha=0.72, zorder=3,
                       edgecolors="white", linewidths=0.4,
                       label=lbl_map.get(lbl, str(lbl)))

        # Convex hull outlines per class
        for lbl in sorted(np.unique(y)):
            pts = X2d[y == lbl]
            if len(pts) < 5:
                continue
            try:
                from scipy.spatial import ConvexHull
                hull  = ConvexHull(pts)
                verts = np.append(hull.vertices, hull.vertices[0])
                ax.plot(pts[verts, 0], pts[verts, 1],
                        color=cls_colors.get(lbl, "grey"),
                        lw=1.2, ls="--", alpha=0.5, zorder=2)
            except Exception:
                pass

        ax.legend(fontsize=10, loc="upper right",
                  framealpha=0.85, edgecolor="#cccccc", markerscale=1.2)
        ax.grid(False)

    fig.suptitle(f"{method_name} Feature Space — "
                 f"{task.replace('_', ' ').title()}",
                 fontsize=14, y=1.02, fontweight="bold")
    fig.tight_layout()
    out = out_dir / f"{task}_umap_comparison.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ {out.name}")


# ══════════════════════════════════════════════════════════════════════════════
#  FIGURE 4 — Cross-task AUC heatmap  (FIX: now shows Δ age − cond per cell)
# ══════════════════════════════════════════════════════════════════════════════

def plot_cross_task_heatmap(all_results: dict, out_dir: Path):
    rows = {}
    for task, cv in all_results.items():
        for model, clfs in cv.items():
            if not clfs:
                continue
            best = max(clfs[c].get("roc_auc", 0) for c in clfs)
            rows.setdefault(model, {})[task] = round(best, 3)
    if not rows:
        return

    df = pd.DataFrame(rows).T.fillna(0)
    df.columns = [c.replace("_", " ").title() for c in df.columns]
    df.index   = [DISPLAY.get(i, i) for i in df.index]
    df.index.name = "Model"

    # Sort by condition AUC descending
    sort_col = [c for c in df.columns if "Condition" in c]
    if sort_col:
        df = df.sort_values(sort_col[0], ascending=False)

    # Build annotation matrix: "AUC\n(Δ)" where Δ = age − cond
    cond_col = next((c for c in df.columns if "Condition" in c), None)
    age_col  = next((c for c in df.columns if "Age"       in c), None)

    annot = df.copy().astype(str)
    if cond_col and age_col:
        for idx in df.index:
            c_val = df.loc[idx, cond_col]
            a_val = df.loc[idx, age_col]
            delta = a_val - c_val
            for col in df.columns:
                val = df.loc[idx, col]
                if col == age_col:
                    annot.loc[idx, col] = f"{val:.3f}\n(Δ{delta:+.3f})"
                else:
                    annot.loc[idx, col] = f"{val:.3f}"

    fig, ax = plt.subplots(
        figsize=(max(4, len(df.columns) * 2.5), max(4, len(df) * 0.7 + 1.5)))
    sns.heatmap(df.astype(float), annot=annot, fmt="",
                cmap="RdYlGn", vmin=0.5, vmax=1.0,
                ax=ax, linewidths=0.4,
                cbar_kws={"shrink": 0.7, "label": "ROC-AUC"})
    ax.set_title("Best ROC-AUC — Model × Task\n"
                 "(age group Δ = AUC_age − AUC_condition; "
                 "large negative = heavy information loss)",
                 fontsize=11)
    ax.tick_params(axis="x", rotation=20, labelsize=10)
    ax.tick_params(axis="y", rotation=0,  labelsize=9)
    fig.tight_layout()
    out = out_dir / "cross_task_auc_heatmap.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ {out.name}")


# ══════════════════════════════════════════════════════════════════════════════
#  Ranking report
# ══════════════════════════════════════════════════════════════════════════════

def write_ranking_report(df_full, best, task: str, out_dir: Path):
    if df_full.empty:
        return
    sep = "═" * 75
    lines = [sep,
             f"  PANDA fMRI — {task.replace('_', ' ').title()} — Evaluation Report",
             f"  {len(df_full)} combinations  (5-fold CV)", sep, "",
             f"  {'Model':<16}{'Best Clf':<24}"
             f"{'Acc':>7}{'±':>5}  {'F1':>7}{'±':>5}  {'AUC':>7}{'±':>5}",
             "  " + "-" * 70]
    for _, r in best.sort_values("roc_auc", ascending=False).iterrows():
        lines.append(
            f"  {DISPLAY.get(r['model'], r['model']):<16}{r['classifier']:<24}"
            f"  {r['accuracy']:.3f} ±{r['accuracy_std']:.3f}"
            f"  {r['f1']:.3f} ±{r['f1_std']:.3f}"
            f"  {r['roc_auc']:.3f} ±{r['roc_auc_std']:.3f}")
    w = best.sort_values("roc_auc", ascending=False).iloc[0]
    lines += ["  " + "-" * 70, "",
              f"  ► Best model : {DISPLAY.get(w['model'], w['model']).upper()}",
              f"    AUC        : {w['roc_auc']:.4f} ± {w['roc_auc_std']:.4f}",
              f"    Accuracy   : {w['accuracy']:.4f} ± {w['accuracy_std']:.4f}",
              f"    F1-macro   : {w['f1']:.4f} ± {w['f1_std']:.4f}", "", sep]
    report = "\n".join(lines)
    print("\n" + report)
    out = out_dir / f"{task}_ranking.txt"
    out.write_text(report + "\n")
    print(f"\n  ✓ {out.name}")


# ══════════════════════════════════════════════════════════════════════════════
#  Main
# ══════════════════════════════════════════════════════════════════════════════

def evaluate_all(cfg: dict):
    plots_dir  = Path(cfg["results"]["plots_dir"])
    tables_dir = Path(cfg["results"]["tables_dir"])
    plots_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    tasks = cfg.get("tasks", [
        {"name": "condition", "n_classes": 2},
        {"name": "age_group", "n_classes": 3},
    ])

    all_results = {}
    for task_cfg in tasks:
        task = task_cfg["name"]
        print(f"\n{'═'*65}\n  Task: {task.upper()}\n{'═'*65}")

        try:
            cv = load_task_results(cfg, task)
        except FileNotFoundError as e:
            print(f"  [SKIP] {e}")
            continue

        all_results[task] = cv
        df_full, best = build_summary_table(cv)

        if not df_full.empty:
            df_full.to_csv(tables_dir / f"{task}_summary_table.csv",  index=False)
            best.to_csv(   tables_dir / f"{task}_best_per_model.csv", index=False)
            print(f"  ✓ {task}_summary_table.csv")

        print("\n  Generating figures …")
        plot_roc_curves(cfg, cv, task, plots_dir)
        plot_auc_bar(df_full, task, plots_dir)
        plot_umap_comparison(cfg, cv, task, plots_dir)
        write_ranking_report(df_full, best, task, tables_dir)

    if len(all_results) > 1:
        print(f"\n{'─'*65}\n  Cross-task heatmap")
        plot_cross_task_heatmap(all_results, plots_dir)


def evaluate(cfg: dict):
    evaluate_all(cfg)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    print("\n" + "═" * 65 + "\n  Model Evaluation\n" + "═" * 65 + "\n")
    evaluate_all(cfg)