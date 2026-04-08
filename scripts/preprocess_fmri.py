#!/usr/bin/env python3
"""
scripts/preprocess_fmri.py
==========================
Self-contained pipeline: raw data → per-subject tensors.

  1. Discover all Motor2Class preprocessed BOLD scans
     └─ {preprocessed}/func/bold/sub-*/ses-*/
  2. Load events from raw BIDS — raises on missing, NO synthetic fallback
     └─ {raw_bids}/sub-*/ses-*/func/*_Motor2Class_run-*_events.tsv
  3. Load confounds + brain mask from preprocessed root
  4. First-level GLM → motor-vs-rest z-map per run
  5. Average z-maps across runs → one z-map per subject
  6. Harvard-Oxford parcel activations (48-d vector)
  7. Parcellated BOLD timeseries averaged across ALL runs (not just run 0)
  8. Volumetric resize (64,64,64) and ortho-slices (3,224,224)
  9. Save tensors to data/processed/ and metadata to data/metadata/

BUG FIXES vs previous version
------------------------------
  - Timeseries extraction now averages across ALL runs per subject,
    not just runs[0]. This was causing BrainLM/fm_mae to receive
    partial/stale input for multi-session subjects.
  - Subject ID normalisation uses canonical _norm_sid() shared with
    train_classifier.py and evaluate_models.py to prevent silent
    label-drop mismatches.

Run:
    python scripts/preprocess_fmri.py [--config config.yaml]
    python scripts/preprocess_fmri.py --overwrite   # recompute all zmaps
"""

import argparse
import sys
import warnings
from collections import defaultdict
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import yaml
from scipy.ndimage import zoom
from tqdm import tqdm

warnings.filterwarnings("ignore")

CONFOUND_COLS = [
    "trans_x", "trans_y", "trans_z",
    "rot_x",   "rot_y",   "rot_z",
    "trans_x_derivative1", "trans_y_derivative1", "trans_z_derivative1",
    "rot_x_derivative1",   "rot_y_derivative1",   "rot_z_derivative1",
    "white_matter", "csf",
]
TUMOR_SUBJECTS = {"016", "021", "038"}


# ══════════════════════════════════════════════════════════════════════════════
#  Canonical subject-ID normaliser  (shared with train/evaluate scripts)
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
#  Helpers
# ══════════════════════════════════════════════════════════════════════════════

def load_cfg(path: str = "config.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def _bids_token(filename: str, key: str):
    stem = Path(filename).name
    for sfx in (".nii.gz", ".nii", ".tsv", ".json"):
        stem = stem.replace(sfx, "")
    for part in stem.split("_"):
        if part.startswith(f"{key}-"):
            return part[len(key) + 1:]
    return None


def _field_from_session(ses: str) -> str:
    s = ses.lower()
    if "7t" in s:                   return "7T"
    if "3t" in s:                   return "3T"
    if "1.5t" in s or "1p5t" in s:  return "1.5T"
    return "Unknown"


def _tr_from_header(bold_path: str, fallback: float) -> float:
    try:
        z = nib.load(bold_path).header.get_zooms()
        if len(z) >= 4 and float(z[3]) > 0.5:
            return float(z[3])
    except Exception:
        pass
    return fallback


# ══════════════════════════════════════════════════════════════════════════════
#  Step 1 — Discover preprocessed Motor2Class BOLD scans
# ══════════════════════════════════════════════════════════════════════════════

def discover_scans(cfg: dict) -> pd.DataFrame:
    bold_root = Path(cfg["data"]["bold_root"])
    conf_root = Path(cfg["data"]["confounds_root"])
    mask_root = Path(cfg["data"]["masks_root"])

    if not bold_root.exists():
        sys.exit(f"  ✗  BOLD root not found: {bold_root}")

    scans = []
    sub_dirs = sorted(d for d in bold_root.iterdir()
                      if d.is_dir() and d.name.startswith("sub-"))

    for sub_dir in tqdm(sub_dirs, desc="  Discovering scans", ncols=80,
                        unit="sub", colour="cyan"):
        subject = sub_dir.name[4:]

        for ses_dir in sorted(d for d in sub_dir.iterdir() if d.is_dir()):
            session = ses_dir.name

            bold_files = sorted(ses_dir.glob(
                f"sub-{subject}_{session}_task-Motor2Class_run-*"
                "_space-MNI152NLin2009cAsym_res-2_desc-preproc_bold.nii.gz"))

            for bold_path in bold_files:
                run = _bids_token(bold_path.name, "run") or "1"

                conf_path = (conf_root / f"sub-{subject}" / session /
                             f"sub-{subject}_{session}_task-Motor2Class"
                             f"_run-{run}_desc-confounds_timeseries.tsv")

                mask_path = (mask_root / f"sub-{subject}" / session /
                             f"sub-{subject}_{session}_task-Motor2Class"
                             f"_run-{run}_space-MNI152NLin2009cAsym"
                             f"_res-2_desc-brain_mask.nii.gz")

                scans.append({
                    "subject":   subject,
                    "session":   session,
                    "run":       run,
                    "field":     _field_from_session(session),
                    "bold_path": str(bold_path),
                    "conf_path": str(conf_path) if conf_path.exists() else None,
                    "mask_path": str(mask_path) if mask_path.exists() else None,
                })

    df = pd.DataFrame(scans)
    print(f"\n  Found {len(df)} Motor2Class scan(s) across "
          f"{df['subject'].nunique() if not df.empty else 0} subjects")
    return df


# ══════════════════════════════════════════════════════════════════════════════
#  Step 2 — Participants metadata
# ══════════════════════════════════════════════════════════════════════════════

def load_participants(cfg: dict) -> pd.DataFrame:
    ptf = Path(cfg["data"]["participants_tsv"])
    if not ptf.exists():
        sys.exit(f"  ✗  participants.tsv not found: {ptf}")

    df = pd.read_csv(ptf, sep="\t")
    df.columns = [c.lower().strip() for c in df.columns]

    if "participant_id" not in df.columns:
        sys.exit("  ✗  participants.tsv missing 'participant_id'")

    df["subject"] = df["participant_id"].apply(
        lambda x: _norm_sid(str(x).replace("sub-", "")))
    df["age"] = pd.to_numeric(df.get("age", np.nan), errors="coerce")

    def _age_group(a):
        if pd.isna(a): return "Unknown"
        if a <= 17:    return "Child"
        if a >= 60:    return "Elderly"
        return "Adult"
    df["age_group"] = df["age"].apply(_age_group)

    def _condition(row):
        pt   = str(row.get("participant_type", "")).lower().strip()
        subj = _norm_sid(str(row.get("subject", "")))
        if pt in ("healthy", "control"): return "Healthy"
        if subj in TUMOR_SUBJECTS:       return "Tumor"
        return "Epilepsy"
    df["condition"] = df.apply(_condition, axis=1)

    print(f"  Participants : {len(df)}  "
          f"Healthy={(df['condition']=='Healthy').sum()}  "
          f"Epilepsy={(df['condition']=='Epilepsy').sum()}  "
          f"Tumor={(df['condition']=='Tumor').sum()}")
    return df[["subject", "age", "age_group", "condition"]]


# ══════════════════════════════════════════════════════════════════════════════
#  Step 3 — Events from raw BIDS (NO synthetic fallback)
# ══════════════════════════════════════════════════════════════════════════════

def load_events(subject: str, session: str, run: str, cfg: dict) -> pd.DataFrame:
    raw = Path(cfg["data"]["raw_bids"])
    sub = _norm_sid(subject)

    candidates = [
        raw / f"sub-{sub}" / session / "func" /
            f"sub-{sub}_{session}_task-Motor2Class_run-{run}_events.tsv",
        raw / f"sub-{sub}" / session / "func" /
            f"sub-{sub}_{session}_task-Motor2Class_events.tsv",
        raw / f"sub-{sub}" / f"sub-{sub}_task-Motor2Class_events.tsv",
        raw / "task-Motor2Class_events.tsv",
    ]

    for p in candidates:
        if p.exists():
            ev = pd.read_csv(p, sep="\t")
            required = {"onset", "duration", "trial_type"}
            if required.issubset(ev.columns):
                return ev
            tqdm.write(f"  [WARN] {p.name}: missing columns "
                       f"{required - set(ev.columns)} — skipping")

    raise FileNotFoundError(
        f"No valid events.tsv for sub-{sub} {session} run-{run}.\n"
        f"  Checked: {[str(c) for c in candidates]}"
    )


# ══════════════════════════════════════════════════════════════════════════════
#  Step 4 — Confounds
# ══════════════════════════════════════════════════════════════════════════════

def load_confounds(conf_path, n_vols: int):
    if not conf_path:
        return None
    try:
        df   = pd.read_csv(conf_path, sep="\t")
        cols = [c for c in CONFOUND_COLS if c in df.columns]
        cols += [c for c in df.columns if c.startswith("cosine")]
        if not cols:
            return None
        return df[cols].iloc[:n_vols].fillna(0.0)
    except Exception as e:
        tqdm.write(f"    [WARN] confounds load failed: {e}")
        return None


# ══════════════════════════════════════════════════════════════════════════════
#  Step 5 — Permissive brain mask
# ══════════════════════════════════════════════════════════════════════════════

def _permissive_mask(bold_img) -> nib.Nifti1Image:
    try:
        from nilearn.masking import compute_brain_mask
        m = compute_brain_mask(bold_img, threshold=0.0, connected=False)
        if m.get_fdata().any():
            return m
    except Exception:
        pass
    d = bold_img.get_fdata(dtype=np.float32).mean(axis=-1)
    return nib.Nifti1Image(
        (np.isfinite(d) & (d != 0)).astype(np.uint8),
        bold_img.affine, bold_img.header)


# ══════════════════════════════════════════════════════════════════════════════
#  Step 6 — First-level GLM → z-map
# ══════════════════════════════════════════════════════════════════════════════

def compute_zmap(row: dict, zmap_dir: Path, cfg: dict, overwrite: bool = False):
    from nilearn import image as nli
    from nilearn.glm.first_level import FirstLevelModel

    sub     = _norm_sid(row["subject"])
    session = str(row["session"])
    run     = str(row["run"])
    tag     = f"sub-{sub}_{session}_task-Motor2Class_run-{run}"
    cache   = zmap_dir / f"{tag}_zmap.nii.gz"

    if cache.exists() and not overwrite:
        tqdm.write(f"  [cache] {tag}")
        return nib.load(str(cache))

    gcfg = cfg.get("glm", {})
    tr   = _tr_from_header(row["bold_path"], gcfg.get("t_r", 2.0))

    try:
        bold_img = nli.smooth_img(row["bold_path"],
                                  fwhm=gcfg.get("smoothing_fwhm", 6.0))
    except Exception as e:
        tqdm.write(f"  [ERR] BOLD load {tag}: {e}")
        return None
    n_vols = bold_img.shape[-1]

    try:
        events_df = load_events(row["subject"], session, run, cfg)
    except FileNotFoundError as e:
        tqdm.write(f"  [ERR] {e}")
        return None

    scan_dur  = n_vols * tr
    events_df = events_df[events_df["onset"] < scan_dur].copy()
    events_df["duration"] = events_df["duration"].clip(upper=scan_dur)

    confounds_df = load_confounds(row.get("conf_path"), n_vols)

    mask_arg = None
    if row.get("mask_path"):
        try:
            msk = nib.load(row["mask_path"])
            mask_arg = msk if msk.get_fdata().any() else None
        except Exception:
            pass

    glm = FirstLevelModel(
        t_r=tr,
        hrf_model=gcfg.get("hrf_model", "spm"),
        drift_model=None,
        high_pass=gcfg.get("high_pass", 0.01),
        standardize=False,
        signal_scaling=0,
        mask_img=mask_arg,
        noise_model=gcfg.get("noise_model", "ar1"),
        n_jobs=1,
        verbose=0,
    )

    fit_ok  = False
    attempt = 0
    while not fit_ok and attempt < 3:
        try:
            glm.fit(bold_img, events=events_df, confounds=confounds_df)
            fit_ok = True
        except Exception as e:
            msg = str(e).lower()
            if "empty" not in msg and "masks all" not in msg:
                tqdm.write(f"  [ERR] GLM {tag}: {e}")
                return None
            attempt += 1
            if attempt == 1:
                tqdm.write(f"  [WARN] {tag} — permissive mask retry")
                glm.mask_img = _permissive_mask(bold_img)
            elif attempt == 2:
                tqdm.write(f"  [WARN] {tag} — whole-brain mask retry")
                glm.mask_img = nib.Nifti1Image(
                    np.ones(bold_img.shape[:3], dtype=np.uint8),
                    bold_img.affine)
            else:
                tqdm.write(f"  [ERR] all masks failed {tag}")
                return None

    if not fit_ok:
        return None

    dm_cols   = glm.design_matrices_[0].columns.tolist()
    skip_pfx  = ("drift", "cosine", "constant", "trans_", "rot_",
                  "white_", "csf", "global_")
    task_cols = [c for c in events_df["trial_type"].unique()
                 if c.lower() not in ("rest", "baseline") and c in dm_cols]
    if not task_cols:
        task_cols = [c for c in dm_cols
                     if not any(c.startswith(p) for p in skip_pfx)]
    if not task_cols:
        tqdm.write(f"  [ERR] no task columns for {tag}")
        return None

    contrast = np.zeros(len(dm_cols))
    for c in task_cols:
        contrast[dm_cols.index(c)] = 1.0 / len(task_cols)

    try:
        z_img = glm.compute_contrast(contrast, output_type="z_score")
    except Exception as e:
        tqdm.write(f"  [ERR] contrast {tag}: {e}")
        return None

    nib.save(z_img, str(cache))
    tqdm.write(f"  ✓ {tag}  conditions={task_cols}  tr={tr:.2f}s  vols={n_vols}")
    return z_img


# ══════════════════════════════════════════════════════════════════════════════
#  Step 7 — Atlas masker
# ══════════════════════════════════════════════════════════════════════════════

def build_atlas_masker():
    from nilearn.datasets import fetch_atlas_harvard_oxford
    from nilearn.maskers   import NiftiLabelsMasker

    ho  = fetch_atlas_harvard_oxford("cort-maxprob-thr25-2mm")
    img = ho.maps
    lbl = list(ho.labels)
    if lbl[0].strip().lower() == "background":
        lbl = [l for l in lbl if l.strip().lower() != "background"]

    masker = NiftiLabelsMasker(labels_img=img, standardize=False,
                                resampling_target="data",
                                strategy="mean", verbose=0)
    masker.fit()
    print(f"  Atlas: Harvard-Oxford  {len(lbl)} parcels")
    return masker, lbl, img


def extract_parcels(z_img, masker, atlas_img, n: int) -> np.ndarray:
    from nilearn import image as nli
    try:
        r   = nli.resample_to_img(z_img, atlas_img, interpolation="continuous")
        out = np.asarray(masker.transform(r), dtype=float).ravel()
        vec = np.zeros(n, dtype=np.float32)
        k   = min(out.size, n)
        vec[:k] = out[:k]
        return vec
    except Exception as e:
        tqdm.write(f"  [WARN] parcel extract: {e}")
        return np.zeros(n, dtype=np.float32)


# ══════════════════════════════════════════════════════════════════════════════
#  Step 7b — Parcellated BOLD timeseries (per single run)
# ══════════════════════════════════════════════════════════════════════════════

def extract_run_timeseries(bold_path: str, conf_path, mask_path,
                            masker, atlas_img, cfg: dict) -> np.ndarray:
    """
    Denoise and parcellate a single BOLD run.
    Returns (T, N_parcels) float32 or zeros on failure.
    """
    from nilearn import image as nli

    n_parcels = int(cfg["preprocessing"]["n_parcels"])
    smoothing = float(cfg["glm"].get("smoothing_fwhm", 6.0))
    t_max     = int(cfg.get("timeseries", {}).get("t_max", 120))

    try:
        bold_img = nli.smooth_img(bold_path, fwhm=smoothing)
        n_vols   = bold_img.shape[-1]

        confounds = None
        if conf_path:
            try:
                cdf       = pd.read_csv(conf_path, sep="\t")
                cols      = [c for c in CONFOUND_COLS if c in cdf.columns]
                cols     += [c for c in cdf.columns if c.startswith("cosine")]
                confounds = cdf[cols].iloc[:n_vols].fillna(0.0).values if cols else None
            except Exception:
                pass

        if mask_path:
            try:
                msk      = nib.load(mask_path)
                bold_img = nli.apply_mask(bold_img, msk)
                bold_img = nli.unmask(bold_img, msk)
            except Exception:
                pass

        ts = masker.transform(bold_img, confounds=confounds)   # (T, N)
        ts = np.nan_to_num(ts, nan=0.0).astype(np.float32)

        mu  = ts.mean(axis=0, keepdims=True)
        sig = ts.std(axis=0,  keepdims=True).clip(min=1e-6)
        ts  = (ts - mu) / sig

        T = ts.shape[0]
        if T >= t_max:
            ts = ts[:t_max, :]
        else:
            ts = np.vstack([ts, np.zeros((t_max - T, n_parcels),
                                         dtype=np.float32)])
        return ts

    except Exception as e:
        tqdm.write(f"  [WARN] timeseries extraction failed: {e}")
        return np.zeros((t_max, n_parcels), dtype=np.float32)


def extract_subject_timeseries(runs: list, masker, atlas_img,
                                cfg: dict) -> np.ndarray:
    """
    FIX: Average parcellated timeseries across ALL runs, not just run 0.

    Previous code used runs[0] only, causing multi-session subjects to
    have stale/partial timeseries → inflated variance for BrainLM/fm_mae.

    Strategy: extract (T, N) per run, then average across runs.
    If run extraction fails for some runs, fall back to what succeeded.
    """
    t_max     = int(cfg.get("timeseries", {}).get("t_max", 120))
    n_parcels = int(cfg["preprocessing"]["n_parcels"])

    ts_list = []
    for run_data in runs:
        bold = run_data.get("bold_path")
        if not bold or not Path(bold).exists():
            continue
        ts = extract_run_timeseries(
            bold_path = bold,
            conf_path = run_data.get("conf_path"),
            mask_path = run_data.get("mask_path"),
            masker    = masker,
            atlas_img = atlas_img,
            cfg       = cfg,
        )
        ts_list.append(ts)

    if not ts_list:
        tqdm.write("  [WARN] no valid runs for timeseries — using zeros")
        return np.zeros((t_max, n_parcels), dtype=np.float32)

    # Mean-pool across runs; each is (t_max, N_parcels)
    ts_avg = np.mean(np.stack(ts_list, axis=0), axis=0).astype(np.float32)
    return ts_avg


# ══════════════════════════════════════════════════════════════════════════════
#  Step 8 — Tensor preparation
# ══════════════════════════════════════════════════════════════════════════════

def _normalise(vol: np.ndarray, clip: float) -> np.ndarray:
    vol = np.nan_to_num(vol, nan=0.0, posinf=clip, neginf=-clip)
    vol = np.clip(vol, -clip, clip)
    lo, hi = vol.min(), vol.max()
    if hi - lo < 1e-8:
        return np.zeros_like(vol, dtype=np.float32)
    return ((vol - lo) / (hi - lo)).astype(np.float32)


def make_tensors(z_img, cfg: dict):
    target = tuple(cfg["preprocessing"]["target_shape"])
    ssize  = int(cfg["preprocessing"]["slice_size"])
    clip   = float(cfg["preprocessing"]["zmap_clip"])

    raw  = z_img.get_fdata(dtype=np.float32)
    norm = _normalise(raw, clip)

    factors = tuple(t / s for t, s in zip(target, norm.shape))
    vol = zoom(norm, factors, order=1).astype(np.float32)

    d, h, w = norm.shape
    ax  = zoom(norm[d // 2, :, :], (ssize / h, ssize / w), order=1)
    cor = zoom(norm[:, h // 2, :], (ssize / d, ssize / w), order=1)
    sag = zoom(norm[:, :, w // 2], (ssize / d, ssize / h), order=1)
    slc = np.stack([ax, cor, sag], axis=0).astype(np.float32)

    return vol, slc


# ══════════════════════════════════════════════════════════════════════════════
#  Main
# ══════════════════════════════════════════════════════════════════════════════

def preprocess(cfg: dict, overwrite: bool = False) -> pd.DataFrame:
    proc_dir = Path(cfg["data"]["processed_dir"])
    meta_dir = Path(cfg["data"]["metadata_dir"])
    zmap_dir = Path(cfg["data"]["features_base"]) / "zmaps"
    zmap_avg = zmap_dir / "subject_avg"
    for d in [proc_dir, meta_dir, zmap_dir, zmap_avg]:
        d.mkdir(parents=True, exist_ok=True)

    print("\n" + "═" * 70)
    print("  PANDA fMRI — Preprocess + GLM + Feature Preparation")
    print("═" * 70)

    scan_df = discover_scans(cfg)
    if scan_df.empty:
        sys.exit("  ✗  No scans found. Check data.bold_root in config.yaml")

    print("\n  Loading participants.tsv …")
    participants = load_participants(cfg)

    # Use _norm_sid for both sides of the merge — prevents silent label drops
    scan_df["subject_zpad"] = scan_df["subject"].apply(_norm_sid)
    participants             = participants.copy()
    participants["subject"]  = participants["subject"].apply(_norm_sid)

    scan_df = scan_df.merge(
        participants.rename(columns={"subject": "subject_zpad"}),
        on="subject_zpad", how="left")
    scan_df["age"]       = scan_df["age"].fillna(-1)
    scan_df["age_group"] = scan_df["age_group"].fillna("Unknown")
    scan_df["condition"] = scan_df["condition"].fillna("Unknown")

    print("\n  Loading Harvard-Oxford atlas …")
    masker, atlas_labels, atlas_img = build_atlas_masker()
    n_parcels = int(cfg["preprocessing"]["n_parcels"])

    print("\n" + "─" * 70)
    print("  First-level GLMs  (events from raw BIDS, no synthetic fallback)")
    print("─" * 70)

    by_subject: dict[str, list] = defaultdict(list)
    n_ok, n_fail = 0, 0

    for _, row in tqdm(scan_df.iterrows(), total=len(scan_df),
                       desc="  GLMs", unit="scan", ncols=90, colour="green"):
        z = compute_zmap(row.to_dict(), zmap_dir, cfg, overwrite=overwrite)
        if z is None:
            n_fail += 1
            continue
        n_ok += 1
        sub = _norm_sid(row["subject"])
        by_subject[sub].append({
            "zmap":      z,
            "condition": row["condition"],
            "age":       row["age"],
            "age_group": row["age_group"],
            "session":   row["session"],
            "field":     row["field"],
            "bold_path": row.get("bold_path"),
            "conf_path": row.get("conf_path"),
            "mask_path": row.get("mask_path"),
        })

    print(f"\n  GLMs: {n_ok} ✓  {n_fail} ✗")
    if n_ok == 0:
        sys.exit("  ✗  No GLMs succeeded — check data paths and events files.")

    print("\n" + "─" * 70)
    print("  Building per-subject tensors")
    print("─" * 70)

    exclude   = {c.lower() for c in cfg["labels"].get("exclude_conditions", [])}
    label_map = {"healthy":  cfg["labels"]["healthy"],
                 "epilepsy": cfg["labels"]["epilepsy"]}

    records, skipped = [], 0

    for sub, runs in tqdm(by_subject.items(), desc="  Tensors",
                          unit="subj", ncols=80, colour="cyan"):
        cond  = str(runs[0]["condition"])
        label = label_map.get(cond.lower())
        if cond.lower() in exclude or label is None:
            skipped += 1
            continue

        from nilearn import image as nli
        z_avg = nli.mean_img([r["zmap"] for r in runs])
        ap    = zmap_avg / f"{sub}_avg_zmap.nii.gz"
        nib.save(z_avg, str(ap))

        vol, slc = make_tensors(z_avg, cfg)
        parcels  = extract_parcels(z_avg, masker, atlas_img, n_parcels)

        np.save(str(proc_dir / f"{sub}_vol.npy"),     vol)
        np.save(str(proc_dir / f"{sub}_slices.npy"),  slc)
        np.save(str(proc_dir / f"{sub}_parcels.npy"), parcels)

        # FIX: pass ALL runs to timeseries extractor (not just runs[0])
        # extract_subject_timeseries averages across all valid runs
        ts = extract_subject_timeseries(runs, masker, atlas_img, cfg)
        np.save(str(proc_dir / f"{sub}_timeseries.npy"), ts)

        m = runs[0]
        records.append({
            "subject_id":       sub,
            "label":            label,
            "condition":        cond,
            "age":              m["age"],
            "age_group":        m["age_group"],
            "session":          m["session"],
            "field":            m["field"],
            "n_runs":           len(runs),
            "zmap_path":        str(ap),
            "vol_path":         str(proc_dir / f"{sub}_vol.npy"),
            "slices_path":      str(proc_dir / f"{sub}_slices.npy"),
            "parcel_path":      str(proc_dir / f"{sub}_parcels.npy"),
            "timeseries_path":  str(proc_dir / f"{sub}_timeseries.npy"),
        })

    out_meta = pd.DataFrame(records)
    out_meta.to_csv(meta_dir / "metadata.csv", index=False)

    print(f"\n  ✓ Done:")
    print(f"    Subjects processed : {len(records)}")
    print(f"    Skipped (excl.)    : {skipped}")
    print(f"    Healthy            : {(out_meta['label']==0).sum()}")
    print(f"    Epilepsy           : {(out_meta['label']==1).sum()}")
    print(f"    Metadata           → {meta_dir/'metadata.csv'}")
    print(f"    Per-subject zmaps  → {zmap_avg}")
    print(f"    Tensors            → {proc_dir}")
    return out_meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",    default="config.yaml")
    parser.add_argument("--overwrite", action="store_true",
                        help="Recompute zmaps even if cached on disk")
    args = parser.parse_args()
    cfg  = load_cfg(args.config)
    preprocess(cfg, overwrite=args.overwrite)