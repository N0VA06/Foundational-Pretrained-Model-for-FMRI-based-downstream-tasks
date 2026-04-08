#!/usr/bin/env python3
"""
scripts/extract_features.py
============================
Passes preprocessed fMRI data through all 10 pretrained extractors.

Input types per model:
  timeseries  brainlm, fm_mae        (B, T, N_parcels)
  slice       resnet50, vit, swin,   (B, 3, 224, 224)
              convnext, densenet
  volume      resnet3d, swinunetr    (B, 1, D, H, W)
  graph       gcn_fc                 (B, N_parcels, N_parcels)

Run:
    python scripts/extract_features.py [--config config.yaml] [--models all]
    python scripts/extract_features.py --models brainlm,fm_mae
"""

import argparse
import warnings
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from scripts.load_models import get_extractor, MODEL_NAMES, INPUT_TYPE

warnings.filterwarnings("ignore")


# ── Dataset classes ───────────────────────────────────────────────────────────

class SliceDataset(Dataset):
    """(3, 224, 224) ortho-slices for 2D models."""
    def __init__(self, meta):
        self.meta = meta.reset_index(drop=True)
    def __len__(self):
        return len(self.meta)
    def __getitem__(self, i):
        row = self.meta.iloc[i]
        arr = np.load(row["slices_path"]).astype(np.float32)
        return torch.from_numpy(arr), row["label"], row["subject_id"]


class VolumeDataset(Dataset):
    """(1, D, H, W) volumetric z-map for 3D models."""
    def __init__(self, meta):
        self.meta = meta.reset_index(drop=True)
    def __len__(self):
        return len(self.meta)
    def __getitem__(self, i):
        row = self.meta.iloc[i]
        arr = np.load(row["vol_path"]).astype(np.float32)
        return torch.from_numpy(arr).unsqueeze(0), row["label"], row["subject_id"]


class TimeseriesDataset(Dataset):
    """
    (T, N_parcels) parcellated BOLD timeseries.
    Used by BrainLM and fm_mae — the CORRECT input format these models
    were pretrained on.
    """
    def __init__(self, meta, t_max: int = 120, n_parcels: int = 48):
        self.meta      = meta.reset_index(drop=True)
        self.t_max     = t_max
        self.n_parcels = n_parcels

    def __len__(self):
        return len(self.meta)

    def __getitem__(self, i):
        row = self.meta.iloc[i]

        if "timeseries_path" in row and pd.notna(row.get("timeseries_path")) and                 Path(str(row["timeseries_path"])).exists():
            ts = np.load(str(row["timeseries_path"])).astype(np.float32)
        else:
            # fallback: replicate parcel vector across time
            pv = np.load(row["parcel_path"]).astype(np.float32)
            ts = np.tile(pv, (self.t_max, 1))

        # ensure shape (T, N)
        if ts.ndim == 1:
            ts = np.tile(ts, (self.t_max, 1))
        T, N = ts.shape
        if T < self.t_max:
            pad = np.zeros((self.t_max - T, N), dtype=np.float32)
            ts  = np.vstack([ts, pad])
        else:
            ts  = ts[:self.t_max]
        if N != self.n_parcels:
            out = np.zeros((self.t_max, self.n_parcels), dtype=np.float32)
            k   = min(N, self.n_parcels)
            out[:, :k] = ts[:, :k]
            ts  = out

        return torch.from_numpy(ts), row["label"], row["subject_id"]


class FunctionalConnectivityDataset(Dataset):
    """
    Computes Pearson FC matrix from timeseries: (N_parcels, N_parcels).
    Used by GCN-FC.
    """
    def __init__(self, meta, t_max: int = 120, n_parcels: int = 48):
        self.meta      = meta.reset_index(drop=True)
        self.t_max     = t_max
        self.n_parcels = n_parcels

    def __len__(self):
        return len(self.meta)

    def __getitem__(self, i):
        row = self.meta.iloc[i]
        N   = self.n_parcels

        if "timeseries_path" in row and pd.notna(row.get("timeseries_path")) and                 Path(str(row["timeseries_path"])).exists():
            ts = np.load(str(row["timeseries_path"])).astype(np.float32)
        else:
            pv = np.load(row["parcel_path"]).astype(np.float32)
            ts = np.tile(pv, (self.t_max, 1))

        ts = ts[:self.t_max] if ts.shape[0] >= self.t_max else              np.vstack([ts, np.zeros((self.t_max - ts.shape[0], N))])

        # Pearson correlation matrix (N, N)
        # de-mean per parcel
        ts  = ts - ts.mean(axis=0, keepdims=True)
        std = np.std(ts, axis=0, keepdims=True).clip(min=1e-6)
        ts  = ts / std
        fc  = (ts.T @ ts) / ts.shape[0]                     # (N, N)
        np.fill_diagonal(fc, 0.0)                            # zero diagonal

        return torch.from_numpy(fc.astype(np.float32)), row["label"], row["subject_id"]


def make_dataset(model_name: str, meta: pd.DataFrame, cfg: dict) -> Dataset:
    t_max     = int(cfg.get("timeseries", {}).get("t_max", 120))
    n_parcels = int(cfg["preprocessing"]["n_parcels"])
    itype     = INPUT_TYPE[model_name]

    if itype == "slice":       return SliceDataset(meta)
    if itype == "volume":      return VolumeDataset(meta)
    if itype == "timeseries":  return TimeseriesDataset(meta, t_max, n_parcels)
    if itype == "graph":       return FunctionalConnectivityDataset(meta, t_max, n_parcels)
    raise ValueError(f"Unknown input type: {itype}")


# ── extraction ────────────────────────────────────────────────────────────────

def extract_for_model(model_name: str, extractor: torch.nn.Module,
                      meta: pd.DataFrame, feat_root: str,
                      cfg: dict, device: str) -> None:
    out_dir = Path(feat_root) / model_name
    out_dir.mkdir(parents=True, exist_ok=True)

    batch_size  = cfg["extraction"].get("batch_size", 4)
    num_workers = min(cfg["extraction"].get("num_workers", 2), 2)

    dataset = make_dataset(model_name, meta, cfg)
    loader  = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                         num_workers=num_workers,
                         pin_memory=(device == "cuda"))

    extractor.eval()
    all_vecs, all_labels, all_sids = [], [], []

    with torch.no_grad():
        for tensors, labels, sids in tqdm(
                loader, desc=f"  {model_name:<12s}", unit="batch",
                ncols=85, leave=False, colour="cyan"):
            tensors = tensors.to(device, non_blocking=True)
            try:
                feats = extractor(tensors).cpu().numpy()
            except Exception as e:
                tqdm.write(f"  [ERR] {model_name} forward: {e}")
                feats = np.zeros((tensors.size(0), 1), dtype=np.float32)

            all_vecs.append(feats)
            all_labels.extend(labels.numpy().tolist())
            all_sids.extend(list(sids))

    all_vecs = np.concatenate(all_vecs, axis=0)

    for i, (sid, lbl) in enumerate(zip(all_sids, all_labels)):
        np.save(out_dir / f"{sid}.npy",
                {"subject_id": sid, "label": int(lbl),
                 "feature_vector": all_vecs[i]})

    np.save(out_dir / "_all_features.npy", all_vecs)
    np.save(out_dir / "_all_labels.npy",
            np.array(all_labels, dtype=np.int64))
    np.save(out_dir / "_all_subjects.npy", np.array(all_sids))

    print(f"  ✓ {model_name:<12s}  {len(all_sids)} subjects  "
          f"dim={all_vecs.shape[1]}  → {out_dir}")


# ── main ──────────────────────────────────────────────────────────────────────

def extract_all(cfg: dict, models_to_run: List[str]) -> None:
    device = cfg["extraction"].get("device", "cpu")
    if device == "cuda" and not torch.cuda.is_available():
        print("  [WARN] CUDA not available — using CPU")
        device = "cpu"
    print(f"  Device: {device}")

    meta_path = Path(cfg["data"]["metadata_dir"]) / "metadata.csv"
    if not meta_path.exists():
        raise FileNotFoundError(
            f"metadata.csv not found at {meta_path}\n"
            "Run preprocessing first.")
    meta = pd.read_csv(meta_path)
    print(f"  Subjects: {len(meta)}  "
          f"(Healthy: {(meta['label']==0).sum()}, "
          f"Epilepsy: {(meta['label']==1).sum()})")

    # check timeseries availability
    ts_col_ok = ("timeseries_path" in meta.columns and
                 meta["timeseries_path"].notna().any())
    if not ts_col_ok:
        ts_models = [m for m in models_to_run
                     if INPUT_TYPE.get(m) in ("timeseries", "graph")]
        if ts_models:
            print(f"  [WARN] timeseries_path missing from metadata.csv.")
            print(f"         BrainLM/fm_mae/gcn_fc will fall back to parcel tile.")
            print(f"         Re-run preprocessing with --overwrite to extract timeseries.")

    feat_root = cfg["data"]["features_base"]

    for name in models_to_run:
        print(f"\n{'─'*65}")
        print(f"  Model: {name.upper()}  [{INPUT_TYPE.get(name, '?')}]")
        print(f"{'─'*65}")
        try:
            extractor = get_extractor(name, cfg, device=device)
            extract_for_model(name, extractor, meta, feat_root, cfg, device)
            del extractor
            if device == "cuda":
                torch.cuda.empty_cache()
        except Exception as e:
            print(f"  [ERR] {name}: {e}")
            import traceback; traceback.print_exc()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--models", default="all",
                        help="Comma-separated or 'all'")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    if args.models.strip().lower() == "all":
        models_to_run = MODEL_NAMES
    else:
        models_to_run = [m.strip() for m in args.models.split(",")]
        bad = [m for m in models_to_run if m not in MODEL_NAMES]
        if bad:
            raise ValueError(f"Unknown models: {bad}. Valid: {MODEL_NAMES}")

    print("\n" + "═"*65)
    print("  Feature Extraction")
    print(f"  Models: {models_to_run}")
    print("═"*65)
    extract_all(cfg, models_to_run)
    print("\n  Extraction complete")
