#!/usr/bin/env python3
"""
main.py — PANDA fMRI Latent Representation Evaluation
======================================================
Orchestrates the full pipeline end-to-end.

Stages:
  0. setup     — create output directories
  1. preprocess — preprocess_fmri.py
  2. extract   — extract_features.py
  3. train     — train_classifier.py
  4. evaluate  — evaluate_models.py

Usage:
    # Full pipeline, all models
    python main.py

    # Specific stages / models
    python main.py --stages preprocess,extract,train,evaluate
    python main.py --models resnet50,vit --stages extract,train,evaluate
    python main.py --config config.yaml --stages evaluate

    # Dry-run (print steps without executing)
    python main.py --dry-run
"""

import argparse
import sys
import time
from pathlib import Path

import torch
import yaml

STAGES     = ["setup", "preprocess", "probe", "extract", "train", "evaluate"]
from scripts.load_models import MODEL_NAMES as ALL_MODELS

STAGE_BANNER = {
    "setup":      "Directory Setup",
    "preprocess": "fMRI Preprocessing",
    "probe":      "Model Probe (load + forward-pass check)",
    "extract":    "Feature Extraction",
    "train":      "Classifier Training",
    "evaluate":   "Model Evaluation",
}


# ── stage implementations ─────────────────────────────────────────────────────

def stage_setup(cfg: dict, **_) -> None:
    dirs = [
        cfg["data"]["processed_dir"],
        cfg["data"]["metadata_dir"],
        cfg["data"]["features_base"],
        cfg["results"]["metrics_dir"],
        cfg["results"]["plots_dir"],
        cfg["results"]["tables_dir"],
        cfg["results"].get("logs_dir", "experiments/logs"),
        "experiments/classifiers",
    ]
    # feature sub-dirs
    dirs += [f"{cfg['data']['features_base']}/{m}" for m in ALL_MODELS]

    for d in dirs:
        Path(d).mkdir(parents=True, exist_ok=True)
    print(f"  ✓ {len(dirs)} directories verified / created")


def stage_probe(cfg: dict, models: list, **_) -> None:
    """Load each model, run a 2-sample dummy forward-pass, check output shape."""
    import time
    from scripts.load_models import get_extractor, MODEL_NAMES, INPUT_TYPE

    if not models:
        models = MODEL_NAMES

    device = cfg.get("extraction", {}).get("device", "cpu")
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"

    n_p = cfg["preprocessing"]["n_parcels"]
    D   = cfg["preprocessing"]["target_shape"][0]
    S   = cfg["preprocessing"]["slice_size"]
    T   = cfg.get("timeseries", {}).get("t_max", 120)

    dummy = {
        "timeseries": torch.zeros(2, T, n_p, device=device),
        "slice":      torch.zeros(2, 3, S, S, device=device),
        "volume":     torch.zeros(2, 1, D, D, D, device=device),
        "graph":      torch.zeros(2, n_p, n_p, device=device),
    }

    print(f"\n  Probing {len(models)} model(s) on device={device} …\n")
    print(f"  {'Model':<16s} {'Input type':<12s} {'Feature dim':>12s}  {'Status'}")
    print(f"  {'─'*16} {'─'*12} {'─'*12}  {'─'*20}")

    t0      = time.time()
    all_ok  = True

    for name in models:
        try:
            m    = get_extractor(name, cfg, device=device)
            itype = INPUT_TYPE.get(name, "slice")
            inp  = dummy[itype]
            with torch.no_grad():
                out = m(inp)
            dim  = out.shape[-1]
            print(f"  {name:<16s} {itype:<12s} {dim:>12d}  ✓  OK")
            del m
            if device == "cuda":
                torch.cuda.empty_cache()
        except Exception as e:
            print(f"  {name:<16s} {'?':<12s} {'?':>12s}  ✗  FAIL: {e}")
            all_ok = False

    elapsed = time.time() - t0
    if not all_ok:
        raise RuntimeError(
            "One or more models failed the probe.  "
            "Fix errors above before running extraction.")
    print("  ✓ All models passed probe — safe to proceed with extraction.")


def stage_preprocess(cfg: dict, overwrite: bool = False, **_) -> None:
    from scripts.preprocess_fmri import preprocess
    preprocess(cfg, overwrite=overwrite)


def stage_extract(cfg: dict, models: list, **_) -> None:
    from scripts.extract_features import extract_all
    extract_all(cfg, models)


def stage_train(cfg: dict, models: list, **_) -> None:
    from scripts.train_classifier import train_all
    train_all(cfg, models)


def stage_evaluate(cfg: dict, **_) -> None:
    from scripts.evaluate_models import evaluate
    evaluate(cfg)


STAGE_FNS = {
    "setup":      stage_setup,
    "preprocess": stage_preprocess,
    "probe":      stage_probe,
    "extract":    stage_extract,
    "train":      stage_train,
    "evaluate":   stage_evaluate,
}


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="PANDA fMRI — Latent Representation Evaluation",
        formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--config",  default="config.yaml",
                        help="Path to config.yaml")
    parser.add_argument("--stages",  default="setup,preprocess,probe,extract,train,evaluate",
                        help="Comma-separated list of stages to run\n"
                             f"  Options: {', '.join(STAGES)}")
    parser.add_argument("--models",  default="all",
                        help="Comma-separated list of models to process\n"
                             f"  Options: all, {', '.join(ALL_MODELS)}")
    parser.add_argument("--overwrite", action="store_true",
                        help="Recompute zmaps even if already cached on disk")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print pipeline plan without executing")
    args = parser.parse_args()

    # ── load config ───────────────────────────────────────────────────────────
    cfg_path = Path(args.config)
    if not cfg_path.exists():
        sys.exit(f"Config not found: {cfg_path}")
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)

    # ── resolve stages ────────────────────────────────────────────────────────
    requested = [s.strip() for s in args.stages.split(",")]
    invalid_s = [s for s in requested if s not in STAGES]
    if invalid_s:
        sys.exit(f"Unknown stage(s): {invalid_s}\nValid: {STAGES}")

    # ── resolve models ────────────────────────────────────────────────────────
    if args.models.strip().lower() == "all":
        models = ALL_MODELS
    else:
        models = [m.strip() for m in args.models.split(",")]
        invalid_m = [m for m in models if m not in ALL_MODELS]
        if invalid_m:
            sys.exit(f"Unknown model(s): {invalid_m}\nValid: {ALL_MODELS}")

    # ── banner ────────────────────────────────────────────────────────────────
    print("\n" + "═"*70)
    print("  PANDA fMRI — Latent Representation Evaluation Pipeline")
    print("═"*70)
    print(f"  Config  : {cfg_path.resolve()}")
    print(f"  Stages  : {requested}")
    print(f"  Models  : {models}")
    print(f"  Dry-run : {args.dry_run}")
    print("═"*70)

    if args.dry_run:
        print("\n  [DRY RUN] Would execute:")
        for s in requested:
            print(f"    • {STAGE_BANNER[s]}")
            if s in ("extract", "train"):
                for m in models:
                    print(f"        └─ {m}")
        print()
        return

    # ── run stages ────────────────────────────────────────────────────────────
    pipeline_start = time.time()
    failed_stages  = []

    for stage in requested:
        print(f"\n{'─'*70}")
        print(f"  ► {STAGE_BANNER[stage].upper()}")
        print(f"{'─'*70}")
        t0 = time.time()
        try:
            STAGE_FNS[stage](cfg, models=models, overwrite=args.overwrite)
            elapsed = time.time() - t0
            print(f"\n  ✓ {STAGE_BANNER[stage]} complete  ({elapsed:.1f}s)")
        except Exception as e:
            elapsed = time.time() - t0
            print(f"\n  ✗ {STAGE_BANNER[stage]} FAILED ({elapsed:.1f}s): {e}")
            import traceback; traceback.print_exc()
            failed_stages.append(stage)
            # ask if we should continue
            try:
                resp = input("  Continue with remaining stages? [y/N] ").strip().lower()
            except (KeyboardInterrupt, EOFError):
                resp = "n"
            if resp != "y":
                break

    # ── final summary ─────────────────────────────────────────────────────────
    total_time = time.time() - pipeline_start
    print("\n" + "═"*70)
    if not failed_stages:
        print(f"  ✓ Pipeline complete  (total: {total_time:.1f}s)")
    else:
        print(f"  ⚠ Pipeline finished with errors in: {failed_stages}")
        print(f"    Total elapsed: {total_time:.1f}s")

    # ── print output file tree ────────────────────────────────────────────────
    print("\n  Output files:")
    for root in ["results", "features", "data/metadata", "experiments"]:
        rp = Path(root)
        if rp.exists():
            for p in sorted(rp.rglob("*"))[:30]:
                if p.is_file():
                    size = p.stat().st_size / 1024
                    print(f"    {str(p):<55s} {size:8.1f} KB")
    print("═"*70 + "\n")


if __name__ == "__main__":
    main()
