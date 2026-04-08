#!/usr/bin/env python3
"""
download_models.py
==================
Verifies all pretrained models are present and downloads any that are missing.

All 11 model directories should already exist under models/ if you cloned the
repo. This script only downloads what's missing.

Required pip packages:
    pip install open-clip-torch     # for BiomedCLIP
    pip install monai               # for SwinUNETR

Run:
    python download_models.py
"""

import os, sys, urllib.request
from pathlib import Path

import torch
import torchvision.models as tv_models
import torchvision.models.video as tv_video

BASE = Path("models")

def check(name, path, required_files):
    p = BASE / path
    missing = [f for f in required_files if not (p / f).exists() and not any(p.glob(f))]
    status  = "✓" if not missing else "✗"
    print(f"  {status}  {name:<45s}  {'OK' if not missing else 'MISSING: ' + str(missing)}")
    return not missing

def download(url, dest):
    dest = Path(dest)
    if dest.exists():
        print(f"       [skip] {dest.name}")
        return
    print(f"       Downloading {dest.name} …")
    urllib.request.urlretrieve(url, str(dest),
        reporthook=lambda b, bs, ts: print(
            f"       {b*bs/1024/1024:.1f}/{ts/1024/1024:.1f} MB", end="\r"))
    print()

print("\n" + "="*65)
print("  Model inventory check")
print("="*65)

all_ok = True

# fMRI domain
all_ok &= check("brainlm",  "brainlm",  ["pytorch_model.bin", "config.json"])
all_ok &= check("fm_mae",   "fm_mae",   ["model.safetensors", "config.json"])

# 2D slice
all_ok &= check("ResNet50", "ResNet50", ["resnet50.pth"])
all_ok &= check("ViT",      "ViT",      ["model.safetensors"])
all_ok &= check("Swin",     "Swin",     ["model.safetensors"])
all_ok &= check("ConvNeXt", "ConvNeXt", ["model.safetensors"])
all_ok &= check("DenseNet121","DenseNet121",["densenet121.pth"])
all_ok &= check("BiomedCLIP","BiomedCLIP-PubMedBERT_256-vit_base_patch16_224",
                ["open_clip_pytorch_model.bin"])

# 3D volume
all_ok &= check("ResNet3D",  "ResNet3D",  ["resnet3d.pth"])
all_ok &= check("SwinUNETR", "SwinUNETR", ["swinunetr_ssl.pt"])

# Graph
all_ok &= check("Graphormer","clefourrier-graphormer-base-pcqm4mv1",
                ["pytorch_model.bin", "config.json"])

print()
if all_ok:
    print("  All models present — no downloads needed.")
else:
    print("  Downloading missing models …")
    print()

    # ResNet50
    if not (BASE/"ResNet50/resnet50.pth").exists():
        print("  ResNet50:")
        (BASE/"ResNet50").mkdir(exist_ok=True)
        net = tv_models.resnet50(weights="IMAGENET1K_V1")
        torch.save(net.state_dict(), BASE/"ResNet50/resnet50.pth")
        print("       Saved")

    # ViT
    if not (BASE/"ViT/model.safetensors").exists():
        print("  ViT:")
        from transformers import ViTModel
        ViTModel.from_pretrained("google/vit-base-patch16-224").save_pretrained(str(BASE/"ViT"))
        print("       Saved")

    # Swin
    if not (BASE/"Swin/model.safetensors").exists():
        print("  Swin:")
        from transformers import SwinModel
        SwinModel.from_pretrained("microsoft/swin-base-patch4-window7-224").save_pretrained(str(BASE/"Swin"))
        print("       Saved")

    # ConvNeXt
    if not (BASE/"ConvNeXt/model.safetensors").exists():
        print("  ConvNeXt:")
        from transformers import ConvNextModel
        ConvNextModel.from_pretrained("facebook/convnext-base-224-22k-1k").save_pretrained(str(BASE/"ConvNeXt"))
        print("       Saved")

    # DenseNet121
    if not (BASE/"DenseNet121/densenet121.pth").exists():
        print("  DenseNet121:")
        (BASE/"DenseNet121").mkdir(exist_ok=True)
        net = tv_models.densenet121(weights="IMAGENET1K_V1")
        torch.save(net.state_dict(), BASE/"DenseNet121/densenet121.pth")
        print("       Saved")

    # BiomedCLIP
    if not (BASE/"BiomedCLIP-PubMedBERT_256-vit_base_patch16_224/open_clip_pytorch_model.bin").exists():
        print("  BiomedCLIP:")
        d = BASE/"BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
        d.mkdir(exist_ok=True)
        try:
            from huggingface_hub import snapshot_download
            snapshot_download(
                "microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224",
                local_dir=str(d))
            print("       Saved")
        except Exception as e:
            print(f"       FAILED: {e}")
            print("       Manual: pip install huggingface_hub && "
                  "huggingface-cli download microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224")

    # ResNet3D
    if not (BASE/"ResNet3D/resnet3d.pth").exists():
        print("  ResNet3D:")
        (BASE/"ResNet3D").mkdir(exist_ok=True)
        net = tv_video.r3d_18(weights="KINETICS400_V1")
        torch.save(net.state_dict(), BASE/"ResNet3D/resnet3d.pth")
        print("       Saved")

    # SwinUNETR
    if not (BASE/"SwinUNETR/swinunetr_ssl.pt").exists():
        print("  SwinUNETR:")
        (BASE/"SwinUNETR").mkdir(exist_ok=True)
        download(
            "https://github.com/Project-MONAI/MONAI-extra-test-data/releases/"
            "download/0.8.1/model_swinvit.pt",
            BASE/"SwinUNETR/swinunetr_ssl.pt")

    # Graphormer
    if not (BASE/"clefourrier-graphormer-base-pcqm4mv1/pytorch_model.bin").exists():
        print("  Graphormer:")
        d = BASE/"clefourrier-graphormer-base-pcqm4mv1"
        d.mkdir(exist_ok=True)
        try:
            from huggingface_hub import snapshot_download
            snapshot_download("clefourrier/graphormer-base-pcqm4mv1", local_dir=str(d))
            print("       Saved")
        except Exception as e:
            print(f"       FAILED: {e}")

print()
print("="*65)
print("  Required packages:")
print("    pip install open-clip-torch   # for BiomedCLIP")
print("    pip install monai             # for SwinUNETR")
print("="*65)
