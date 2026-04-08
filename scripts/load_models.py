#!/usr/bin/env python3
"""
scripts/load_models.py
======================
Feature extractor wrappers for all 12 pretrained models.

UNIFIED INPUT
─────────────
Every model now accepts the same input:
    (B, 1, D, H, W)  — z-map volume (float32, values in [0,1])

Internal conversions happen inside each forward():
    • 2-D slice models  (resnet50, vit, swin, convnext, densenet, biomedclip)
          _vol_to_slice()       → (B, 3, 224, 224)  middle axial slice
    • Timeseries models (brainlm, fm_mae)
          _vol_to_timeseries()  → (B, t_max, n_parcels)  depth-as-time
    • Graph models      (graphormer, gin_ogb)
          _vol_to_fc()          → (B, N, N) Pearson FC from depth slices
    • 3-D volume models (resnet3d, swinunetr)
          pass-through (no conversion)

Model          Feature dim   Internal conversion
────────────────────────────────────────────────────────────────────────
brainlm        768           vol → timeseries → transformer
fm_mae         768           vol → timeseries → transformer
resnet50       2048          vol → middle-slice → ResNet50
vit            768           vol → middle-slice → ViT-B/16
swin           1024          vol → middle-slice → Swin-B
convnext       1024          vol → middle-slice → ConvNeXt-B
densenet       1024          vol → middle-slice → DenseNet-121
biomedclip     512           vol → middle-slice → BiomedCLIP ViT-B/16
resnet3d       512           vol (pass-through)  → r3d_18
swinunetr      768           vol (pass-through)  → SwinUNETR encoder
graphormer     768           vol → FC matrix     → Graphormer / GCN fallback
gin_ogb        300           vol → FC matrix     → GIN-OGB (pretrained)

Run to probe all embedding dims:
    python scripts/load_models.py --config config.yaml
"""

import json
import warnings
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

warnings.filterwarnings("ignore")

MODEL_NAMES = [
    "brainlm", "fm_mae",
    "resnet50", "vit", "swin", "convnext", "densenet", "biomedclip",
    "resnet3d", "swinunetr",
    "graphormer", "gin_ogb",   # gin_ogb replaces gcn_fc (no pretrained GCN exists)
]

# ─────────────────────────────────────────────────────────────────────────────
#  INPUT TYPE — ALL MODELS USE VOLUME
# ─────────────────────────────────────────────────────────────────────────────
INPUT_TYPE = {name: "volume" for name in MODEL_NAMES}


# ══════════════════════════════════════════════════════════════════════════════
#  VOLUME CONVERSION HELPERS
#  Called at the top of each forward() when x is 5-D.
# ══════════════════════════════════════════════════════════════════════════════

def _vol_to_slice(x: torch.Tensor, size: int = 224) -> torch.Tensor:
    """
    (B, 1, D, H, W) → (B, 3, size, size)
    Takes the middle axial slice (depth-midpoint), replicates to 3 channels,
    and bilinearly resizes to (size × size).
    """
    d   = x.shape[2]
    slc = x[:, :, d // 2, :, :]                          # (B, 1, H, W)
    slc = slc.repeat(1, 3, 1, 1)                          # (B, 3, H, W)
    slc = F.interpolate(slc, (size, size),
                        mode="bilinear", align_corners=False)
    return slc                                             # (B, 3, size, size)


def _vol_to_timeseries(x: torch.Tensor,
                       t_max: int,
                       n_parcels: int) -> torch.Tensor:
    """
    (B, 1, D, H, W) → (B, t_max, n_parcels)
    Treats the depth axis as the time axis.
    Each depth slice is spatially average-pooled to n_parcels pseudo-ROIs
    via adaptive 1-D pooling across the flattened H×W spatial dimension.
    Pads or truncates along T to reach t_max.
    """
    B, _, D, H, W = x.shape
    t = x.squeeze(1).reshape(B, D, H * W)               # (B, D, H*W)
    t = F.adaptive_avg_pool1d(t, n_parcels)              # (B, D, n_parcels)
    if D < t_max:
        t = F.pad(t, (0, 0, 0, t_max - D))              # pad time axis
    else:
        t = t[:, :t_max, :]
    return t                                             # (B, t_max, n_parcels)


def _vol_to_fc(x: torch.Tensor, n_parcels: int) -> torch.Tensor:
    """
    (B, 1, D, H, W) → (B, n_parcels, n_parcels)
    Treats depth slices as a pseudo-timeseries (same as _vol_to_timeseries),
    then computes a Pearson correlation FC matrix across parcels.
    Diagonal is zeroed as per standard FC convention.
    """
    B, _, D, H, W = x.shape
    t = x.squeeze(1).reshape(B, D, H * W)               # (B, D, H*W)
    t = F.adaptive_avg_pool1d(t, n_parcels)              # (B, D, n_parcels)
    t = t - t.mean(1, keepdim=True)
    std = t.std(1, keepdim=True).clamp(min=1e-6)
    t   = t / std
    fc  = torch.bmm(t.transpose(1, 2), t) / D           # (B, N, N)
    fc.diagonal(dim1=1, dim2=2).zero_()
    return fc                                            # (B, n_parcels, n_parcels)


# ══════════════════════════════════════════════════════════════════════════════
#  UTIL: temporal projection shared by BrainLM & fm_mae
# ══════════════════════════════════════════════════════════════════════════════

class TemporalParcelProjector(nn.Module):
    """(B, T, N_parcels) → (B, T, hidden_size)"""
    def __init__(self, n_parcels: int, hidden_size: int, max_len: int = 256):
        super().__init__()
        self.proj    = nn.Linear(n_parcels, hidden_size)
        self.pos_emb = nn.Embedding(max_len, hidden_size)
        nn.init.trunc_normal_(self.proj.weight, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        h   = self.proj(x)
        pos = torch.arange(T, device=x.device).unsqueeze(0).expand(B, -1)
        return h + self.pos_emb(pos)


# ══════════════════════════════════════════════════════════════════════════════
#  1. BrainLM
# ══════════════════════════════════════════════════════════════════════════════

class BrainLMExtractor(nn.Module):
    """Input: (B, 1, D, H, W) z-map volume  →  (B, 768)"""

    T_MAX = 120

    def __init__(self, model_dir: str, device: str = "cpu"):
        super().__init__()
        self.device   = device
        model_dir     = Path(model_dir)

        cfg_path = model_dir / "config.json"
        if not cfg_path.exists():
            raise FileNotFoundError(f"BrainLM config.json missing: {cfg_path}")
        with open(cfg_path) as f:
            cfg = json.load(f)

        self.hidden_size  = cfg.get("hidden_size", 768)
        self.num_heads    = cfg.get("num_attention_heads", 12)
        intermediate_size = cfg.get("intermediate_size", 3072)
        self.n_parcels    = cfg.get("n_parcels", cfg.get("num_parcels", 48))

        self.temporal_proj = TemporalParcelProjector(
            n_parcels=self.n_parcels,
            hidden_size=self.hidden_size,
            max_len=self.T_MAX + 1)

        self._hf_encoder = None
        try:
            from transformers import AutoModel
            self._hf_encoder = AutoModel.from_pretrained(
                str(model_dir), local_files_only=True,
                ignore_mismatched_sizes=True)
            self._hf_encoder.eval()
            self._mode = "hf"
            print(f"    [BrainLM] HF encoder loaded  hidden_size={self.hidden_size}")
        except Exception as e:
            print(f"    [BrainLM] HF load failed ({e}) — custom encoder")
            self._mode = "custom"

        enc_layer = nn.TransformerEncoderLayer(
            d_model=self.hidden_size, nhead=self.num_heads,
            dim_feedforward=intermediate_size, dropout=0.1,
            batch_first=True, norm_first=True)
        self._custom_encoder = nn.TransformerEncoder(enc_layer, num_layers=6)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # ── unified volume input ──────────────────────────────────────────
        if x.dim() == 5:                                 # (B,1,D,H,W)
            x = _vol_to_timeseries(x, self.T_MAX, self.n_parcels)
        elif x.dim() == 2:                               # (B,N) static
            x = x.unsqueeze(1)
        # x: (B, T, N_parcels)
        B, T, N = x.shape
        if T > self.T_MAX:
            x = x[:, :self.T_MAX, :]

        h = self.temporal_proj(x)                        # (B, T, H)

        if self._mode == "hf" and self._hf_encoder is not None:
            try:
                out = self._hf_encoder(inputs_embeds=h)
                return out.last_hidden_state.mean(dim=1)
            except Exception:
                pass

        return self._custom_encoder(h).mean(dim=1)       # (B, H)


# ══════════════════════════════════════════════════════════════════════════════
#  2. fm_mae
# ══════════════════════════════════════════════════════════════════════════════

class FmMAEExtractor(nn.Module):
    """Input: (B, 1, D, H, W) z-map volume  →  (B, 768)"""

    T_MAX = 120

    def __init__(self, model_dir: str, device: str = "cpu"):
        super().__init__()
        self.device      = device
        model_dir        = Path(model_dir)
        self.hidden_size = 768
        self.n_parcels   = 48

        cfg_path = model_dir / "config.json"
        if cfg_path.exists():
            with open(cfg_path) as f:
                cfg_data = json.load(f)
            self.hidden_size = cfg_data.get("hidden_size",
                               cfg_data.get("embed_dim", 768))

        self.temporal_proj = TemporalParcelProjector(
            n_parcels=self.n_parcels,
            hidden_size=self.hidden_size,
            max_len=self.T_MAX + 1)

        self._hf_encoder = None
        try:
            from transformers import AutoModel, ViTModel
            try:
                self._hf_encoder = AutoModel.from_pretrained(
                    str(model_dir), local_files_only=True,
                    ignore_mismatched_sizes=True)
            except Exception:
                self._hf_encoder = ViTModel.from_pretrained(
                    str(model_dir), local_files_only=True,
                    ignore_mismatched_sizes=True)
            self._hf_encoder.eval()
            if hasattr(self._hf_encoder, "config"):
                self.hidden_size = getattr(self._hf_encoder.config,
                                           "hidden_size", self.hidden_size)
            self._mode = "hf"
            print(f"    [fm_mae] HF encoder loaded  hidden_size={self.hidden_size}")
        except Exception as e:
            print(f"    [fm_mae] HF load failed ({e}) — custom encoder")
            self._mode = "custom"

        enc_layer = nn.TransformerEncoderLayer(
            d_model=self.hidden_size, nhead=12,
            dim_feedforward=3072, dropout=0.1,
            batch_first=True, norm_first=True)
        self._custom_encoder = nn.TransformerEncoder(enc_layer, num_layers=6)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # ── unified volume input ──────────────────────────────────────────
        if x.dim() == 5:                                 # (B,1,D,H,W)
            x = _vol_to_timeseries(x, self.T_MAX, self.n_parcels)
        elif x.dim() == 2:
            x = x.unsqueeze(1)
        B, T, N = x.shape
        if T > self.T_MAX:
            x = x[:, :self.T_MAX, :]

        h = self.temporal_proj(x)

        if self._mode == "hf" and self._hf_encoder is not None:
            try:
                out = self._hf_encoder(inputs_embeds=h)
                return out.last_hidden_state.mean(dim=1)
            except Exception:
                pass

        return self._custom_encoder(h).mean(dim=1)


# ══════════════════════════════════════════════════════════════════════════════
#  3. ResNet-50
# ══════════════════════════════════════════════════════════════════════════════

class ResNet50Extractor(nn.Module):
    """Input: (B, 1, D, H, W) z-map volume  →  (B, 2048)"""

    def __init__(self, weights_path: str, device: str = "cpu"):
        super().__init__()
        import torchvision.models as tvm
        self.net = tvm.resnet50(weights=None)
        p = Path(weights_path)
        if p.exists():
            state = torch.load(str(p), map_location="cpu", weights_only=False)
            if isinstance(state, dict) and "fc.weight" not in state:
                for k in ("state_dict", "model", "model_state_dict"):
                    if k in state:
                        state = state[k]; break
            missing, unexp = self.net.load_state_dict(state, strict=False)
            print(f"    [ResNet50] Loaded from {p.name}  "
                  f"(missing={len(missing)}, unexpected={len(unexp)})")
        else:
            print(f"    [ResNet50] {p} not found — random init")
        self.net.fc  = nn.Identity()
        self.net.eval()
        self.out_dim = 2048

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # ── unified volume input ──────────────────────────────────────────
        if x.dim() == 5:
            x = _vol_to_slice(x, size=224)               # (B,3,224,224)
        return self.net(x * 2.0 - 1.0)


# ══════════════════════════════════════════════════════════════════════════════
#  4. ViT-Base/16
# ══════════════════════════════════════════════════════════════════════════════

class ViTExtractor(nn.Module):
    """Input: (B, 1, D, H, W) z-map volume  →  (B, 768)  CLS token"""

    def __init__(self, model_dir: str, device: str = "cpu"):
        super().__init__()
        from transformers import ViTModel
        self.model = ViTModel.from_pretrained(
            str(model_dir), local_files_only=True,
            ignore_mismatched_sizes=True)
        self.model.eval()
        self.out_dim = self.model.config.hidden_size
        print(f"    [ViT] Loaded  hidden_size={self.out_dim}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 5:
            x = _vol_to_slice(x, size=224)
        out = self.model(pixel_values=x * 2.0 - 1.0)
        return out.last_hidden_state[:, 0, :]


# ══════════════════════════════════════════════════════════════════════════════
#  5. Swin-Base
# ══════════════════════════════════════════════════════════════════════════════

class SwinExtractor(nn.Module):
    """Input: (B, 1, D, H, W) z-map volume  →  (B, 1024)"""

    def __init__(self, model_dir: str, device: str = "cpu"):
        super().__init__()
        from transformers import SwinModel
        self.model = SwinModel.from_pretrained(
            str(model_dir), local_files_only=True,
            ignore_mismatched_sizes=True)
        self.model.eval()
        self.out_dim = self.model.config.hidden_size
        print(f"    [Swin] Loaded  hidden_size={self.out_dim}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 5:
            x = _vol_to_slice(x, size=224)
        out = self.model(pixel_values=x * 2.0 - 1.0)
        if out.pooler_output is not None:
            return out.pooler_output
        return out.last_hidden_state.mean(dim=1)


# ══════════════════════════════════════════════════════════════════════════════
#  6. ConvNeXt-Base
# ══════════════════════════════════════════════════════════════════════════════

class ConvNeXtExtractor(nn.Module):
    """Input: (B, 1, D, H, W) z-map volume  →  (B, 1024)"""

    def __init__(self, model_dir: str, device: str = "cpu"):
        super().__init__()
        from transformers import ConvNextModel
        self.model = ConvNextModel.from_pretrained(
            str(model_dir), local_files_only=True,
            ignore_mismatched_sizes=True)
        self.model.eval()
        self.out_dim = self.model.config.hidden_sizes[-1]
        print(f"    [ConvNeXt] Loaded  out_dim={self.out_dim}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 5:
            x = _vol_to_slice(x, size=224)
        out = self.model(pixel_values=x * 2.0 - 1.0)
        if hasattr(out, "pooler_output") and out.pooler_output is not None:
            return out.pooler_output.flatten(1)
        return out.last_hidden_state.mean(dim=[-1, -2])


# ══════════════════════════════════════════════════════════════════════════════
#  7. DenseNet-121
# ══════════════════════════════════════════════════════════════════════════════

class DenseNet121Extractor(nn.Module):
    """Input: (B, 1, D, H, W) z-map volume  →  (B, 1024)"""

    def __init__(self, weights_path: str, device: str = "cpu"):
        super().__init__()
        import torchvision.models as tvm
        self.net = tvm.densenet121(weights=None)
        p = Path(weights_path)
        if p.exists():
            state = torch.load(str(p), map_location="cpu", weights_only=False)
            if isinstance(state, dict) and "classifier.weight" not in state:
                for k in ("state_dict", "model"):
                    if k in state:
                        state = state[k]; break
            self.net.load_state_dict(state, strict=False)
            print(f"    [DenseNet121] Loaded from {p.name}")
        else:
            print(f"    [DenseNet121] {p} not found — random init")
        self.net.classifier = nn.Identity()
        self.net.eval()
        self.out_dim = 1024

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 5:
            x = _vol_to_slice(x, size=224)
        x   = x * 2.0 - 1.0
        fts = self.net.features(x)
        return F.adaptive_avg_pool2d(fts, 1).flatten(1)


# ══════════════════════════════════════════════════════════════════════════════
#  8. ResNet3D  — pass-through (already 3D)
# ══════════════════════════════════════════════════════════════════════════════

class ResNet3DExtractor(nn.Module):
    """Input: (B, 1, D, H, W) z-map volume  →  (B, 512)  [no conversion]"""

    def __init__(self, weights_path: str, device: str = "cpu"):
        super().__init__()
        import torchvision.models.video as tv_v
        self.net = tv_v.r3d_18(weights=None)
        p = Path(weights_path)
        if p.exists():
            state = torch.load(str(p), map_location="cpu", weights_only=False)
            for k in ("state_dict", "model", "model_state_dict", "net"):
                if isinstance(state, dict) and k in state:
                    state = state[k]; break
            if isinstance(state, dict):
                state = {k.replace("module.", "").replace("backbone.", ""): v
                         for k, v in state.items()}
                missing, unexp = self.net.load_state_dict(state, strict=False)
                print(f"    [ResNet3D] Loaded  missing={len(missing)} "
                      f"unexpected={len(unexp)}")
        else:
            print(f"    [ResNet3D] {p} not found — random init")
        self.net.fc  = nn.Identity()
        self.net.eval()
        self.out_dim = 512

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # volume pass-through — already (B, 1, D, H, W)
        x = x.repeat(1, 3, 1, 1, 1)                     # (B,3,D,H,W)
        if x.shape[-1] < 8 or x.shape[-2] < 8:
            x = F.interpolate(x.flatten(0, 1).unsqueeze(1),
                              size=(x.shape[2], 8, 8),
                              mode="trilinear", align_corners=False
                              ).view(x.shape[0], 3, x.shape[2], 8, 8)
        return self.net(x)


# ══════════════════════════════════════════════════════════════════════════════
#  9. SwinUNETR  — pass-through (already 3D)
# ══════════════════════════════════════════════════════════════════════════════

class SwinUNETRExtractor(nn.Module):
    """Input: (B, 1, D, H, W) z-map volume  →  (B, 768)  [no conversion]"""

    def __init__(self, weights_path: str, device: str = "cpu"):
        super().__init__()
        try:
            from monai.networks.nets import SwinUNETR
        except ImportError:
            raise ImportError("MONAI required: pip install monai")

        swinunetr_kwargs = dict(in_channels=1, out_channels=14, feature_size=48)
        try:
            self.encoder = SwinUNETR(spatial_dims=3, **swinunetr_kwargs)
        except TypeError:
            try:
                self.encoder = SwinUNETR(img_size=(64, 64, 64), **swinunetr_kwargs)
            except TypeError:
                self.encoder = SwinUNETR(img_size=(64, 64, 64),
                                         in_channels=1, out_channels=14)

        p = Path(weights_path)
        if p.exists():
            ckpt  = torch.load(str(p), map_location="cpu", weights_only=False)
            state = ckpt.get("state_dict", ckpt)
            new_state = {k.replace("module.swinViT.", "swinViT."): v
                         for k, v in state.items()}
            missing, unexp = self.encoder.swinViT.load_state_dict(
                {k.replace("swinViT.", ""): v for k, v in new_state.items()
                 if k.startswith("swinViT.")}, strict=False)
            print(f"    [SwinUNETR] SSL weights loaded  "
                  f"missing={len(missing)} unexpected={len(unexp)}")
        else:
            print(f"    [SwinUNETR] {p} not found — random init")

        self.encoder.eval()
        self.out_dim = 768
        self.pool = nn.AdaptiveAvgPool3d(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # volume pass-through — already (B, 1, D, H, W)
        hidden = self.encoder.swinViT(x, normalize=True)
        feat   = hidden[-1]                              # (B, C, d, h, w)
        feat   = self.pool(feat).flatten(1)              # (B, C)
        if feat.shape[1] != self.out_dim:
            if not hasattr(self, "_proj"):
                self._proj = nn.Linear(feat.shape[1], self.out_dim).to(feat.device)
            feat = self._proj(feat)
        return feat


# ══════════════════════════════════════════════════════════════════════════════
#  10. GIN-OGB  (Hu et al. 2020 — "Strategies for Pre-training GNNs")
#
#  Pretrained on 2M molecules via attribute masking (ZINC/ChEMBL).
#  We replicate the EXACT snap-stanford architecture so checkpoint weights
#  load with zero missing/unexpected keys.
#
#  Checkpoint key structure (masking.pth):
#    x_embedding1.weight          [119, 300]  atom type vocab
#    x_embedding2.weight          [3,   300]  chirality tag vocab
#    gnns.{0-4}.mlp.0.weight      [600, 300]  GINConv MLP input layer
#    gnns.{0-4}.mlp.0.bias        [600]
#    gnns.{0-4}.mlp.2.weight      [300, 600]  GINConv MLP output layer
#    gnns.{0-4}.mlp.2.bias        [300]
#    gnns.{0-4}.edge_embedding1.weight [4, 300]  bond type vocab
#    gnns.{0-4}.edge_embedding2.weight [2, 300]  bond direction vocab
#    gnns.{0-4}.eps               []           learnable GIN epsilon
#    batch_norms.{0-4}.weight/bias/running_*  [300]
#
#  fMRI adaptation:
#    Nodes  = brain parcels (N=48)
#    x[:,0] = binned mean |r| per parcel  → atom type  (0–118)
#    x[:,1] = 0                           → chirality   (no analog)
#    Edges  = parcel pairs with |r| > 0.2
#    e[:,0] = binned |r| per edge         → bond type   (0–3)
#    e[:,1] = 0                           → bond dir    (no analog)
#
#  Input : (B, 1, D, H, W)  z-map volume
#  Output: (B, 300)          last-layer mean-pooled node embeddings
# ══════════════════════════════════════════════════════════════════════════════

class _SnapGINConv(nn.Module):
    """
    Exact replica of snap-stanford GINConv for weight-compatible loading.

    Message:  m_ij = x_j + edge_emb(e_ij)
    Aggregate: h_i  = sum_{j ∈ N(i)} m_ij  +  (1 + eps) * x_i
    Update:   h_i  = MLP(h_i)

    MLP = Linear(300,600) → ReLU → Linear(600,300)   [NO BN inside MLP]
    Edge embeddings live here, not in the outer GNN model.
    """
    NUM_BOND_TYPE = 4   # single/double/triple/aromatic
    NUM_BOND_DIR  = 2   # none / endupright / enddownright

    def __init__(self, emb_dim: int = 300):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(emb_dim, 2 * emb_dim),
            nn.ReLU(),
            nn.Linear(2 * emb_dim, emb_dim),
        )
        self.edge_embedding1 = nn.Embedding(self.NUM_BOND_TYPE, emb_dim)
        self.edge_embedding2 = nn.Embedding(self.NUM_BOND_DIR,  emb_dim)
        self.eps             = nn.Parameter(torch.zeros(1))

        nn.init.xavier_uniform_(self.edge_embedding1.weight.data)
        nn.init.xavier_uniform_(self.edge_embedding2.weight.data)

    def forward(self, x: torch.Tensor,
                edge_index: torch.Tensor,
                edge_attr: torch.Tensor) -> torch.Tensor:
        """
        x          : (N_total, emb_dim)
        edge_index : (2, E_total)
        edge_attr  : (E_total, 2)  — [bond_type_bin, bond_dir_bin]
        """
        # Edge embeddings: sum of bond-type and bond-direction embeddings
        edge_emb = (self.edge_embedding1(edge_attr[:, 0]) +
                    self.edge_embedding2(edge_attr[:, 1]))   # (E, emb_dim)

        # Manual message passing (avoids any PyG version-specific issues)
        src, dst = edge_index[0], edge_index[1]              # (E,) each
        N        = x.size(0)

        # Messages: neighbour feature + edge embedding
        msg = x[src] + edge_emb                              # (E, emb_dim)

        # Aggregate: sum messages per destination node
        agg = torch.zeros_like(x)
        agg.scatter_add_(0, dst.unsqueeze(1).expand_as(msg), msg)

        # GIN update: (1 + eps) * self + aggregated messages
        out = (1 + self.eps) * x + agg

        return self.mlp(out)                                 # (N, emb_dim)


class _SnapGNN(nn.Module):
    """
    Exact replica of snap-stanford GNN (5-layer GIN, JK=last).
    Key structure matches masking.pth checkpoint exactly.
    """
    NUM_ATOM_TYPE = 119   # original: elements 1–118 + unknown
    NUM_CHIRALITY = 3     # CHI_UNSPECIFIED / CHI_TETRAHEDRAL_CW / CCW

    def __init__(self, num_layer: int = 5, emb_dim: int = 300):
        super().__init__()
        self.x_embedding1  = nn.Embedding(self.NUM_ATOM_TYPE, emb_dim)
        self.x_embedding2  = nn.Embedding(self.NUM_CHIRALITY,  emb_dim)

        self.gnns        = nn.ModuleList(
            [_SnapGINConv(emb_dim) for _ in range(num_layer)])
        self.batch_norms = nn.ModuleList(
            [nn.BatchNorm1d(emb_dim) for _ in range(num_layer)])

        nn.init.xavier_uniform_(self.x_embedding1.weight.data)
        nn.init.xavier_uniform_(self.x_embedding2.weight.data)

    def forward(self, x, edge_index, edge_attr, batch_vec):
        """
        x          : (N_total, 2)  int — [atom_type_bin, chirality_bin]
        edge_index : (2, E_total)  int
        edge_attr  : (E_total, 2)  int — [bond_type_bin, bond_dir_bin]
        batch_vec  : (N_total,)    int — which graph each node belongs to
        """
        h = self.x_embedding1(x[:, 0]) + self.x_embedding2(x[:, 1])

        for conv, bn in zip(self.gnns, self.batch_norms):
            h = conv(h, edge_index, edge_attr)
            h = bn(h)
            h = F.relu(h)

        # JK = "last": just use final layer output
        # Global mean pool per graph
        B = int(batch_vec.max().item()) + 1
        out = torch.zeros(B, h.size(1), device=h.device)
        out.scatter_add_(0, batch_vec.unsqueeze(1).expand_as(h), h)
        counts = torch.bincount(batch_vec, minlength=B).float().clamp(min=1)
        return out / counts.unsqueeze(1)                     # (B, emb_dim)


class GINOGBExtractor(nn.Module):
    """
    OGB pretrained GIN  (Hu et al. 2020).
    Input : (B, 1, D, H, W)  z-map volume
    Output: (B, 300)          mean-pooled node embeddings
    """
    THRESHOLD = 0.20   # |r| > threshold → edge exists

    def __init__(self, weights_path: str, n_parcels: int = 48,
                 device: str = "cpu"):
        super().__init__()
        self.n_parcels = n_parcels
        self.out_dim   = 300

        self.gnn = _SnapGNN(num_layer=5, emb_dim=300)

        p = Path(weights_path)
        if p.exists():
            state = torch.load(str(p), map_location="cpu", weights_only=False)
            missing, unexpected = self.gnn.load_state_dict(state, strict=True)
            # strict=True: if this succeeds, architecture is correct
            print(f"    [GIN-OGB] Loaded {p.name}  ✓  "
                  f"missing={len(missing)}  unexpected={len(unexpected)}")
        else:
            print(f"    [GIN-OGB] {p} not found — random init")

        self.gnn.eval()
        print(f"    [GIN-OGB] n_parcels={n_parcels}  out_dim={self.out_dim}")

    def _build_graph_batch(self, fc: torch.Tensor):
        """
        Convert (B, N, N) FC matrix to flat node/edge tensors + batch vector.
        All operations are pure PyTorch — no PyG Data objects needed.

        Returns:
            x_nodes   : (B*N, 2)   int   atom_type_bin, chirality=0
            edge_index: (2, E)     long  global node indices
            edge_attr : (E, 2)     int   bond_type_bin, bond_dir=0
            batch_vec : (B*N,)     long  which graph each node belongs to
        """
        B, N, _ = fc.shape
        dev      = fc.device

        x_list, ei_list, ea_list, bv_list = [], [], [], []
        node_offset = 0

        for b in range(B):
            m = fc[b]                                    # (N, N)

            # Node features: bin mean|r| per parcel to [0, 118]
            node_str = m.abs().mean(dim=1)               # (N,)
            node_bin = (node_str * 118).clamp(0, 118).long()
            x_b = torch.stack(
                [node_bin, torch.zeros(N, dtype=torch.long, device=dev)],
                dim=1)                                   # (N, 2)

            # Edges: upper triangle where |r| > threshold
            row, col = torch.where(
                torch.triu(m.abs() > self.THRESHOLD, diagonal=1))

            if row.numel() == 0:
                # No edges — add self-loops so graph is not disconnected
                row = torch.arange(N, device=dev)
                col = torch.arange(N, device=dev)

            # Make undirected: add both (row→col) and (col→row)
            src = torch.cat([row, col]) + node_offset
            dst = torch.cat([col, row]) + node_offset

            # Edge features: bin |r| to [0, 3]
            r_vals   = m.abs()[row, col]                 # (E_half,)
            bond_bin = (r_vals * 3).clamp(0, 3).long()  # [0,3]
            bond_bin = torch.cat([bond_bin, bond_bin])   # duplicate for both dirs
            ea_b = torch.stack(
                [bond_bin, torch.zeros_like(bond_bin)],
                dim=1)                                   # (E, 2)

            x_list.append(x_b)
            ei_list.append(torch.stack([src, dst]))
            ea_list.append(ea_b)
            bv_list.append(torch.full((N,), b, dtype=torch.long, device=dev))
            node_offset += N

        return (torch.cat(x_list,  dim=0),
                torch.cat(ei_list, dim=1),
                torch.cat(ea_list, dim=0),
                torch.cat(bv_list, dim=0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 5:
            x = _vol_to_fc(x, self.n_parcels)           # (B, N, N)
        x_nodes, edge_index, edge_attr, batch_vec = self._build_graph_batch(x)
        return self.gnn(x_nodes, edge_index, edge_attr, batch_vec)


# ══════════════════════════════════════════════════════════════════════════════
#  11. BiomedCLIP
# ══════════════════════════════════════════════════════════════════════════════

class BiomedCLIPExtractor(nn.Module):
    """Input: (B, 1, D, H, W) z-map volume  →  (B, 512)"""

    def __init__(self, model_dir: str, device: str = "cpu"):
        super().__init__()
        model_dir    = Path(model_dir)
        self.out_dim = 512
        self._model  = None
        self._proj   = None

        local_bin = model_dir / "open_clip_pytorch_model.bin"
        if local_bin.exists():
            try:
                import open_clip
                self._model, _, _ = open_clip.create_model_and_transforms(
                    "ViT-B-16", pretrained=str(local_bin), device="cpu")
                self._model.eval()
                self._mode   = "open_clip_local"
                self.out_dim = 512
                print(f"    [BiomedCLIP] Loaded from local open_clip_pytorch_model.bin")
                return
            except Exception as e:
                print(f"    [BiomedCLIP] open_clip local load failed ({e})")

        try:
            import open_clip
            self._model, _, _ = open_clip.create_model_and_transforms(
                "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224")
            self._model.eval()
            self._mode   = "open_clip_hub"
            self.out_dim = 512
            print(f"    [BiomedCLIP] Loaded via open_clip HF hub")
            return
        except Exception as e:
            print(f"    [BiomedCLIP] open_clip hub failed ({e})")

        try:
            from transformers import ViTModel
            self._model = ViTModel.from_pretrained(
                str(model_dir), local_files_only=True,
                ignore_mismatched_sizes=True)
            self._model.eval()
            h = self._model.config.hidden_size
            self._proj   = nn.Linear(h, 512)
            self._mode   = "vit_fallback"
            self.out_dim = 512
            print(f"    [BiomedCLIP] ViT fallback  hidden_size={h}")
        except Exception as e:
            raise RuntimeError(
                "BiomedCLIP: all load paths failed. "
                f"Install open_clip: pip install open-clip-torch\nError: {e}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 5:
            x = _vol_to_slice(x, size=224)               # (B,3,224,224)
        if self._mode in ("open_clip_local", "open_clip_hub"):
            return self._model.encode_image(x)
        if self._mode == "vit_fallback":
            out = self._model(pixel_values=x * 2.0 - 1.0)
            h   = out.last_hidden_state[:, 0, :]
            return self._proj(h) if self._proj is not None else h
        raise RuntimeError("BiomedCLIP: no model loaded")


# ══════════════════════════════════════════════════════════════════════════════
#  12. Graphormer
# ══════════════════════════════════════════════════════════════════════════════

class GraphormerFCExtractor(nn.Module):
    """Input: (B, 1, D, H, W) z-map volume  →  (B, 768)"""

    N_BINS = 16

    def __init__(self, model_dir: str, n_parcels: int = 48,
                 device: str = "cpu"):
        super().__init__()
        self.n_parcels = n_parcels
        self.out_dim   = 768
        model_dir      = Path(model_dir)

        try:
            from transformers import GraphormerModel, GraphormerConfig
            cfg_path = model_dir / "config.json"
            if cfg_path.exists():
                gcfg = GraphormerConfig.from_pretrained(str(model_dir))
                self._gm = GraphormerModel(gcfg)
                ckpt = model_dir / "pytorch_model.bin"
                if ckpt.exists():
                    state = torch.load(str(ckpt), map_location="cpu",
                                       weights_only=False)
                    state = state.get("model", state)
                    missing, unexp = self._gm.load_state_dict(state, strict=False)
                    print(f"    [Graphormer] Loaded  missing={len(missing)} "
                          f"unexpected={len(unexp)}")
                else:
                    print("    [Graphormer] No checkpoint — random init")
                self._gm.eval()
                self.out_dim = gcfg.hidden_size
            else:
                raise FileNotFoundError("config.json missing")
            self._mode = "graphormer"
        except Exception as e:
            print(f"    [Graphormer] load failed ({e}) — GCN fallback")
            self._mode = "gcn_fallback"
            self._gm   = None

        enc = nn.TransformerEncoderLayer(
            d_model=self.out_dim, nhead=8,
            dim_feedforward=self.out_dim * 4,
            dropout=0.1, batch_first=True, norm_first=True)
        self._fallback = nn.TransformerEncoder(enc, num_layers=4)
        self._node_emb = nn.Linear(n_parcels, self.out_dim)

    def _fc_to_graphormer_inputs(self, fc: torch.Tensor):
        B, N, _ = fc.shape
        dev     = fc.device
        bins        = (fc.abs().clamp(0, 1) * (self.N_BINS - 1)).long()
        node_raw    = fc.abs().mean(dim=-1, keepdim=True)
        node_bin    = (node_raw.clamp(0, 1) * (self.N_BINS - 1)).long()
        adj         = (fc.abs() > 0.2).long()
        in_deg      = adj.sum(dim=1).clamp(max=N)
        out_deg     = adj.sum(dim=2).clamp(max=N)
        spatial_pos = torch.ones(B, N, N, dtype=torch.long, device=dev)
        n_heads     = getattr(self._gm.config, "num_attention_heads", 8) \
                      if self._gm else 8
        attn_bias   = torch.zeros(B, n_heads, N + 1, N + 1, device=dev)
        aet         = bins.unsqueeze(-1).expand(-1, -1, -1, n_heads)
        return dict(
            input_nodes=node_bin, input_edges=bins.unsqueeze(-1),
            in_degree=in_deg, out_degree=out_deg,
            spatial_pos=spatial_pos, attn_bias=attn_bias,
            attn_edge_type=aet)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # ── unified volume input ──────────────────────────────────────────
        if x.dim() == 5:
            x = _vol_to_fc(x, self.n_parcels)            # (B, N, N)

        if self._mode == "graphormer" and self._gm is not None:
            try:
                inputs = self._fc_to_graphormer_inputs(x)
                out    = self._gm(**inputs)
                return out.last_hidden_state[:, 0, :]    # VNode CLS
            except Exception:
                pass

        # fallback Transformer on node features
        h = self._node_emb(x)                            # (B, N, H)
        h = self._fallback(h)
        return h.mean(dim=1)                             # (B, H)


# ══════════════════════════════════════════════════════════════════════════════
#  Factory
# ══════════════════════════════════════════════════════════════════════════════

def get_extractor(name: str, cfg: dict,
                  device: Optional[str] = None) -> nn.Module:
    if device is None:
        device = cfg.get("extraction", {}).get("device", "cpu")
        if device == "cuda" and not torch.cuda.is_available():
            print("  [WARN] CUDA not available — using CPU")
            device = "cpu"

    mp = cfg["models"]
    print(f"\n  Loading {name} extractor …")

    if   name == "brainlm":    m = BrainLMExtractor(mp["brainlm"],   device)
    elif name == "fm_mae":     m = FmMAEExtractor(mp["fm_mae"],       device)
    elif name == "resnet50":   m = ResNet50Extractor(mp["resnet50"],  device)
    elif name == "vit":        m = ViTExtractor(mp["vit"],            device)
    elif name == "swin":       m = SwinExtractor(mp["swin"],          device)
    elif name == "convnext":   m = ConvNeXtExtractor(mp["convnext"],  device)
    elif name == "densenet":   m = DenseNet121Extractor(mp["densenet"], device)
    elif name == "biomedclip": m = BiomedCLIPExtractor(mp["biomedclip"], device)
    elif name == "resnet3d":   m = ResNet3DExtractor(mp["resnet3d"],  device)
    elif name == "swinunetr":  m = SwinUNETRExtractor(mp["swinunetr"], device)
    elif name == "graphormer": m = GraphormerFCExtractor(
            model_dir=mp["graphormer"],
            n_parcels=cfg["preprocessing"]["n_parcels"],
            device=device)
    elif name == "gin_ogb":    m = GINOGBExtractor(
            weights_path=mp["gin_ogb"],
            n_parcels=cfg["preprocessing"]["n_parcels"],
            device=device)
    else:
        raise ValueError(f"Unknown model: {name}. Choose from {MODEL_NAMES}")

    m.to(device)
    m.eval()
    return m


# ══════════════════════════════════════════════════════════════════════════════
#  Embedding-dim probe — all models receive the same (B,1,D,H,W) volume
# ══════════════════════════════════════════════════════════════════════════════

def probe_feature_dims(cfg: dict, device: str = "cpu") -> dict:
    """
    Load every model, run a 2-sample dummy volume forward-pass, and
    return {model_name: embedding_dim}.
    Also prints a formatted summary table.
    """
    D = cfg["preprocessing"]["target_shape"][0]

    # Single unified dummy input — a (2, 1, D, D, D) zero volume
    dummy_vol = torch.zeros(2, 1, D, D, D, device=device)

    print("\n" + "═" * 65)
    print(f"  Embedding Dimension Probe  —  unified input: "
          f"(B=2, 1, {D}, {D}, {D}) z-map volume")
    print("═" * 65)
    print(f"  {'Model':<14s} {'Conversion':<28s} {'Embedding dim':>14s}  Status")
    print(f"  {'─'*14} {'─'*28} {'─'*14}  {'─'*10}")

    CONVERSION = {
        "brainlm":   "vol → timeseries → Transformer",
        "fm_mae":    "vol → timeseries → Transformer",
        "resnet50":  "vol → middle-slice → ResNet50",
        "vit":       "vol → middle-slice → ViT-B/16",
        "swin":      "vol → middle-slice → Swin-B",
        "convnext":  "vol → middle-slice → ConvNeXt-B",
        "densenet":  "vol → middle-slice → DenseNet-121",
        "biomedclip":"vol → middle-slice → BiomedCLIP",
        "resnet3d":  "vol → pass-through → r3d_18",
        "swinunetr": "vol → pass-through → SwinUNETR",
        "graphormer":"vol → FC matrix   → Graphormer",
        "gin_ogb":   "vol → FC matrix   → GIN-OGB",
    }

    dims = {}
    for name in MODEL_NAMES:
        try:
            m = get_extractor(name, cfg, device=device)
            with torch.no_grad():
                out = m(dummy_vol)
            dim = int(out.shape[-1])
            dims[name] = dim
            conv = CONVERSION.get(name, "")
            print(f"  {name:<14s} {conv:<28s} {dim:>14d}  ✓")
            del m
            if device == "cuda":
                torch.cuda.empty_cache()
        except Exception as e:
            dims[name] = f"ERROR: {e}"
            print(f"  {name:<14s} {'':28s} {'?':>14s}  ✗  {e}")

    print("═" * 65)
    return dims


# ── CLI probe ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(
        description="Probe embedding dimensions for all models "
                    "(unified z-map volume input)")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    dims = probe_feature_dims(cfg, device=args.device)
    print("\n  Summary (model → embedding dim):")
    for k, v in dims.items():
        print(f"    {k:<14s}: {v}")