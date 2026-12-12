"""Shared IVer definitions used by training and inference (V-CIM)."""

import numpy as np
import torch
import torch.nn as nn

DESC_DIM = 1056  # 3 blocks per level * (32+64+256)
BLOCK_SIZES = (32, 32, 32, 64, 64, 64, 256, 256, 256)
N_BLOCKS = len(BLOCK_SIZES)
GEOM_DIM = 10
NEG_DIM = 3
INPUT_DIM = DESC_DIM + N_BLOCKS + GEOM_DIM + NEG_DIM


class IVer(nn.Module):
    """Lightweight identity verifier (2-layer MLP)."""

    def __init__(self, dim=INPUT_DIM, hidden=256, dropout=0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.head = nn.Linear(hidden, 2)  # correct logit, iou logit

    def forward(self, x):
        h = self.net(x)
        o = self.head(h)
        return o[:, 0], o[:, 1]


def _split_blocks(x):
    """Split a 1056-d descriptor into the 9 L2-normalized blocks."""
    cuts = np.cumsum(BLOCK_SIZES)[:-1]
    return np.split(np.asarray(x, dtype=np.float32).reshape(-1), cuts)


def block_cosine(a, b):
    """Mean cosine across the 9 descriptor blocks (each block unit norm)."""
    pa = _split_blocks(a)
    pb = _split_blocks(b)
    return float(np.mean([float((x * y).sum()) for x, y in zip(pa, pb)]))


def neg_features(desc, anchor, neg_protos):
    """Negative-bank features: max/top2 similarity of the 1/16 mask block.

    neg_protos: (N, 256) L2-normalized 1/16 prototypes (CIM grid hard negatives)
    or None. Returns (3,) float32: [max, top2 mean, anchor max].
    """
    if neg_protos is None or len(neg_protos) == 0:
        return np.zeros(NEG_DIM, dtype=np.float32)
    neg = np.asarray(neg_protos, dtype=np.float32)
    d16 = np.asarray(desc, dtype=np.float32).reshape(-1)[288:544]
    a16 = np.asarray(anchor, dtype=np.float32).reshape(-1)[288:544]
    sims = neg @ d16
    top = np.sort(sims)[::-1]
    top2 = float(top[:2].mean()) if len(top) >= 2 else float(top[0])
    return np.array([float(top[0]), top2, float((neg @ a16).max())], dtype=np.float32)


def build_input(desc, anchor, geom, neg_feats=None):
    """desc/anchor: (1056,); geom: (10,); neg_feats: (3,). Returns (1078,)."""
    desc = np.asarray(desc, dtype=np.float32).reshape(-1)
    anchor = np.asarray(anchor, dtype=np.float32).reshape(-1)
    pa = _split_blocks(desc)
    pb = _split_blocks(anchor)
    sims = np.array([float((x * y).sum()) for x, y in zip(pa, pb)], dtype=np.float32)
    if neg_feats is None:
        neg_feats = np.zeros(NEG_DIM, dtype=np.float32)
    return np.concatenate(
        [desc, sims, np.asarray(geom, dtype=np.float32), np.asarray(neg_feats, dtype=np.float32)]
    ).astype(np.float32)


def make_geom(area, anchor_area, bbox, centroid, obj_score, iou_head):
    bbox = np.asarray(bbox, dtype=np.float32).reshape(-1)
    centroid = np.asarray(centroid, dtype=np.float32).reshape(-1)
    area = float(area)
    anchor_area = float(anchor_area)
    return np.array(
        [
            np.log(area + 1e-6),
            np.log((area + 1e-6) / (anchor_area + 1e-6)),
            bbox[2] - bbox[0],
            bbox[3] - bbox[1],
            bbox[0],
            bbox[1],
            centroid[0],
            centroid[1],
            float(obj_score),
            float(iou_head),
        ],
        dtype=np.float32,
    )


def load_iver(path, device="cuda"):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    net = IVer(dim=int(ckpt.get("input_dim", INPUT_DIM)), hidden=int(ckpt.get("hidden", 256)))
    net.load_state_dict(ckpt["state_dict"])
    net.eval().to(device)
    temp = float(ckpt.get("temperature", 1.0))
    th = {k: ckpt.get(k) for k in ("tau_lo_fpr05", "tau_lo_fpr10", "tau_hi_tpr80", "tau_hi_tpr90")}
    return net, temp, th


@torch.inference_mode()
def score_batch(net, descs, anchor, geoms, temperature=1.0, device="cuda"):
    """descs: (N,1056) np; anchor: (1056,) np; geoms: (N,10) np. Returns (N,) p_correct."""
    xs = np.stack([build_input(descs[i], anchor, geoms[i]) for i in range(len(descs))])
    x = torch.as_tensor(xs, dtype=torch.float32, device=device)
    logit, _ = net(x)
    return torch.sigmoid(logit / max(temperature, 1e-3)).cpu().numpy()



