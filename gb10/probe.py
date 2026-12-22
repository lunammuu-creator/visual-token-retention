"""The original layer-3 diagnostic probe. It consumes time but never chooses B or D."""

import math
from hashlib import sha256

import numpy as np
import torch
import torch.nn.functional as F

SEED = 20261216
SMALL = (
    "visual_mass",
    "kept_mass",
    "lost_distance",
    "worst_tiles",
    "worst_time",
    "spatial_peak",
    "temporal_peak",
    "temporal_change",
    "drift",
    "entropy",
    "temporal_drift",
)


def evidence(hidden, slots, selector, scores, chosen, retained):
    z = F.normalize(hidden[0, :, ::32].index_select(0, slots).float(), dim=-1)
    mass = scores.sum()
    w = scores / mass.clamp_min(1e-12)
    wt = w.view(-1, selector.count)[:, selector.tiles].masked_fill(~selector.valid, 0)
    zt = z.reshape(-1, selector.count, z.shape[-1])[:, selector.tiles]
    refs = z[(chosen + selector.offset).flatten()].view(*chosen.shape, -1)
    dist = (1 - (zt * refs[:, :, None, :]).sum(-1)).clamp(0, 2)
    residual = (wt * dist).sum(-1)
    time_w = wt.sum((1, 2))
    full = (z * w[:, None]).sum(0)
    keep = w[retained]
    center = (z[retained] * keep[:, None]).sum(0) / keep.sum().clamp_min(1e-12)
    changes = (1 - (refs[1:] * refs[:-1]).sum(-1)).clamp(0, 2)
    stats = dict(
        visual_mass=mass,
        kept_mass=keep.sum(),
        lost_distance=residual.sum(),
        worst_tiles=residual.flatten().topk(32).values.sum(),
        worst_time=residual.sum(-1).max(),
        spatial_peak=wt.sum(-1).max(),
        temporal_peak=time_w.max(),
        temporal_change=changes.mean(),
        drift=(center - full).norm() / full.norm().clamp_min(1e-12),
        entropy=-(w * w.clamp_min(1e-12).log()).sum(),
        temporal_drift=(time_w - keep.view(len(chosen), -1).sum(-1) / keep.sum()).abs().sum(),
    )
    return dict(zip(stats, torch.stack(list(stats.values())).tolist()))


def vector(record, head, state):
    z = state.astype(np.float64)
    scales = np.sqrt(np.mean(z * z, axis=1))
    z = z / np.maximum(scales, 1.0e-9)[:, None]
    s = np.array(head, dtype=np.float64)
    a = np.sort(s)[::-1]
    x = np.array(
        [record[k] for k in SMALL]
        + [
            math.log1p(record["seconds"]),
            record["text"],
            record["visual"],
            a[0] - a[1],
            a[0] - a[3],
            s.std(),
            s.mean(),
            *s,
            *np.log1p(scales),
            np.mean(z[0] * z[1]),
        ]
    )
    return np.concatenate([x, z.flatten()])


def transform(x, loc, scale):
    return np.clip((x - loc) / scale, -4.0, 4.0)


def score(x, model):
    return transform(x, model["loc"], model["scale"]) @ model["coef"]


def uniforms(q, purpose):
    return int.from_bytes(sha256(f"{SEED}/{purpose}/{q}".encode()).digest()[:8], "big") / 2**64


def key(score, q):
    return [round(score, 9), uniforms(q, "tie")]


def route(q, v, score, thresholds):
    t = thresholds[str(v)]
    return t is not None and key(score, q) >= t
