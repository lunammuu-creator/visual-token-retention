"""Select on the merged ViT grid, independently for each temporal unit."""

from dataclasses import dataclass
from functools import lru_cache

import torch
import torch.nn.functional as F
from torch import Tensor


@dataclass(frozen=True)
class Selection:
    """Sorted, global visual offsets. These exclude text and control tokens."""

    wide: Tensor
    anchors: Tensor | None  # The uniform ablation has no regional winners.
    grid: tuple[int, int, int]


@lru_cache(maxsize=32)
def _partition(h: int, w: int, rows: int, cols: int) -> tuple[Tensor, Tensor]:
    """Cache a small CPU gather table. A narrow grid uses a serpentine scan."""
    grid = torch.arange(h * w).reshape(h, w)
    regions = [
        tile.flatten() for band in grid.tensor_split(rows, 0) for tile in band.tensor_split(cols, 1)
    ]
    if min(map(len, regions)) < 2:
        grid[1::2] = grid[1::2].flip(1)
        regions = list(grid.flatten().tensor_split(rows * cols))
    longest = max(map(len, regions))
    ids = torch.stack([F.pad(x, (0, longest - len(x)), value=0) for x in regions])
    valid = torch.arange(longest)[None, :] < torch.tensor(list(map(len, regions)))[:, None]
    return ids, valid


def _flatten(ids: Tensor, count: int) -> Tensor:
    offsets = torch.arange(ids.shape[0], device=ids.device)[:, None] * count
    return (ids.sort(dim=1).values + offsets).flatten()


def _validate_grid(scores, height, width, budget, regions):
    n = height * width
    rows, cols = regions or ((7, 14) if width >= height else (14, 7))
    n_regions = rows * cols
    if scores.ndim != 2 or not scores.is_floating_point() or scores.shape[1] != n:
        raise ValueError("scores must be a floating point tensor of shape [time, height*width]")
    if min(height, width, rows, cols, scores.shape[0]) <= 0 or not n_regions <= budget <= n:
        raise ValueError("expected positive dimensions and regions <= budget <= positions")
    if not torch.isfinite(scores).all():
        raise ValueError("relevance scores must be finite")
    return rows, cols


def coverage_select(
    scores: Tensor,
    height: int,
    width: int,
    *,
    budget: int = 196,
    regions: tuple[int, int] | None = None,
) -> Selection:
    """Maximize a fixed additive score subject to covering every region.

    scores[t, y*width+x] is a finite floating-point relevance score. Ties
    within a region follow its scan order, extra slots follow raster order.
    Each temporal unit has its own budget, including the regional winners.
    """
    rows, cols = _validate_grid(scores, height, width, budget, regions)
    n = height * width
    n_regions = rows * cols
    ids, valid = (a.to(scores.device) for a in _partition(height, width, rows, cols))
    local = scores[:, ids].masked_fill(~valid, -torch.inf)
    winners = local.argmax(dim=-1, keepdim=True)
    anchors = ids.expand(scores.shape[0], -1, -1).gather(2, winners).squeeze(-1)
    remaining = scores.scatter(1, anchors, -torch.inf)
    extra = remaining.argsort(dim=1, descending=True, stable=True)[:, : budget - n_regions]
    wide = _flatten(torch.cat((anchors, extra), dim=1), n)
    return Selection(wide, _flatten(anchors, n), (scores.shape[0], height, width))


def visual_scores(features: Tensor) -> Tensor:
    """Question-free ablation. Compute novelty relative to each unit's spatial mean."""
    if features.ndim != 3:
        raise ValueError("expected merged visual features [time, positions, channels]")
    x = features.float()
    return 1 - F.cosine_similarity(x, x.mean(1, keepdim=True), dim=-1)


def uniform_indices(
    time: int, height: int, width: int, *, side: int = 14, device: torch.device | str = "cpu"
) -> Selection:
    """Sample spatial cell centers without consulting any features or prompt."""
    if time <= 0 or side <= 0 or min(height, width) < side:
        raise ValueError("uniform spatial sampling requires at least side rows and columns")
    mid = 2 * torch.arange(side, device=device) + 1
    indices = (
        (mid * height // (2 * side))[:, None] * width + (mid * width // (2 * side))[None, :]
    ).flatten()
    return Selection(
        _flatten(indices.expand(time, -1), height * width), None, (time, height, width)
    )


def coverage_frontier(
    scores: Tensor,
    height: int,
    width: int,
    *,
    budget: int = 196,
    regions: tuple[int, int] | None = None,
) -> tuple[int, Tensor]:
    """Return unconstrained coverage and optimal score sums for extra coverage.

    For one temporal unit, result[r] maximizes score at the same budget while
    covering at least c0 + r regions. No model forward passes are involved.
    This diagnostic uses the regional scan as the tie-break within a cell.
    """
    if scores.ndim != 1:
        raise ValueError("provide one flattened temporal unit at a time")
    # The unconstrained ranking breaks ties by original spatial position.
    rows, cols = _validate_grid(scores[None, :], height, width, budget, regions)
    top = scores.argsort(descending=True, stable=True)[:budget]
    is_top = torch.zeros_like(scores, dtype=torch.bool)
    is_top[top] = True
    # If the serpentine order picked a different tied maximum, exchange equal
    # scores within that represented cell before counting its winner.
    idx, valid = (a.to(scores.device) for a in _partition(height, width, rows, cols))
    covered = (is_top[idx] & valid).any(dim=1)
    best = scores[idx].masked_fill(~valid, -torch.inf).max(dim=1).values
    in_top = (is_top[idx] & valid) & (scores[idx] == best[:, None])
    representatives = idx.gather(1, in_top.long().argmax(1, keepdim=True)).squeeze(1)
    can_drop = is_top.clone()
    can_drop[representatives[covered]] = False
    incoming = best[~covered].sort(descending=True).values.double()
    outgoing = scores[can_drop].sort().values[: len(incoming)].double()
    losses = (outgoing - incoming).cumsum(0)
    return int(covered.sum()), scores[top].double().sum() - F.pad(losses, (1, 0))
