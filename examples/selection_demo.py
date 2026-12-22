"""A reproducible CPU example with no video, model, or internet access."""

import torch

from vtr import coverage_frontier, coverage_select, widths


def main():
    t, h, w = 16, 20, 36
    scores = torch.rand(t, h * w, generator=torch.Generator().manual_seed(42))
    selected = coverage_select(scores, h, w)
    top = scores.topk(196, dim=1).indices + torch.arange(t)[:, None] * (h * w)
    print(f"Input grid {t} x {h} x {w} = {scores.numel():,} visual positions")
    print(
        f"Regional winners {selected.anchors.numel():,}, total selected {selected.wide.numel():,}"
    )
    print(
        f"Replacements relative to unconstrained top-k: {(~torch.isin(top, selected.wide)).sum().item()}"
    )
    c0, curve = coverage_frontier(scores[0], h, w)
    print(f"Unit 1 coverage {c0} -> 98, score mass {curve[0]:.3f} -> {curve[-1]:.3f}")
    for arm in ("native", "U", "B", "D"):
        plan = widths(arm, scores.numel())
        print(
            f"{arm:>6}   layers 1 / 4 / 25: {plan[0]:>5} / {plan[3]:>5} / {plan[24]:>5}"
            f"   visual position-layers: {sum(plan):,}"
        )


if __name__ == "__main__":
    main()
