"""Compare the PyTorch policy with archived selections, without model inference."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import torch

from vtr import coverage_select


def check(root: Path, positions: Path | None = None) -> None:
    with gzip.open(root / "paired.json.gz", "rt") as stream:
        rows = json.load(stream)
    unique = {r["q"] for r in rows}
    if not rows or len(unique) != len(rows):
        raise ValueError("expected nonempty, unique question identifiers")
    grids = 0
    with np.load(positions or root / "scores.npz", allow_pickle=False) as arrays:
        for row in rows:
            q = row["q"]
            scores = torch.from_numpy(arrays[q + "_scores"])
            result = coverage_select(scores, *row["grid"])
            np.testing.assert_array_equal(result.wide.numpy(), arrays[q + "_wide"], err_msg=q)
            if positions is not None:
                np.testing.assert_array_equal(
                    result.anchors.numpy(), arrays[q + "_anchors"], err_msg=q
                )
            if result.anchors.numel() != 1568 or result.wide.numel() != 3136:
                raise AssertionError(f"unexpected budget for {q}")
            grids += scores.shape[0]
    print(f"Exact reference matches for {len(rows)} prompts across {grids} temporal grids.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "data", type=Path, help="directory containing paired.json.gz and scores.npz"
    )
    parser.add_argument(
        "--positions", type=Path, help="original NPZ containing scores, wide masks and anchors"
    )
    args = parser.parse_args()
    check(args.data, args.positions)
