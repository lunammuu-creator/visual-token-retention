# Replay the archived analysis

These scripts operate on a separate experiment archive. They do not download data or run the model. For a self-contained CPU example see [selection_demo.py](../examples/selection_demo.py).

## Run from the repository root

```bash
python -m pip install -e '.[analysis]'
mkdir -p analysis/data
unzip /path/to/Visual_Token_Retention_Analysis.zip -d analysis/data
python analysis/verify_masks.py analysis/data
python analysis/analyze.py
python analysis/figures.py
```

Use `VTR_DATA_DIR` for an already extracted directory and `VTR_OUTPUT_DIR` to redirect generated files. The verifier takes the data directory as a positional argument. If the original inference dump is available, pass `--positions /path/to/positions.npz` to check both the 1,568 anchors and 3,136 retained positions. The smaller analysis archive contains only the wide reference masks.

The replay writes `analysis/outputs/summary.json` and four vector plots in `analysis/outputs/figures`. It keeps source records unmodified. Both default data and output directories are ignored by Git. Run without Python's `-O` flag so the numerical assertions remain active. Exact analysis dependencies are listed in [requirements.txt](requirements.txt).

## Expected local files

| File | Content |
|---|---|
| `paired.json.gz` | 540 matched targets, 180 video groups, nested selector controls and within-video mask swaps |
| `scores.npz` | Per-question arrays ending in `_scores` with shape 16 × (height × width), plus sorted `_wide` offsets |
| `schedules.json.gz` | 48 pilot questions overlapping the main panel |
| `diagnostic.json.gz` | 22 selected questions from disjoint videos |
| `historical.json.gz` | 19 prompts with earlier dense measurements under a different implementation |
| `cache.json.gz` | Ten serial traces on the same 16 videos across memory budgets and layouts |

The archived rows use `q` for question ID, `group` for video ID, `target` for the answer key and `grid` for merged height and width. Arm fields `p`, `z` and `n` are the extracted answer, first-step A–D logits and generated length. Independent B/D timings and the three-question shared-vision sessions use different protocols. In the cache traces D uses a generic prompt.

## Interpretation

`analyze.py` independently reconstructs masks in NumPy, checks the coverage-cost identity, measures option changes and total variation, and evaluates all 24 shared tie priorities. Paired intervals use 20,000 video-level bootstrap samples stratified by duration and fold. All three questions for a video stay together. The development split and repeated use of the same videos limit generalization.

The original arrays, individual predictions, generated PDFs and numerical output are deliberately kept out of version control. The independent [PyTorch selector](../vtr/selection.py) and its tests work without this archive.
