# Reproducing the GB10 B/D comparison

[中文完整说明](README.md) · [CUDA and KV execution](execution.py) · [Request path](request.py) · [Original aggregates](assets/baseline.json)

This directory contains the measured execution path of the 540-question Video-MME comparison. It uses 180 development videos and two additional warm-up videos. Five shape-specific CUDA Graphs run the **full vision tower**. The first three decoder layers use dense dynamic KV. The last 33 decoder layers use preallocated KV with per-layer valid lengths. B and D both use this backend. These data isolate the change in late-layer visual width. They do not estimate the separate effect of Graphs or KV preallocation.

## Existing GB10 installation

Run from the checkout. The wrapper defaults to `$HOME/STC-GB10` and its `.venv-qwen3-vl` environment. Set `GB10_ROOT` and `GB10_PYTHON` to override them.

```bash
bash gb10/reproduce.sh check
bash gb10/reproduce.sh smoke
bash gb10/reproduce.sh full
```

- `check` verifies all 182 RGB inputs, 542 annotated prompts, model files, the original design and numerical probe.
- `smoke` runs eight regression pairs selected for shape coverage and three known disagreements. It is a correctness check, unsuitable for estimating aggregate performance.
- `full` runs the fixed 1,080 independent timed requests in their original order, half B first. The original run took about 62.5 minutes including startup. Use `bash gb10/reproduce.sh full --resume` after interruption. The runner checks its source and environment fingerprints. To repeat independently, specify a fresh `--out` directory.
- The default results are `outputs/gb10-full/report.md` and `outputs/gb10-full/summary.json`. The latter includes duration, task, domain, cohort, order, stratified video bootstrap intervals and per-question digest mismatches. Do not run with `python -O`. The benchmark waits for an idle GPU and retries an entire pair if contention is detected.

## Fresh installation

Use a GB10-compatible Python 3.12 environment with the pinned CUDA 13.0 PyTorch and torchvision builds. The tested host used Python 3.12.3 and driver 580.159.03. Use FFmpeg 8.0.1 for regeneration. The online staging helper requires explicit opt-in and downloads about 94 GiB of video archives plus model files. Account separately for 18.9 GiB of selected MP4s, 13.5 GiB of arrays and download caches. Use data and model files under their respective terms.

```bash
export GB10_ROOT="$HOME/STC-GB10"
export GB10_PYTHON="$GB10_ROOT/.venv-qwen3-vl/bin/python"
"$GB10_PYTHON" -m pip install -r gb10/requirements.txt
"$GB10_PYTHON" -m gb10.stage --root "$GB10_ROOT" --download
bash gb10/reproduce.sh prepare --ffmpeg /path/to/ffmpeg
bash gb10/reproduce.sh check
bash gb10/reproduce.sh full
```

[The protocol](assets/protocol.json) pins the Qwen and dataset revisions. Staging accepts existing snapshot files, `test.parquet` and a local `--archives` directory. The original cached layout can skip staging. Source MP4s are decoded at [recorded frame indices](assets/frames.json) outside the timing window. The original panel and order live in [design.json](assets/design.json). Its historical hashes identify the original files before packaging. Each new run records the actual packaged source hashes separately.

## Interpreting the comparison

Both schedules use 32 frames and retain 3,136 visual positions at layers 4–24. B keeps 1,568 regional winners at layers 25–36. D retains only nonvisual positions there. In both arms the original layer-3 diagnostic probe executes inside the timed path, but the schedule is fixed. Its only parameters are three 8,217-element arrays in `probe3.npz`. No prior predictions or labels determine the selected positions.

The recorded accuracy was 349/540 for B and 348/540 for D. Prefill was 1,075.2 vs 938.4 ms, TTFT 2,924.3 vs 2,787.1 ms, mean completion 3,277.6 vs 3,115.2 ms and P95 completion 3,735.0 vs 3,595.0 ms. Mean B/D speedup was **1.0521×**. At equal generated lengths the 508 matched pairs saved 138.86 ms on average.

Each request begins with decoded host RGB and ends after text decoding. Timers include host processing, transfer, full ViT, prompt assembly, score and selection overhead, decoder prefill and greedy generation up to eight tokens. TTFT includes the first argmax transfer to the host. Video read/decode, weights, graph construction and warm-up are excluded. Stage timing identities are audited. P95 is computed independently for each arm.

## Verify a completed run

```bash
"$GB10_PYTHON" -m gb10.report outputs/gb10-full \
  --annotations "$GB10_ROOT/data/VideoMME_full32_20261105/test.parquet" --strict
```

For the original archive, replace the input directory with the directory containing `measure/` and add `--write-to outputs/gb10-archive`. The auditor reconstructs both masks in NumPy. The six [reference digests](assets/checksums.json) per question cover prompt IDs, scores, regional winners, wide positions and the two outputs. Each output combines generated token IDs, first-step A–D logits and the extracted option. `--strict` reports differences without requiring clock times to be identical.

All 540 archived pairs were checked against the original summary. Eight pairs were newly executed on GB10. All five capture checks and all 16 generated outputs matched. The complete 540-pair hardware run was not repeated during packaging. The download helper was tested with local content, without downloading the full archives again.
