# Visual Token Retention

[中文说明](README.zh-CN.md) · [Selection](vtr/selection.py) · [Qwen3-VL inference](vtr/qwen.py) · [Analysis](analysis/README.md)

**Which visual tokens should persist, and for how long?** This repository separates two decisions in video question answering. The first chooses a spatially representative set of positions for each time unit. The second determines how many decoder layers continue to process those positions.

The reference implementation runs [Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) with 32 frames, a full vision encoder, all three DeepStack injections and no retraining. It includes independent-question inference, fixed-mask controls and a reusable video KV prefix for serial questions.

## Reproduce the measured B/D run on GB10

[Hardware reproduction guide](gb10/README.en.md) · [中文复现指南](gb10/README.md) · [Vision graphs and preallocated KV](gb10/execution.py)

On the original GB10 host, run `bash gb10/reproduce.sh check` to validate the inputs, `bash gb10/reproduce.sh smoke` for eight regression pairs or `bash gb10/reproduce.sh full` for all 540 pairs. Results include stage timings, accuracy, P95, paired intervals and comparisons to the archived outputs. The hardware runner and the general examples below have separate execution paths.

## Run a CPU example

Use Python 3.10 or later and a compatible PyTorch installation. Run commands from the repository root.

```bash
python -m pip install -e .
python examples/selection_demo.py
python -m unittest discover -s tests -v
```

The example uses generated scores on a 16 × 20 × 36 grid. It selects **3,136** positions including **1,568** regional representatives. The tests that instantiate a small random Qwen model run when the `qwen` extra is installed. They require no pretrained weights.

## How selection works

1. **Score after layer 3.** Use layer 4's normalized queries and keys with the original multimodal rotary positions. Up to 64 suffix tokens attend over all causally visible keys. Average the probabilities received by each visual key across query positions and heads. The suffix can include options, instructions and formatting.
2. **Cover space within each time unit.** Divide the merged grid into 7 × 14 regions, transposed for portrait video. Keep the highest scoring position per region. Fill the remaining 98 slots with the best unselected scores anywhere in that time unit. The 16 units each contribute exactly 196 positions.
3. **Preserve order and positions.** Gather the current hidden states and their original rotary values. Keep every timestamp, control token and text token. Earlier layers retain their own KV even after later layers stop processing visual positions.

For fixed additive scores, taking every region's maximum and filling the remaining budget by score solves the full-coverage problem exactly. `coverage_frontier` computes the optimal score sum for each intermediate coverage requirement. This objective measures retained score mass. Answer quality requires separate measurement.

```python
import torch
from vtr import coverage_select, coverage_frontier

scores = torch.rand(16, 20 * 36)
mask = coverage_select(scores, height=20, width=36)
assert (mask.wide.numel(), mask.anchors.numel()) == (3136, 1568)
c0, optimum = coverage_frontier(scores[0], 20, 36)
print(c0, optimum[0].item(), optimum[-1].item())
```

## Decoder schedules

Entries count visual positions only. `N` is the full merged grid across all time units. The layer numbers below start at one.

| Schedule | 1–3 | 4–24 | 25–30 | 31–36 |
|---|---:|---:|---:|---:|
| Native | N | N | N | N |
| U | N | 3,136 | 3,136 | 3,136 |
| B · Retain | N | 3,136 | 1,568 | 1,568 |
| C | N | 3,136 | 3,136 | 0 |
| **D · Release** | **N** | **3,136** | **0** | **0** |
| E | N | 3,136 | 1,568 | 0 |

B and D share the same middle-layer mask. D saves 12 × 1,568 = 18,816 visual position-layer evaluations relative to B. This count excludes vision encoding, text and the score projections. Request latency is measured separately.

## Ask questions about a local video

Install the Qwen dependencies and a working Decord build. The `video` extra installs Decord from PyPI where a wheel is available. On platforms with a custom Decord build, install just `.[qwen]`. The example reads a local checkpoint and video, with one unpadded request and one BF16-capable CUDA device.

```bash
python -m pip install -e '.[qwen,video]'
python examples/video_qa.py clip.mp4 --model /path/to/Qwen3-VL-8B-Instruct \
  --arm D --question "What happens after the person opens the door?" --max-new-tokens 32

python examples/video_qa.py clip.mp4 --model /path/to/Qwen3-VL-8B-Instruct \
  --arm D --selector generic --share \
  --question "What color is the door?" --question "Where does the person go?"
```

| Option | Source of the retained positions |
|---|---|
| `target` | Each target prompt independently |
| `generic` | A separate fixed description prompt for the video |
| `first` | The first question in the session |
| `visual` | Cosine distance from the temporal unit's mean visual embedding |
| `uniform` | A regular 14 × 14 grid of cell centers, without regional anchors |

The `--share` path supports native and generic-mask inference. It keeps only the causal prefix through the last vision-end marker. Each question receives a fresh tail with layer-specific causal masking. The prefix stores no generic question tokens. This is independent video QA, without conversational history. The cache is serial and must be reset between requests. Use distinct keys for different videos, sampling plans, model revisions or masks when using [ByteLRU](vtr/cache.py). Its byte limit covers KV slabs and tail capacity only.

## Recorded evidence

Paired development data from Video-MME without subtitles, 180 videos and 540 questions. Both rows use fresh requests on an NVIDIA GB10, batch size one, BF16 and SDPA. Lower latencies are better. All times are milliseconds.

| Arm | Correct | Accuracy | ViT | Prefill | TTFT | Mean end to end | P95 end to end |
|---|---:|---:|---:|---:|---:|---:|---:|
| B | 349/540 | 64.63% | 1,691.2 | 1,075.2 | 2,924.3 | 3,277.6 | 3,735.0 |
| D | 348/540 | 64.44% | 1,691.2 | 938.4 | 2,787.1 | 3,115.2 | 3,595.0 |

Releasing the last 12 layers changed **3 of 540** answers and reduced mean request time by **162.4 ms** compared with B. One correct answer became incorrect and two changed between wrong choices. In the separate selector comparison, replacing target selection with generic selection changed **27 of 540** answers, including 10 gains, 11 losses and 6 changes between wrong options. Similar net accuracy can conceal substantial differences in individual answers.

Timing begins with decoded RGB frames in memory and ends with decoded answer text, using greedy generation of up to eight tokens. It excludes file decoding, model loading and warm-up. The measured runner used vision CUDA Graphs and preallocated KV buffers. The portable video example uses eager execution and a dynamic cache for independent requests. The GB10 runner restores the measured execution path. The table records earlier measurements and provides no latency guarantee for this implementation. This development panel does not establish equivalence or a state-of-the-art result.

## Reproduction and scope

- [Analysis instructions](analysis/README.md) explain the optional offline replay and figure generation. The analysis archive is supplied separately.
- [Policy tests](tests/test_policy.py) compare the optimizer against exhaustive small cases. [Model tests](tests/test_qwen.py) compare a randomly initialized 36-layer miniature Qwen with Transformers, check all schedules and verify shared-prefix outputs against independent fixed-mask runs.
- The reference stack used Python 3.12, PyTorch 2.12.1, torchvision 0.27.1 and Transformers 4.57.6. The runner uses model-specific APIs pinned to that Transformers version.
- This repository includes source, frozen input manifests, output digests, the diagnostic probe and aggregate measurements. Obtain model weights and benchmark media separately under their respective terms.
