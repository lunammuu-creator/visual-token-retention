# 在 GB10 上复现方案 B 与 D

[English guide](README.en.md) · [执行代码](execution.py) · [单次请求](request.py) · [统计方法](statistics.py) · [原始汇总](assets/baseline.json)

这套入口重建 2026 年 12 月 17 日的无字幕 Video-MME 配对实验。固定 **180 个视频、540 道题、每题独立运行 B 和 D**。这是原来使用的 20% 开发子集，完整执行共 1,080 次计时请求。两种方案都启用 ViT CUDA Graph 和预分配 KV。

## 在原机器上运行

在仓库根目录执行。脚本优先使用原来的 `$HOME/STC-GB10/.venv-qwen3-vl/bin/python`、模型、RGB 缓存和 GPU 锁，不修改原实验结果。已有数据时无需下载。

```bash
bash gb10/reproduce.sh check
bash gb10/reproduce.sh smoke
bash gb10/reproduce.sh full
```

| 命令 | 用途 | 输出 |
|---|---|---|
| `check` | 在 CPU 上校验权重、处理器、题目、固定划分、探针和 182 份 RGB 输入 | 终端检查结果 |
| `smoke` | 8 题 × 2 方案，覆盖 5 种网格和原来 3 道选项不同的题 | `outputs/gb10-smoke/report.md` |
| `full` | 原顺序重跑 540 对请求，自动审计和汇总 | `outputs/gb10-full/report.md` 和 `summary.json` |

只执行 `full` 也可以。原轮次加载、预热及完整计时用时约 62.5 分钟。需要独占 GPU，发现其他计算进程时会等待，计时结束时如检测到争用会整对重测。避免在同一 GPU 上同时运行其他任务。

中断后用 `bash gb10/reproduce.sh full --resume` 继续。每对先写选位数组、再写 JSON 完成标记。续跑检查代码、依赖、环境和样本一致性。再次独立计时可以使用 `bash gb10/reproduce.sh full --out outputs/gb10-repeat`。如需更换目录，设置 `GB10_ROOT` 和 `GB10_PYTHON`，或传入 `--annotations`、`--rgb`、`--model`、`--lock`。

## 应复核的结果

下表来自原始 540 题计时，单位为毫秒。均值比为 B 的均值除以 D 的均值。

| 方案 | 答对 | 准确率 | ViT | Prefill | TTFT | 端到端均值 | 端到端 P95 |
|---|---:|---:|---:|---:|---:|---:|---:|
| B | 349/540 | 64.63% | 1,691.2 | 1,075.2 | 2,924.3 | 3,277.6 | 3,735.0 |
| D | 348/540 | 64.44% | 1,691.2 | 938.4 | 2,787.1 | 3,115.2 | 3,595.0 |

- D 相对 B 的 Prefill 加速为 **1.1458×**，TTFT 加速为 **1.0492×**，端到端加速为 **1.0521×**。端到端平均节省 162.40 ms，P95 降低 140.01 ms。两组输出长度相同的 508 题平均节省 138.86 ms。
- 537 题的选项相同。D 少答对 1 题，另 2 题从一个错误选项变成另一个。分析脚本报告更正、退化、错误选项改变和生成长度相同的子集。
- 本实验比较相同执行优化下两种保留深度的差异。该倍数的分母是 D 的实测耗时，分子是 B 的实测耗时。它不能衡量相对原生模型的加速，也不能单独归因于 CUDA Graph 或 KV 预分配。
- 分组结果覆盖时长、领域、任务、样本来源与先运行的方案。按视频在时长和折号组成的 6 个分层内进行 20,000 次配对 bootstrap。完整结果的平均端到端节省区间为 152.99–172.30 ms。硬件频率、温度和系统负载仍会导致不同轮次波动。

## 实际执行了什么

1. **固定输入。** [design.json](assets/design.json) 保留原始题号、折号、每题 B/D 顺序和预热题号。B、D 各先运行 270 次。两道额外预热题不参与计分。32 帧通过处理器合并成 16 个时间单元。每次请求从同一份主机 RGB 独立重新运行处理器和模型。
2. **按网格捕获 ViT。** [VisionPlan](execution.py) 在独立流上预热并捕获完整视觉编码器，固定位置插值、旋转编码和缓冲区。每次回放前拷入当次新像素。五种合并后的空间网格为 20×36、15×27、22×22、14×30、16×40。预热时将输入错位后回放，逐元素核对 eager 输出和三路 DeepStack。缺少任何一张图都会终止正式计时。回放输出会被同形状的下一次请求复写，故只支持串行使用。
3. **保留原有打分成本。** 前 3 层完整计算并保留动态 KV。用第 4 层 Q/K 为视觉位置打分，每个时间单元取 98 个区域代表，再补 98 个位置。原来的[第 3 层探针](probe.py)仍执行向量构建、主机传输和打分。其结果只记录在日志中，B/D 路径由固定设计指定。`probe3.npz` 只有三个长度为 8,217 的数值向量，不含题目、标签或基座参数。
4. **按层保留 KV。** 后 33 层使用预分配的 `[33, 2, 1, 8, 3136 + 1152, 128]` BF16 缓冲区。每层写入实际 K/V，注意力只访问已写入前缀。每道题重新计数，跨题只复用存储空间。为匹配原始分配，另保留了历史 1,568 和 4,704 两个空闲池，三池共 1,658.25 MiB，其中实际使用的 3,136 池为 552.75 MiB。这里的 1,568 位置是 B 的后层有效长度，无需切换池。
5. **固定深度。** 两组第 4–24 层使用同一批 3,136 个视觉位置。第 25–36 层 B 保留 1,568 个代表，D 移除全部视觉位置。始终保留原逻辑位置、文本、时间标记和控制符，前 24 层的 KV 保持可读。后 33 层使用正常的分层前向，捕获范围仅限 ViT。
6. **严格计时。** 在阶段边界同步 CUDA。从已经解码的 RGB 到答案文本，覆盖预处理、H2D、ViT、提示组装、选位、压紧、LLM、贪心生成最多 8 个 token 和文本解码。首个 token 的 `argmax().item()` 回到 CPU 后记录 TTFT。视频读取、FFmpeg、加载、图捕获、预热和审计均在计时区间外。Prefill、TTFT、端到端时间彼此包含，不能相加。

## 在另一台 GB10 上准备输入

建议保留原始 ARM64 GPU 软件栈。验证环境为 Python 3.12.3、驱动 580.159.03、CUDA 13.0、PyTorch 2.12.1+cu130、torchvision 0.27.1+cu130、Transformers 4.57.6、BF16、SDPA、批量 1、CPU 线程数 4。参见[依赖版本](requirements.txt)。先准备匹配 GB10 的 CUDA 版 torch 和 torchvision，再安装余下依赖。脚本核验硬件与核心版本，并拒绝静默退回 eager 的正式测量。

```bash
export GB10_ROOT="$HOME/STC-GB10"
export GB10_PYTHON="$GB10_ROOT/.venv-qwen3-vl/bin/python"
"$GB10_PYTHON" -m pip install -r gb10/requirements.txt
"$GB10_PYTHON" -m gb10.stage --root "$GB10_ROOT" --download
bash gb10/reproduce.sh prepare --ffmpeg /path/to/ffmpeg
bash gb10/reproduce.sh check
bash gb10/reproduce.sh full
```

`--download` 显式启用联网。它使用[固定版本清单](assets/protocol.json)从 Hugging Face 获取 Qwen3-VL-8B-Instruct 和 Video-MME 测试标注及分卷。20 个视频分卷共约 94 GiB，提取所需的 182 个 MP4 约占 18.9 GiB，RGB 缓存约占 13.5 GiB，另需模型、临时文件和下载缓存空间。请遵守模型和数据集各自的访问条款。已有分卷可省略 `--download` 并指定 `--archives`，模型与标注需已在本机。

`prepare` 使用 FFmpeg 8.0.1 和[原始帧清单](assets/frames.json)中的帧号、帧率及总帧数，按原方式顺序解码成 RGB24。读取旧版 `rgb_records` 和 `rgb_cache` 或新版按视频 ID 命名的 NPY 均可。校验每个 MP4 和 RGB 像素摘要，避免因解码器差异改变输入。若已有原始 RGB 缓存，直接跳过下载与解码。

## 独立审计

`run.json` 固定环境和代码摘要，`runtime.json` 包含五张图、预热与 KV 内存，`measure/` 保存逐对记录和分数，`done.json` 记录本次进程耗时和峰值分配。汇总阶段才将正确答案与模型输出关联。`summary.json` 中的 `mismatches` 分别列出提示、分数、代表位置、中层位置和两组输出与历史记录不一致的题号。输出摘要联合检查完整 token 序列、首步 A–D logits 和提取的选项。历史记录只在测量后对比，不向推理提供选位或答案。

```bash
"$GB10_PYTHON" -m gb10.report outputs/gb10-full \
  --annotations "$GB10_ROOT/data/VideoMME_full32_20261105/test.parquet" --strict
```

也可把第一个参数换成原始的 `paired_bd540_20261217` 目录并追加 `--write-to outputs/gb10-archive`，只复核已经完成的请求。统计会从原始分数独立重建掩码，检查各层有效长度和计时恒等式。`--strict` 遇到历史摘要差异时返回非零状态，延迟不做逐毫秒相等判断。

## 本次移植的验证范围

- 原始 540 对归档通过全部输入、掩码和输出检查，七类统计结果均与原版程序一致。
- 在实际 GB10 上重新加载 8B 权重完成 8 道回归题，五张图全部通过校验。16 次生成的 token、首步四项 logits 和提取选项与原始记录一致。该组包括三道历史分歧题，不能据其估计总体准确率。
- 移植验证没有重新计时完整的 540 对。上表来自历史实测。网络下载路径未重新传输整个数据集，已在本地核对 182 个源视频、182 份 RGB、单个分卷成员提取及一个视频的重解码。
