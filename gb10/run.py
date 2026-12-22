"""Paired GB10 experiment. Run from the checkout with python -m gb10.run --help."""

import argparse
import fcntl
import os
import platform
import subprocess
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np

from .inputs import (
    ASSETS,
    SMOKE,
    add_inputs,
    annotations,
    check_model,
    digest,
    extract,
    load,
    load_rgb,
    prepare_cache,
    protocol,
    read_frames,
    require,
    resolve,
    write,
)


def other_jobs():
    output = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"], text=True
    )
    return [pid for pid in output.split() if pid.isdigit() and int(pid) != os.getpid()]


def wait_idle():
    while other_jobs():
        time.sleep(5)


def load_model(path):
    import torch
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    torch.set_num_threads(4)
    processor = AutoProcessor.from_pretrained(path, local_files_only=True)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        path,
        dtype=torch.bfloat16,
        device_map={"": 0},
        attn_implementation="sdpa",
        local_files_only=True,
    ).eval()
    require(
        processor.tokenizer.convert_tokens_to_ids(list("ABCD")) == [32, 33, 34, 35],
        "unexpected tokenizer",
    )
    require(len(model.model.language_model.layers) == 36, "expected the 36-layer decoder")
    return processor, model


def environment():
    import torch

    require(
        torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
        "BF16-capable CUDA is required",
    )
    packages = {
        name: version(name)
        for name in (
            "torch",
            "torchvision",
            "transformers",
            "numpy",
            "accelerate",
            "tokenizers",
            "safetensors",
            "pillow",
        )
    }
    require(packages["transformers"] == "4.57.6", "install Transformers 4.57.6")
    gpu = torch.cuda.get_device_name(0)
    require("GB10" in gpu, "this benchmark targets NVIDIA GB10")
    require(str(torch.__version__) == "2.12.1+cu130", "the recorded run uses torch 2.12.1+cu130")
    driver = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True
    ).strip()
    return dict(
        gpu=gpu,
        driver=driver,
        cuda=torch.version.cuda,
        packages=packages,
        python=platform.python_version(),
        dtype="bfloat16",
        attention="sdpa",
        threads=4,
    )


def sources():
    folder = Path(__file__).parent
    return {
        n: digest(folder / n)
        for n in [
            "run.py",
            "inputs.py",
            "probe.py",
            "execution.py",
            "request.py",
            "assets/protocol.json",
        ]
    }


def check_pair(pair, item):
    b = pair["B"]
    require(b["grid"] == item["grid"], "unexpected video grid")
    for arm, r in pair.items():
        require(
            r["arm"] == arm and all(r[k] == item[k] for k in ("id", "video_id")),
            "wrong question or arm",
        )
        for key in (
            "score",
            "would_route_high",
            "scores_hash",
            "anchors_hash",
            "selected_sha256",
            "input_hash",
            "visual",
            "text",
            "grid",
        ):
            require(r[key] == b[key], f"paired inputs or masks differ in {key}")
        require(r["backend"] == "graph", "eager fallback cannot be reported as graph timing")


def save_pair(out, index, item, pair, meta, rgb_hash, design_hash):
    """Commit the array bundle first. JSON is the completion marker for a whole pair."""
    check_pair(pair, item)
    scores, anchors, wide = pair["B"]["audit"]
    for r in pair.values():
        del r["audit"]
        r["prediction"] = extract(r["answer"])
    stem = out / f"{index:03d}"
    tmp = stem.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, scores=scores, anchors=anchors, wide=wide)
    tmp.replace(stem.with_suffix(".npz"))
    write(
        stem.with_suffix(".json"),
        dict(
            sample=item,
            records=pair,
            frames=[int(x) for x in meta.frames_indices],
            fps=float(meta.fps),
            total_frames=int(meta.total_num_frames),
            rgb_hash=rgb_hash,
            design_sha256=design_hash,
        ),
    )


def measure(args, cfg, design, frames, prompts, indices):
    import torch

    from .execution import create_optimizer
    from .request import Routed, prepare, request, sha

    output = args.out
    out = output / "measure"
    env = environment()
    signature = dict(
        mode=args.mode,
        indices=indices,
        design_sha256=cfg["design_sha256"],
        environment=env,
        sources=sources(),
    )
    signature_path = output / "run.json"
    if signature_path.exists():
        require(
            args.resume,
            "output already exists, use --resume with the same mode or choose a new directory",
        )
        require(
            load(signature_path) == signature,
            "environment, source code or panel changed since the previous run",
        )
    else:
        require(not output.exists() or not any(output.iterdir()), "choose a fresh output directory")
        output.mkdir(exist_ok=True, parents=True)
        write(signature_path, signature)
    out.mkdir(exist_ok=True)
    pending = []
    for i in indices:
        path = out / f"{i:03}.json"
        if path.exists():
            rec = load(path)
            require(
                rec["sample"] == design["samples"][i]
                and rec["design_sha256"] == cfg["design_sha256"],
                "incompatible pair",
            )
            require(path.with_suffix(".npz").is_file(), "missing recorded mask bundle")
            check_pair(rec["records"], rec["sample"])
        else:
            pending.append(i)
    if not pending:
        print("All paired requests already recorded. Rebuilding the report.")
        return
    with np.load(ASSETS / "probe3.npz", allow_pickle=False) as packed:
        probe = dict(packed)

    def inputs(q):
        v = prompts[q]["video_id"]
        return load_rgb(args.rgb, v, frames[v])

    wait_idle()
    started = time.monotonic()
    print("Loading Qwen3-VL-8B-Instruct in BF16", flush=True)
    proc, model = load_model(args.model)
    eng = Routed(model)
    opt = create_optimizer(model)
    for q in design["grid_warm_ids"]:
        rgb, meta = inputs(q)
        inp = prepare(proc, rgb, meta, prompts[q])
        px = inp.pixel_values_videos.to(device=model.device, dtype=model.dtype)
        opt.warm(px, inp.video_grid_thw)
        key = tuple(inp.video_grid_thw[0].tolist())
        require(opt.plans[key].graph is not None, "ViT graph capture failed")
        print("Captured and checked", key, flush=True)
    require(len(opt.plans) == 5, "missing vision plans")

    def call(m, q, rgb, meta):
        return request(eng, proc, opt, probe, cfg["cutoffs"], prompts[q], rgb, meta, m)

    checks = []
    for j, arm in enumerate(("B", "D", "D", "B")):
        q = design["warm_ids"][j % 2]
        rgb, meta = inputs(q)
        a = call(arm, q, rgb, meta)
        checks.append([q, arm, a["actual_deep_widths"], a["counts"]])
    runtime = dict(
        ready_s=time.monotonic() - started,
        grids=list(opt.plans),
        checks=checks,
        kv_bytes_by_pool={str(k): v.nbytes for k, v in opt.arena.pools.items()},
        **env,
    )
    write(output / "runtime.json", runtime)
    print(
        f"Warm-up finished after {runtime['ready_s']:.1f} s. Measuring {len(pending)} pairs.",
        flush=True,
    )
    retries = 0
    for j, i in enumerate(pending):
        item = design["samples"][i]
        q = item["id"]
        rgb, meta = inputs(q)
        before = sha(rgb)
        while True:
            wait_idle()
            pair = {m: call(m, q, rgb, meta) for m in item["order"]}
            if not other_jobs():
                break
            retries += 1
            print(f"GPU contention, repeating both arms for {item['qid']}", flush=True)
        require(sha(rgb) == before, "input pixels mutated during measurement")
        save_pair(out, i, item, pair, meta, before, cfg["design_sha256"])
        print(
            f"{j + 1}/{len(pending)} {item['qid']} complete ms B/D",
            [round(pair[m]["complete_ms"], 1) for m in "BD"],
            flush=True,
        )
    write(
        output / "done.json",
        dict(
            questions=len(indices),
            new_pairs=len(pending),
            contention_retries=retries,
            current_session_seconds=time.monotonic() - started,
            peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["prepare", "check", "smoke", "full"])
    add_inputs(parser)
    parser.add_argument("--out", type=Path, help="new result directory for smoke or full")
    parser.add_argument(
        "--resume", action="store_true", help="resume intact pairs in the same output directory"
    )
    parser.add_argument("--lock", type=Path, help="GPU lock shared with other experiments")
    args = resolve(parser.parse_args())
    if not __debug__:
        parser.error("do not disable verification with python -O")
    if args.mode in ("smoke", "full") and args.out is None:
        parser.error("--out is required for measurement")
    cfg, design, frames = protocol()
    if args.mode == "prepare":
        prepare_cache(args.videos, args.rgb, frames, args.ffmpeg)
        return
    prompts, _ = annotations(args.annotations, cfg, design)
    print("Verified 542 annotation rows. Checking model files.", flush=True)
    check_model(args.model, cfg)
    if args.mode == "check":
        for vid, meta in frames.items():
            read_frames(args.rgb, vid, meta)
        print("Verified model, 182 RGB inputs, panel, probe and annotations.")
        return
    del _
    import torch

    indices = list(SMOKE) if args.mode == "smoke" else list(range(540))
    lock = args.lock or args.root / "results/gb10_reproduction_20260930/run.lock"
    lock.parent.mkdir(exist_ok=True, parents=True)
    with lock.open("a") as handle, torch.inference_mode():
        fcntl.flock(handle, fcntl.LOCK_EX)
        measure(args, cfg, design, frames, prompts, indices)
    from .report import report

    report(args.out, args.annotations)


if __name__ == "__main__":
    main()
