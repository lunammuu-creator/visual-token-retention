"""Ask independent questions about one local video using a local Qwen3-VL checkpoint."""

import argparse
from pathlib import Path

import numpy as np
import torch
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
from transformers.video_utils import VideoMetadata

from vtr import SCHEDULES, coverage_select, uniform_indices, visual_scores
from vtr.qwen import GENERIC_PROMPT, RetentionRunner


def template(proc, text):
    messages = [
        {
            "role": "user",
            "content": [{"type": "video", "video": "placeholder"}, {"type": "text", "text": text}],
        }
    ]
    return proc.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def prepare_video(proc, frames, meta):
    """Run the video processor once and isolate all tokens through the last vision_end."""
    if frames.shape[0] != 32 or frames.dtype != np.uint8:
        raise ValueError("expected 32 uint8 RGB frames")
    inputs = proc(
        text=template(proc, "Video."),
        videos=[frames],
        video_metadata=[meta],
        do_sample_frames=False,
        return_tensors="pt",
        size=dict(proc.video_processor.size, shortest_edge=32 * 392 * 32**2),
    )
    end = proc.tokenizer.convert_tokens_to_ids("<|vision_end|>")
    last = int((inputs.input_ids[0] == end).nonzero()[-1, 0]) + 1
    return inputs, inputs.input_ids[:, :last]


def suffix_ids(proc, text):
    tail = template(proc, text).split("<|vision_end|>", 1)[1]
    return proc.tokenizer(tail, add_special_tokens=False, return_tensors="pt").input_ids


def read_video(path):
    from decord import VideoReader, cpu

    reader = VideoReader(str(path), ctx=cpu(0), num_threads=2)
    if len(reader) < 32:
        raise ValueError("the video must contain at least 32 frames")
    idx = np.arange(32, dtype=np.int64) * (len(reader) - 1) // 31
    frames = reader.get_batch(idx).asnumpy()
    meta = VideoMetadata(
        total_num_frames=len(reader), fps=reader.get_avg_fps(), frames_indices=idx.tolist()
    )
    return frames, meta


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument(
        "--model", required=True, type=Path, help="local Qwen3-VL-8B-Instruct directory"
    )
    parser.add_argument(
        "--question", action="append", required=True, help="repeat for more questions"
    )
    parser.add_argument("--arm", choices=SCHEDULES, default="D")
    parser.add_argument(
        "--selector", choices=["target", "generic", "first", "visual", "uniform"], default="target"
    )
    parser.add_argument(
        "--share", action="store_true", help="reuse prefix KV with a fixed generic mask or native"
    )
    parser.add_argument("--max-new-tokens", type=int, default=8)
    args = parser.parse_args()
    if not args.video.is_file() or not args.model.is_dir():
        parser.error("supply an existing video file and checkpoint directory")
    if args.arm == "native" and args.selector != "target":
        parser.error("native has no selection step, omit --selector")
    if args.share and args.arm != "native" and args.selector != "generic":
        parser.error("compressed prefix sharing requires --selector generic")
    if args.selector == "uniform" and args.arm in ("B", "E"):
        parser.error("the uniform sampler does not produce regional anchors for B or E")
    if args.max_new_tokens < 1:
        parser.error("max-new-tokens must be positive")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        parser.error("the 8B example requires one CUDA device with BF16 support")
    proc = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    inputs, prefix = prepare_video(proc, *read_video(args.video))
    model = (
        Qwen3VLForConditionalGeneration.from_pretrained(
            args.model, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa"
        )
        .to("cuda")
        .eval()
    )
    runner = RetentionRunner(model)
    video = runner.encode(inputs.pixel_values_videos, inputs.video_grid_thw)
    del inputs
    t, h, w = video.grid
    if t != 16:
        raise ValueError("expected 16 temporal units after processing")
    print(f"Merged grid = {t} x {h} x {w}, schedule = {args.arm}")
    questions = [suffix_ids(proc, q) for q in args.question]
    generic = torch.cat((prefix, suffix_ids(proc, GENERIC_PROMPT)), dim=1)
    selection = shared = None
    if args.share:
        capacity = max(q.shape[1] for q in questions) + args.max_new_tokens
        shared = runner.build_prefix(video, generic, args.arm, tail=capacity)
        print(f"Reserved KV = {shared.slab_bytes / 2**20:.1f} MiB")
        del video
    elif args.selector == "generic":
        selection = runner.select(video, generic)
    elif args.selector == "visual":
        scores = visual_scores(video.features.view(t, h * w, -1))
        selection = coverage_select(scores, h, w)
    elif args.selector == "uniform":
        selection = uniform_indices(t, h, w, device=runner.device)

    for i, suffix in enumerate(questions):
        if shared is not None:
            state = runner.resume(shared, suffix)
        else:
            state = runner.prefill(video, torch.cat((prefix, suffix), dim=1), args.arm, selection)
        if args.selector == "first" and i == 0:
            selection = state.selection
        ids = runner.generate(state, args.max_new_tokens)
        print(
            f"Q{i + 1} {args.question[i]}\nA{i + 1} {proc.decode(ids, skip_special_tokens=True).strip()}"
        )
        del state


if __name__ == "__main__":
    main()
