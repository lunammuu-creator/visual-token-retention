"""Frozen video, question, and model inputs for the B/D paired benchmark."""

import hashlib
import json
import re
import subprocess
from pathlib import Path

import numpy as np

ASSETS = Path(__file__).resolve().parent / "assets"
# Five grid representatives and the three cases that changed choice originally.
# These are regression tests; do not estimate accuracy or speed from them.
SMOKE = (0, 4, 8, 63, 66, 68, 344, 502)
FIELDS = ("id", "qid", "video_id", "question", "options", "gt")


def read(path):
    return Path(path).read_text(encoding="utf-8")


def load(path):
    return json.loads(read(path))


def write(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8"
    )
    tmp.replace(path)


def digest(path):
    with Path(path).open("rb") as stream:
        if hasattr(hashlib, "file_digest"):
            return hashlib.file_digest(stream, "sha256").hexdigest()
        hasher = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(block)
        return hasher.hexdigest()


def canonical(x):
    return hashlib.sha256(
        json.dumps(x, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    ).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_file(path, expected):
    require(digest(path) == expected, f"SHA-256 mismatch for {path}")


def protocol():
    cfg = load(ASSETS / "protocol.json")
    verify_file(ASSETS / "design.json", cfg["design_sha256"])
    verify_file(ASSETS / "frames.json", cfg["frames_sha256"])
    design = load(ASSETS / "design.json")
    verify_file(ASSETS / "probe3.npz", design["hashes"]["early_20261217/probe3.npz"])
    frames = load(ASSETS / "frames.json")
    samples = design["samples"]
    require(
        len(samples) == len({a["qid"] for a in samples}) == 540 and len(frames) == 182,
        "invalid panel size",
    )
    require(len({tuple(a["grid"]) for a in samples}) == 5, "expected five video shapes")
    require(sum(a["order"] == ["B", "D"] for a in samples) == 270, "unbalanced crossover")
    return cfg, design, frames


def annotations(path, cfg, design):
    """Verify all panel inputs in frozen order. Return label-free prompts separately."""
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq

        data = pq.read_table(path).to_pylist()
        rows = []
        for i, a in enumerate(sorted(data, key=lambda r: r["question_id"])):
            rows.append(
                dict(
                    id=800000 + i,
                    qid=a["question_id"],
                    video_id=a["videoID"],
                    question=a["question"],
                    options=[re.sub(r"^[A-D][.)]\s*", "", s) for s in a["options"]],
                    gt=ord(a["answer"]) - 65,
                )
            )
    else:
        rows = load(path)["all"]
    by_id = {r["id"]: r for r in rows}
    ids = [a["id"] for a in design["samples"]] + design["warm_ids"]
    normalized = [{k: by_id[i][k] for k in FIELDS} for i in ids]
    require(
        canonical(normalized) == cfg["annotations_sha256"],
        "questions, option order or labels differ from frozen panel",
    )
    targets = {r["qid"]: "ABCD"[r.pop("gt")] for r in normalized}
    prompts = {r["id"]: dict(r, video=r["video_id"] + ".mp4") for r in normalized}
    return prompts, targets


def check_model(model, cfg):
    for name, entry in cfg["model"]["weights"].items():
        verify_file(model / name, entry["sha256"])
    for name, h in cfg["model"]["metadata"].items():
        verify_file(model / name, h)


def verify_rgb(frames, meta):
    require(
        frames.dtype == np.uint8 and list(frames.shape) == meta["shape"],
        "RGB shape or dtype differs",
    )
    require(
        hashlib.sha256(memoryview(frames)).hexdigest() == meta["rgb_sha256"],
        "RGB checksum differs. Use the pinned source and FFmpeg build.",
    )


def read_frames(root, video, meta):
    """Accept the historical cache layout and the simpler files produced by prepare."""
    entry = root / "rgb_records" / (video + ".json")
    if entry.exists():
        record = load(entry)
        require(
            all(
                record[k] == meta[k]
                for k in ("frame_ids", "frame_count", "fps", "shape", "rgb_sha256")
            ),
            f"RGB metadata changed for {video}",
        )
        path = root / record["path"]
    else:
        path = root / (video + ".npy")
    frames = np.load(path, allow_pickle=False)
    verify_rgb(frames, meta)
    return frames


def load_rgb(root, video, meta):
    from transformers.video_utils import VideoMetadata

    frames = read_frames(root, video, meta)
    metadata = VideoMetadata(
        total_num_frames=meta["frame_count"],
        fps=meta["fps"],
        frames_indices=list(meta["frame_ids"]),
    )
    return frames, metadata


def decode_video(path, meta, ffmpeg):
    """Use the original final frame IDs, including any corrections for stream metadata."""
    verify_file(path, meta["video_sha256"])
    ids = meta["frame_ids"]
    unique = sorted(set(ids))
    expr = "+".join("eq(n\\," + str(i) + ")" for i in unique)
    command = [
        str(ffmpeg),
        "-hide_banner",
        "-loglevel",
        "error",
        "-threads",
        "2",
        "-i",
        str(path),
        "-an",
        "-sn",
        "-dn",
        "-filter_threads",
        "1",
        "-vf",
        "select=" + expr,
        "-fps_mode",
        "passthrough",
        "-frames:v",
        str(len(unique)),
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "pipe:1",
    ]
    payload = subprocess.run(command, stdout=subprocess.PIPE, check=True, timeout=1800).stdout
    frames = np.frombuffer(payload, dtype=np.uint8).reshape(len(unique), *meta["shape"][1:])
    result = frames[[unique.index(i) for i in ids]]
    verify_rgb(result, meta)
    return result


def prepare_cache(videos, rgb, manifest, ffmpeg):
    rgb.mkdir(parents=True, exist_ok=True)
    for i, (vid, meta) in enumerate(manifest.items(), 1):
        path = rgb / (vid + ".npy")
        if path.exists() or (rgb / "rgb_records" / (vid + ".json")).exists():
            read_frames(rgb, vid, meta)
        else:
            frames = decode_video(videos / (vid + ".mp4"), meta, ffmpeg)
            tmp = path.with_suffix(".tmp.npy")
            np.save(tmp, frames, allow_pickle=False)
            tmp.replace(path)
        print(f"Verified {i}/{len(manifest)} RGB inputs", flush=True)


def extract(answer):
    """Match the pinned Video-MME v1 letter extraction, including joined prefixes."""
    text = answer.strip()
    for phrase in (
        "The best answer is",
        "The correct answer is",
        "The answer is",
        "The answer",
        "The best option isThe correct option is",
        "Best answer:Best option:",
        "Answer:",
        "Option:",
        "The correct answer",
        "The correct option",
    ):
        text = text.replace(phrase, "")
    match = re.search("[ABCD]", text)
    return match[0] if match else None


def add_inputs(parser):
    parser.add_argument("--root", type=Path, required=True, help="local experiment root")
    parser.add_argument(
        "--annotations", type=Path, help="Video-MME test parquet or the original split.json"
    )
    parser.add_argument("--rgb", type=Path, help="directory of cached RGB arrays")
    parser.add_argument("--model", type=Path, help="local Qwen3-VL-8B-Instruct snapshot")
    parser.add_argument("--videos", type=Path, help="directory of source MP4s named by videoID")
    parser.add_argument("--ffmpeg", help="path to FFmpeg 8.0.1")


def resolve(args):
    data = args.root / "data/VideoMME_full32_20261105"
    args.model = args.model or args.root / "model_zoo/Qwen3-VL-8B-Instruct"
    args.rgb = args.rgb or args.root / "results/videomme_full32_20261105"
    args.videos = args.videos or data / "src_videos"
    args.annotations = args.annotations or (
        data / "split.json" if (data / "split.json").is_file() else data / "test.parquet"
    )
    decoder = args.root / ".decoder-env/bin/ffmpeg"
    args.ffmpeg = args.ffmpeg or (str(decoder) if decoder.is_file() else "ffmpeg")
    return args
