"""Optional staging from the pinned Qwen and Video-MME releases on a fresh GB10.

Network access is opt-in. Existing files are checked and never overwritten.
The original machine already has the inputs and can skip this step.
"""

import argparse
import shutil
import tempfile
import zipfile
from pathlib import Path

from .inputs import check_model, protocol, require, verify_file


def download(repo, revision, name, kind, output, enabled):
    path = output / name
    if path.is_file():
        return path
    if not enabled:
        raise FileNotFoundError(f"Supply {path} or allow pinned downloads with --download")
    from huggingface_hub import hf_hub_download

    return Path(
        hf_hub_download(
            repo_id=repo, repo_type=kind, revision=revision, filename=name, local_dir=output
        )
    )


def unpack(archive, target, missing, manifest):
    """Stream exactly the required MP4 members to controlled paths and verify before publishing."""
    with zipfile.ZipFile(archive) as stream:
        for item in stream.infolist():
            name = Path(item.filename)
            vid = name.stem
            if name.suffix != ".mp4" or vid not in missing:
                continue
            path = target / f"{vid}.mp4"
            require(not path.exists(), f"refusing to replace {path}")
            with tempfile.TemporaryDirectory(dir=target) as tmp:
                temp = Path(tmp) / "video.mp4"
                with stream.open(item) as source, temp.open("wb") as dest:
                    shutil.copyfileobj(source, dest, length=8 * 1024 * 1024)
                verify_file(temp, manifest[vid]["video_sha256"])
                temp.rename(path)
            missing.remove(vid)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument(
        "--download",
        action="store_true",
        help="download missing model, annotations and video archives (large)",
    )
    parser.add_argument("--archives", type=Path, help="local directory of videos_chunked_*.zip")
    args = parser.parse_args()
    cfg, _, frames = protocol()
    model = cfg["model"]
    dest = args.root / "model_zoo/Qwen3-VL-8B-Instruct"
    for name in [*model["metadata"], *model["weights"]]:
        download(model["repository"], model["revision"], name, "model", dest, args.download)
    check_model(dest, cfg)
    dataset = cfg["dataset"]
    home = args.root / "data/VideoMME_full32_20261105"
    ann = home / "test.parquet"
    if not ann.exists():
        parquet = download(
            dataset["repo"],
            dataset["revision"],
            "videomme/test-00000-of-00001.parquet",
            "dataset",
            home,
            args.download,
        )
        verify_file(parquet, cfg["parquet_sha256"])
        with parquet.open("rb") as src, ann.open("xb") as dst:
            shutil.copyfileobj(src, dst)
    verify_file(ann, cfg["parquet_sha256"])
    archives = args.archives or home / "archives"
    videos = home / "src_videos"
    videos.mkdir(exist_ok=True, parents=True)
    missing = set(frames)
    for vid in frames:
        video = videos / f"{vid}.mp4"
        if video.is_file():
            verify_file(video, frames[vid]["video_sha256"])
            missing.remove(vid)
    for i in range(1, 21):
        if not missing:
            break
        name = f"videos_chunked_{i:02d}.zip"
        archive = download(
            dataset["repo"], dataset["revision"], name, "dataset", archives, args.download
        )
        unpack(archive, videos, missing, frames)
        print(f"Checked archive {i}/20, {len(missing)} videos remaining", flush=True)
    require(not missing, f"incomplete set of videos, {len(missing)} missing")
    print("Model, annotation file and all 182 MP4s verified. Next, run gb10.run prepare.")


if __name__ == "__main__":
    main()
