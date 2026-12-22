"""Audit a completed hardware run or the original historical measure/ directory."""

import argparse
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

import numpy as np

from .inputs import ASSETS, SMOKE, annotations, canonical, extract, load, protocol, require, write
from .statistics import compare, recover

CHECKS = ("prompt", "scores", "anchors", "wide", "B_output", "D_output")


def array_digest(x):
    return sha256(x.tobytes()).hexdigest()


def verify_timing(record):
    def eq(total, *parts):
        values = [record[k + "_ms"] for k in parts]
        require(all(v >= 0 and np.isfinite(v) for v in values), "invalid duration")
        require(
            abs(record[total + "_ms"] - sum(values)) < 1e-5, f"{total} does not match stage times"
        )

    eq("prefill", "prefix", "allocation_compact", "deep")
    eq("first_logits", "preprocess", "vit", "pack", "prefill")
    eq("complete", "first_logits", "decode")
    require(
        0 < record["first_logits_ms"] <= record["ttft_ms"] <= record["complete_ms"], "invalid TTFT"
    )


def verify_record(rec, pack, sample, meta, design_hash):
    """Reconstruct both masks from raw scores, independently of the PyTorch selector."""
    q = sample["qid"]
    require(
        rec["sample"] == sample and rec["design_sha256"] == design_hash, f"panel mismatch at {q}"
    )
    require(
        rec["rgb_hash"] == meta["rgb_sha256"]
        and rec["frames"] == meta["frame_ids"]
        and rec["total_frames"] == meta["frame_count"]
        and rec["fps"] == meta["fps"],
        f"input changed at {q}",
    )
    records = rec["records"]
    require(
        list(records) == sample["order"] and set(records) == {"B", "D"}, f"wrong pair order at {q}"
    )
    t, h, w = sample["grid"]
    scores = pack["scores"]
    require(
        t == 16
        and scores.shape == (16, h * w // 4)
        and np.isfinite(scores).all()
        and np.min(scores) >= 0,
        f"invalid scores at {q}",
    )
    anchors, wide = recover(scores, h // 2, w // 2)
    for key, x in (("anchors", anchors), ("wide", wide)):
        require(np.array_equal(pack[key], x), f"wrong {key} mask at {q}")
    audit = [
        records["B"]["input_hash"],
        array_digest(scores),
        array_digest(anchors),
        array_digest(wide),
    ]
    for arm in "BD":
        r = records[arm]
        require(
            r["arm"] == arm
            and r["id"] == sample["id"]
            and r["video_id"] == sample["video_id"]
            and r["grid"] == sample["grid"]
            and r["backend"] == "graph",
            f"invalid source or backend at {q}",
        )
        require(
            [r[k] for k in ("input_hash", "scores_hash", "anchors_hash", "selected_sha256")]
            == audit[:4],
            f"incorrect paired mask digest at {q}",
        )
        require(
            all(r[k] == records["B"][k] for k in ("text", "score", "would_route_high")),
            f"prefix mismatch at {q}",
        )
        expected = [3136] * 21 + [1568 if arm == "B" else 0] * 12
        require(
            r["visual"] == t * h * w // 4
            and r["counts"] == [196] * 16
            and r["width"] == 3136
            and r["actual_deep_widths"] == expected,
            f"wrong decoder widths at {q}",
        )
        require(
            0 < len(r["tokens"]) <= 8
            and len(r["first_abcd"]) == 4
            and r["prediction"] == extract(r["answer"]),
            f"invalid generation record at {q}",
        )
        verify_timing(r)
        audit.append(canonical([r["tokens"], r["first_abcd"], r["prediction"]]))
    return audit


def analyze(rows, full):
    result = {"all": compare(rows, ci=full)}
    for key in ["duration", "task", "domain", "cohort", "first_arm"]:
        groups = defaultdict(list)
        for row in rows:
            sample = row["sample"]
            value = sample["order"][0] if key == "first_arm" else sample[key]
            groups[value].append(row)
        result[key] = {
            k: compare(v, ci=full and key == "cohort" and k == "new_video")
            for k, v in sorted(groups.items())
        }
    new = [r for r in rows if r["sample"]["cohort"] != "previous48"]
    if new:
        result["new_questions"] = compare(new)
    return result


def table(result):
    p = result["all"]
    full = result["mode"] == "full"
    title = "B/D paired reproduction" if full else "Eight-case regression check"
    lines = ["# " + title, ""]
    if not full:
        lines.extend(
            [
                "These cases include known disagreements and all grid shapes. Do not extrapolate these timings or scores to the full panel.",
                "",
            ]
        )
    lines += [
        f"Matched {p['n']} questions across {p['videos']} videos. Times are in milliseconds from host RGB to decoded answer.",
        "",
        "| Arm | Correct | Accuracy | ViT | Prefill | TTFT | Mean | P95 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in "BD":
        a = p["arms"][arm]
        t = a["times"]
        vals = [t[k]["mean"] for k in ("vit_ms", "prefill_ms", "ttft_ms", "complete_ms")] + [
            t["complete_ms"]["p95"]
        ]
        lines.append(
            f"| {arm} | {a['correct']}/{p['n']} | {a['accuracy_pct']:.2f}% | "
            + " | ".join(f"{x:.1f}" for x in vals)
            + " |"
        )
    lines.extend(
        [
            "",
            f"Choice agreement was {p['paired']['agreement']}/{p['n']}. D minus B accuracy was {p['paired']['delta_accuracy_pp']:+.3f} percentage points.",
            "",
        ]
    )
    lines += [
        "| Paired metric | Mean B / D | Mean savings (B − D) | Reduction | P95(B) − P95(D) |",
        "|---|---:|---:|---:|---:|",
    ]
    for key in ("prefill_ms", "ttft_ms", "complete_ms"):
        e = p["paired"]["times"][key]
        lines.append(
            f"| {key} | {e['speedup']:.4f}× | {e['saved_ms']:.2f} | {e['reduction_pct']:.2f}% | {e['p95_saved_ms']:.2f} |"
        )
    if full:
        historical = load(ASSETS / "baseline.json")
        lines += [
            "",
            "## Comparison with the recorded GB10 run",
            "",
            "| Arm | Change in correct count | Mean latency change (ms) | P95 change (ms) |",
            "|---|---:|---:|---:|",
        ]
        for arm in "BD":
            a = p["arms"][arm]
            old = historical["arms"][arm]
            diffs = [
                a["times"]["complete_ms"][k] - old["times"]["complete_ms"][k]
                for k in ("mean", "p95")
            ]
            lines.append(
                f"| {arm} | {a['correct'] - old['correct']:+d} | {diffs[0]:+.1f} | {diffs[1]:+.1f} |"
            )
        lo, hi = p["paired"]["bootstrap_95"]["complete_ms"]
        lines += [
            "",
            f"The paired 95% bootstrap interval for mean end-to-end savings is [{lo:.2f}, {hi:.2f}] ms. The sampling unit is a video within its duration and fold.",
        ]
    lines += ["", "## Exact historical checks", ""]
    for key, bad in result["mismatches"].items():
        lines.append(f"- {key} matched on {p['n'] - len(bad)}/{p['n']} questions.")
    return "\n".join(lines) + "\n"


def report(folder, annotation_path, output=None):
    """Labels and archived output hashes are read only by postprocessing."""
    if not __debug__:
        raise RuntimeError("run without -O to keep numerical assertions enabled")
    cfg, design, frames = protocol()
    source = folder / "measure"
    if (folder / "run.json").exists():
        run = load(folder / "run.json")
        require(run["mode"] in ("smoke", "full"), "unknown run type")
        full = run["mode"] == "full"
        indices = list(range(540)) if full else list(SMOKE)
        require(
            run["indices"] == indices and run["design_sha256"] == cfg["design_sha256"],
            "run metadata mismatch",
        )
    else:
        require(
            output is not None, "archive mode requires --write-to to keep original files intact"
        )
        full = True
        indices = list(range(540))
    require(
        {p.name for p in source.glob("*.json")} == {f"{i:03}.json" for i in indices},
        "missing or extraneous pairs, resume the original mode before reporting",
    )
    _, targets = annotations(annotation_path, cfg, design)
    refs = load(ASSETS / "checksums.json")
    mismatches = {key: [] for key in CHECKS}
    rows = []
    for i in indices:
        item = design["samples"][i]
        path = source / f"{i:03}.json"
        rec = load(path)
        q = item["qid"]
        with np.load(path.with_suffix(".npz"), allow_pickle=False) as pack:
            hashes = verify_record(rec, pack, item, frames[item["video_id"]], cfg["design_sha256"])
        for key, actual, expected in zip(CHECKS, hashes, refs[q], strict=True):
            if actual != expected:
                mismatches[key].append(q)
        rec["target"] = targets[q]
        rows.append(rec)
    result = analyze(rows, full)
    result.update(mode="full" if full else "smoke", mismatches=mismatches)
    output = output or folder
    output.mkdir(exist_ok=True, parents=True)
    write(output / "summary.json", result)
    (output / "report.md").write_text(table(result), encoding="utf-8")
    print(table(result), flush=True)
    if any(mismatches.values()):
        print(
            "Historical outputs differ. Inspect mismatches in summary.json before claiming parity."
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--annotations", required=True, type=Path)
    parser.add_argument(
        "--write-to", type=Path, help="separate report directory, required for legacy archives"
    )
    parser.add_argument(
        "--strict", action="store_true", help="exit nonzero on any historical digest mismatch"
    )
    args = parser.parse_args()
    result = report(args.folder, args.annotations, args.write_to)
    if args.strict and any(result["mismatches"].values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
