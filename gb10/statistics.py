"""Original paired statistics, stratified by duration and fold at the video level."""

from collections import Counter, defaultdict

import numpy as np

TIMES = [
    "preprocess_ms",
    "vit_ms",
    "pack_ms",
    "prefix_ms",
    "allocation_compact_ms",
    "deep_ms",
    "prefill_ms",
    "first_logits_ms",
    "ttft_ms",
    "decode_ms",
    "post_first_ms",
    "complete_ms",
]


def values(rows, m, k):
    if k == "post_first_ms":
        return values(rows, m, "complete_ms") - values(rows, m, "ttft_ms")
    return np.array([a["records"][m][k] for a in rows])


def lengths(rows, m):
    return np.array([len(a["records"][m]["tokens"]) for a in rows])


def rowids(rows, mask):
    return [r["sample"]["qid"] for r, v in zip(rows, mask) if v]


def stats(x):
    q = np.percentile(x, [50, 90, 95, 99])
    return dict(
        mean=float(np.mean(x)), p50=float(q[0]), p90=float(q[1]), p95=float(q[2]), p99=float(q[3])
    )


def requests(rows, m):
    y = np.array([a["target"] for a in rows])
    pred = values(rows, m, "prediction")
    ok = pred == y
    times = {key: stats(values(rows, m, key)) for key in TIMES}
    n = lengths(rows, m)
    return dict(
        correct=int(ok.sum()),
        accuracy_pct=float(ok.mean() * 100),
        invalid=rowids(rows, [p not in list("ABCD") for p in pred]),
        mean_token_count=float(n.mean()),
        total_tokens=int(n.sum()),
        times=times,
        serial_questions_per_minute=60000 / times["complete_ms"]["mean"],
        serial_total_s=float(values(rows, m, "complete_ms").sum() / 1000),
    )


def video_uncertainty(rows):
    # Six strata of duration x fold. Resample videos within strata, taking all questions together.
    by = defaultdict(lambda: defaultdict(list))
    for i, r in enumerate(rows):
        z = r["sample"]
        by[z["duration"], z["fold"]][z["video_id"]].append(i)
    groups = [np.array(list(v.values())) for _, v in sorted(by.items())]
    assert len(groups) == 6 and all(z.shape[1] == 3 for z in groups)
    rng = np.random.default_rng(20261217540)
    y = np.array([a["target"] for a in rows])
    b = (values(rows, "B", "prediction") == y).astype(int)
    d = (values(rows, "D", "prediction") == y).astype(int)
    delta = d - b
    diffs = {
        k: values(rows, "B", k) - values(rows, "D", k)
        for k in ["prefill_ms", "ttft_ms", "complete_ms", "deep_ms", "vit_ms", "decode_ms"]
    }
    diffs.update(delta_pp=100 * delta, accuracy_B_pct=100 * b, accuracy_D_pct=100 * d)
    sims = defaultdict(list)
    for _ in range(40):
        i = np.concatenate(
            [g[rng.integers(0, len(g), size=(500, len(g)))].reshape(500, -1) for g in groups],
            axis=1,
        )
        for k, v in diffs.items():
            sims[k].extend(v[i].mean(axis=1))
        for k in ("complete_ms", "ttft_ms", "prefill_ms"):
            X = values(rows, "B", k)[i]
            Y = values(rows, "D", k)[i]
            sims["p95_saved_" + k].extend(
                np.percentile(X, 95, axis=1) - np.percentile(Y, 95, axis=1)
            )
            sims["speedup_" + k].extend(X.mean(1) / Y.mean(1))
    # Exact sign test of the net change, exchanging labels independently per video.
    effects = [int(delta[q].sum()) for g in groups for q in g]
    counts = Counter({0: 1})
    for v in effects:
        if v == 0:
            continue
        nxt = Counter()
        for z, n in counts.items():
            nxt[z + v] += n
            nxt[z - v] += n
        counts = nxt
    p = sum(n for z, n in counts.items() if abs(z) >= abs(sum(effects))) / sum(counts.values())
    return dict(
        bootstrap_95={k: np.percentile(v, [2.5, 97.5]).tolist() for k, v in sims.items()},
        video_swap_two_sided_p=p,
        net_question_change_per_video=dict(Counter(effects)),
    )


def compare(rows, ci=False):
    n = len(rows)
    assert n > 0
    a = {m: requests(rows, m) for m in "BD"}
    y = np.array([r["target"] for r in rows])
    bp = values(rows, "B", "prediction")
    dp = values(rows, "D", "prediction")
    b = bp == y
    d = dp == y
    f = bp == dp
    same = lengths(rows, "B") == lengths(rows, "D")
    ident = np.array([r["records"]["B"]["tokens"] == r["records"]["D"]["tokens"] for r in rows])
    pair = dict(
        B_only=rowids(rows, b & ~d),
        D_only=rowids(rows, d & ~b),
        both_wrong_changed=rowids(rows, ~b & ~d & ~f),
        both_right=int((b & d).sum()),
        both_wrong=int((~b & ~d).sum()),
        changed=rowids(rows, ~f),
        agreement=int(f.sum()),
        delta_correct=int(d.sum() - b.sum()),
        delta_accuracy_pp=float(100 * (d.sum() - b.sum()) / n),
        same_length=int(same.sum()),
        same_tokens=int(ident.sum()),
        times={},
    )
    for k in TIMES:
        x = values(rows, "B", k)
        z = values(rows, "D", k)
        v = x - z
        pair["times"][k] = dict(
            saved_ms=float(v.mean()),
            reduction_pct=float(v.mean() / x.mean() * 100),
            paired_median_saved_ms=float(np.median(v)),
            speedup=float(x.mean() / z.mean()),
            D_faster=int((v > 0).sum()),
            p95_saved_ms=float(np.percentile(x, 95) - np.percentile(z, 95)),
            same_length_saved_ms=float(v[same].mean()) if same.any() else None,
            identical_saved_ms=float(v[ident].mean()) if ident.any() else None,
        )
    pair["same_length_times"] = (
        {m: stats(values(rows, m, "complete_ms")[same]) for m in "BD"} if same.any() else {}
    )
    if ci:
        pair.update(video_uncertainty(rows))
    return dict(n=n, videos=len({x["sample"]["video_id"] for x in rows}), arms=a, paired=pair)


def recover(s, h, w):
    # Peak query attention in every spatial tile in each time unit.
    grid = np.arange(h * w).reshape(h, w)
    rows, cols = (7, 14) if w >= h else (14, 7)
    tiles = [
        t.flatten()
        for band in np.array_split(grid, rows, axis=0)
        for t in np.array_split(band, cols, axis=1)
    ]
    if min(map(len, tiles)) < 2:
        grid[1::2] = grid[1::2, ::-1]
        tiles = np.array_split(grid.reshape(-1), 98)
    assert len(tiles) == 98 and s.shape == (16, h * w)
    anchor = []
    large = []
    for i, z in enumerate(s):
        a = np.array([t[np.argmax(z[t])] for t in tiles])
        remaining = np.setdiff1d(np.arange(h * w), a)
        r = remaining[np.argsort(-z[remaining], kind="stable")]
        anchor.extend(a + i * h * w)
        large.extend(np.r_[a, r[:98]] + i * h * w)
    return [np.sort(np.asarray(x, dtype=np.int64)) for x in (anchor, large)]
