"""Rebuild numerical exhibits from the paired records. No model, video download or GPU is required."""

import gzip
import json
import os
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("VTR_DATA_DIR", BASE / "data"))
OUTPUT = Path(os.environ.get("VTR_OUTPUT_DIR", BASE / "outputs"))


def load(name):
    with gzip.open(ROOT / (name + ".json.gz"), "rt") as f:
        return json.load(f)


def native(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    raise TypeError(str(type(x)))


def statwrite(fname, d):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / fname).write_text(json.dumps(d, indent=2, default=native, allow_nan=False) + "\n")


def get(a, key):
    return np.array([r[key] for r in a])


def probs(z):
    z = np.asarray(z, dtype=np.float64)
    w = np.exp(z - z.max(-1, keepdims=True))
    return w / w.sum(-1, keepdims=True)


def tv(a, b):
    return np.abs(probs(get(a, "z")) - probs(get(b, "z"))).sum(-1) * 0.5


def margins(arm):
    z = np.sort(get(arm, "z"), axis=1)
    return z[:, -1] - z[:, -2]


def changes(a, b, y):
    x = get(a, "p")
    w = get(b, "p")
    u = x == y
    v = w == y
    d = x != w
    out = dict(
        before=u.sum(),
        after=v.sum(),
        gained=sum(~u & v),
        lost=sum(u & ~v),
        ww=sum(~u & ~v & d),
        changes=d.sum(),
    )
    if "z" in a[0] and "z" in b[0]:
        dist = tv(a, b)
        tie = (margins(a) == 0) | (margins(b) == 0)
        out.update(
            tv=dist.mean(),
            tv_p95=np.percentile(dist, 95),
            untied_n=(~tie).sum(),
            untied_changed=(d & ~tie).sum(),
        )
    return out


def boot_groups(rows, features):
    # One video is a resampling unit. All contrasts reuse the same draw.
    g = defaultdict(lambda: defaultdict(list))
    for i, r in enumerate(rows):
        g[r["duration"], r["fold"]][r["group"]].append(i)
    names = list(features)
    mat = np.stack(list(features.values()), axis=1)
    rng = np.random.default_rng(20261221)
    boot = np.zeros((20000, len(names)))
    for _, v in sorted(g.items()):
        idx = np.array([v[i] for i in sorted(v)])
        assert idx.shape == (30, 3)
        boot += rng.multinomial(30, np.full(30, 1 / 30), len(boot)) @ mat[idx].sum(1)
    return {
        k: [mat[:, i].mean(), *np.percentile(boot[:, i] / len(rows), [2.5, 97.5])]
        for i, k in enumerate(names)
    }


@lru_cache(None)
def regions(h, w):
    base = np.arange(h * w).reshape(h, w)
    nr, nc = (7, 14) if w >= h else (14, 7)
    parts = [x.ravel() for row in np.array_split(base, nr) for x in np.array_split(row, nc, 1)]
    assert len(parts) == 98 and min(map(len, parts)) >= 2
    return parts


def masks(z, row):
    q = row["q"]
    h, w = row["grid"]
    s = z[q + "_scores"].astype(np.float64)
    assert s.shape == (16, h * w)
    cells = regions(h, w)
    a = np.stack([idx[s[:, idx].argmax(1)] for idx in cells], axis=1)
    is_a = np.zeros_like(s, dtype=bool)
    np.put_along_axis(is_a, a, True, axis=1)
    t = np.argsort(-s, axis=1, kind="stable")[:, :196]
    is_t = np.zeros_like(s, dtype=bool)
    np.put_along_axis(is_t, t, True, axis=1)
    d = np.concatenate(
        (a, np.argsort(np.where(is_a, np.inf, -s), axis=1, kind="stable")[:, :98]), 1
    )
    assert np.array_equal(
        np.sort((d + np.arange(16)[:, None] * s.shape[1]).ravel()), z[q + "_wide"]
    )
    return s, t, d, is_a, is_t


def coverage(rows):
    measures = []
    costs = []
    with np.load(ROOT / "scores.npz") as z:
        for row in rows:
            s, t, d, is_a, is_t = masks(z, row)
            k = 196
            norm = s.sum()
            topmass = s[is_t].sum()
            dm = np.take_along_axis(s, d, axis=1).sum()
            mm = (is_a & ~is_t).sum(1)
            kept = np.take_along_axis(is_t, d, axis=1).sum(1)
            assert np.all(kept == k - mm)
            prices = np.zeros((16, 99))
            for j, m in enumerate(mm):
                give = np.sort(s[j, is_t[j] & ~is_a[j]])[:m]
                take = np.sort(s[j, ~is_t[j] & is_a[j]])[::-1]
                paid = give - take
                assert np.all(paid >= 0) and np.all(np.diff(paid) >= -1e-14)
                prices[j, :m] = paid
                costs.append([int(m), float(100 * paid.sum() / norm)])
            assert abs(prices.sum() - (topmass - dm)) < 1e-10
            # Summarize equal fractions of the available repairs in each time unit.
            # Linear interpolation between adjacent integer costs is for plotting only.
            grid = np.linspace(0.0, 1.0, 101)
            frac = np.stack(
                [
                    np.interp(m * grid, np.arange(99), np.r_[0, np.cumsum(p[:98])])
                    for m, p in zip(mm, prices)
                ]
            )
            g = np.argsort(-s.ravel(), kind="stable")[:3136]
            cell_id = np.zeros(s.shape[1], int)
            for j, c in enumerate(regions(*row["grid"])):
                cell_id[c] = j
            gc = np.unique(98 * (g // s.shape[1]) + cell_id[g % s.shape[1]]).size
            measures.append(
                dict(
                    q=row["q"],
                    top=100 * topmass / norm,
                    score=100 * dm / norm,
                    missing=mm.sum(),
                    top_coverage=100 * (1 - mm.mean() / 98),
                    coverage_cost=100 * frac.sum(0) / norm,
                    global_mass=100 * s.ravel()[g].sum() / norm,
                    global_coverage=100 * gc / 1568,
                )
            )

    def v(k):
        return np.array([a[k] for a in measures])

    cost = v("top") - v("score")
    summary = {
        k: v(k).mean(0)
        for k in [
            "top",
            "score",
            "missing",
            "top_coverage",
            "global_mass",
            "global_coverage",
            "coverage_cost",
        ]
    }
    summary.update(
        quantiles_mass_loss=np.percentile(cost, [5, 50, 95]),
        missing_per_unit=np.percentile(np.array(costs)[:, 0], [0, 5, 50, 95, 100]),
        fraction_with_missing=np.mean(np.array(costs)[:, 0] > 0),
        fraction_cost_last_quarter=1 - summary["coverage_cost"][75] / summary["coverage_cost"][-1],
    )
    return summary, measures


def main():
    r = load("paired")
    y = get(r, "target")
    arm = {
        "B": [a["B"] for a in r],
        "D": [a["D"] for a in r],
        "Native": [dict(p=a["native"]) for a in r],
    }
    arm.update(
        {k: [a["selector"][k] for a in r] for k in ("First", "Generic", "Visual", "Uniform")}
    )
    p = {k: get(v, "p") for k, v in arm.items()}
    assert len(r) == 540 and len({a["group"] for a in r}) == 180
    assert all(
        k == "Native" or np.all(np.array(list("ABCD"))[get(t, "z").argmax(1)] == p[k])
        for k, t in arm.items()
    )
    assert all(
        a["D"]["z"] == a["selector"]["D"]["z"] and a["D"]["p"] == a["selector"]["D"]["p"] for a in r
    )
    summary = {}
    summary["counts"] = {
        k: dict(
            correct=(x == y).sum(),
            **{
                t: np.sum((get(r, "duration") == t) & (x == y)) for t in ["short", "medium", "long"]
            },
            new_video=np.sum((get(r, "cohort") == "new_video") & (x == y)),
        )
        for k, x in p.items()
    }
    pairs = [
        ("Native", "B"),
        ("Native", "D"),
        ("B", "D"),
        ("D", "First"),
        ("D", "Generic"),
        ("D", "Visual"),
        ("D", "Uniform"),
        ("Uniform", "Generic"),
        ("Visual", "Generic"),
    ]
    diff = {}
    features = {}
    for s, t in pairs:
        name = s + "_" + t
        diff[name] = changes(arm[s], arm[t], y)
        features["acc_" + name] = 100 * ((p[t] == y).astype(float) - (p[s] == y))
        features["flip_" + name] = 100.0 * (p[s] != p[t])
    db = tv(arm["D"], arm["B"])
    dg = tv(arm["D"], arm["Generic"])
    features["flip_gap"] = features["flip_D_Generic"] - features["flip_B_D"]
    features["tv_gap"] = dg - db
    summary["comparisons"] = diff
    b, d = arm["B"], arm["D"]
    for k in ["complete", "prefill", "ttft", "vit"]:
        features["save_" + k] = get(b, k) - get(d, k)
    summary["timing"] = {}
    for name, z in [("B", b), ("D", d)] + [
        ("session_" + k, [a["selector"][k] for a in r])
        for k in ("D", "First", "Generic", "Visual", "Uniform")
    ]:
        summary["timing"][name] = dict(
            **{
                k: np.mean(get(z, k))
                for k in ["vit", "prefill", "ttft", "complete", "overlap", "n"]
            },
            p95=np.percentile(get(z, "complete"), 95),
        )
    for k in ("First", "Generic", "Visual", "Uniform"):
        features["extra_session_" + k] = np.array(
            [a["selector"][k]["complete"] - a["selector"]["D"]["complete"] for a in r]
        )
    length = get(b, "n") == get(d, "n")
    summary["timing"]["length_matched"] = [
        length.sum(),
        features["save_complete"][length].mean(),
        (features["save_complete"] > 0).sum(),
    ]
    summary["views"] = dict(Counter(get(r, "scope")))
    summary["grids"] = dict(Counter(str(a["grid"]) for a in r))
    summary["overlap_changes"] = dict(
        Counter(str(int(j)) + str(int(k)) for j, k in zip(p["D"] != p["B"], p["D"] != p["Generic"]))
    )
    bins = np.array([0, 0.5, 1, 2, 4, np.inf])
    margin = margins(d)
    summary["margin_bins"] = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (margin >= lo) & (margin < hi)
        summary["margin_bins"].append(
            [lo, m.sum()]
            + [int(((p[k] != p["D"]) & m).sum()) for k in ["B", "Generic", "Visual", "Uniform"]]
        )
    summary["changed_cases"] = {
        a["q"]: [
            a["target"],
            a["B"]["p"],
            a["D"]["p"],
            a["selector"]["Generic"]["p"],
            a["B"]["z"],
            a["D"]["z"],
            a["selector"]["Generic"]["z"],
        ]
        for a in r
        if a["B"]["p"] != a["D"]["p"] or a["group"] == "251"
    }
    ins = [a for a in r for v in a["swap"] if v["source"] != a["q"]]
    cross = [v for a in r for v in a["swap"] if v["source"] != a["q"]]
    summary["swaps"] = changes([a["D"] for a in ins], cross, get(ins, "target"))
    summary["swaps"].update(
        mean_replaced=get(cross, "replaced").mean(),
        invariant=sum(len({v["p"] for v in a["swap"]}) == 1 for a in r),
        unchanged_correctness=sum(len({v["p"] == a["target"] for v in a["swap"]}) == 1 for a in r),
    )
    c = load("diagnostic")
    assert not set(get(r, "group")) & set(a["q"].split("-")[0] for a in c)
    summary["diagnostic"] = {
        k: [
            sum(a[k]["p"] == a["target"] for a in c),
            sum(a[k]["p"] != a["uniform3136"]["p"] for a in c),
            np.mean([a[k]["prefill"] for a in c]),
            np.mean([a[k]["complete"] for a in c]),
        ]
        for k in ["until12", "until24", "uniform3136"]
    }
    hist = load("historical")
    summary["history"] = {}
    for key, rr in [
        ("all", hist),
        (
            "equal",
            [v for v in hist if len({v[k]["new_tokens"] for k in ("native", "B", "D")}) == 1],
        ),
    ]:
        summary["history"][key] = dict(
            n=len(rr),
            **{k: np.mean([a[k]["complete_ms"] for a in rr]) for k in ["native", "B", "D"]},
        )
    nn = np.array([16 * np.prod(a["grid"]) for a in r])
    summary["visual_position_layers"] = [
        nn.mean(),
        (3 * nn + 21 * 3136 + 12 * 1568).mean() / (36 * nn.mean()),
        (3 * nn + 21 * 3136).mean() / (36 * nn.mean()),
    ]
    sch = load("schedules")
    assert (
        len(sch) == 48
        and len({a["q"].split("-")[0] for a in sch}) == 48
        and set(get(sch, "q")) <= set(get(r, "q"))
    )
    summary["schedules"] = {
        k: dict(
            correct=sum(a[k]["p"] == a["target"] for a in sch),
            changes_from_D=sum(a[k]["p"] != a["D"]["p"] for a in sch),
            prefill=np.mean([a[k]["prefill"] for a in sch]),
            total=np.mean([a[k]["complete"] for a in sch]),
            p95=np.percentile([a[k]["complete"] for a in sch], 95),
        )
        for k in "UBCED"
    }
    summary["ref_diag"] = dict(
        targets_confirmed=len(set(get(sch, "q"))),
        question_changes=[a["q"] for a in sch if a["B"]["p"] != a["D"]["p"]],
    )
    summary["isolated"] = {
        str(k): [
            sum(a["D"]["p"] == a["target"] for a in r if a["scope"] == k),
            sum(a["D"]["p"] != a["selector"]["Generic"]["p"] for a in r if a["scope"] == k),
        ]
        for k in ["full", "partial", "absent"]
    }
    from itertools import permutations

    # Counterfactual tie rankings act only on recorded A-D scores.
    g = arm["Generic"]
    sets = [get(x, "z") for x in (b, d, g)]
    strict = (margins(b) > 0) & (margins(d) > 0) & (margins(g) > 0)
    tieorder = []
    rates = []
    for order in permutations(range(4)):
        B, D, G = [np.array(list("ABCD"))[np.asarray(order)[z[:, order].argmax(1)]] for z in sets]
        tieorder.append(np.stack([B != D, D != G, (D != G).astype(int) - (B != D)]))
        rates.append([int((D == y).sum() - (B == y).sum()), int((G == y).sum() - (D == y).sum())])
    arr = np.stack(tieorder)
    glob = arr.sum(2)
    assert list(glob[0]) == [3, 27, 24]
    summary["tie_audit"] = dict(
        global_min=glob.min(0),
        global_max=glob.max(0),
        local_min=arr.min(0).sum(1),
        local_max=arr.max(0).sum(1),
        net_min=np.min(rates, 0),
        net_max=np.max(rates, 0),
        common_unique_n=strict.sum(),
        common_unique_changes=arr[0][:, strict].sum(1),
        unique_tv=[db[strict].mean(), dg[strict].mean()],
        ties=[int((margins(a) == 0).sum()) for a in (b, d, g)],
        all_orders=glob,
    )
    summary["disjoint_argmax"] = {}
    for k in ["B", "First", "Generic", "Visual", "Uniform"]:
        left, right = get(arm[k], "z"), get(d, "z")
        summary["disjoint_argmax"][k] = int(
            np.sum(
                ~np.any(
                    (left == left.max(1, keepdims=True)) & (right == right.max(1, keepdims=True)),
                    axis=1,
                )
            )
        )
    cache = load("cache")
    summary["cache"] = {}
    reference = next(iter(cache.values()))["records"]
    for key, session in sorted(cache.items()):
        rr = session["records"]
        assert [x["qid"] for x in rr] == [x["qid"] for x in reference]
        assert not any(a["hit"] for a in rr if a["turn"] == 1)
        summary["cache"][key] = dict(
            n=len(rr),
            hits=sum(get(rr, "hit")),
            correct=sum(get(rr, "correct")),
            mean=get(rr, "e2e_ms").mean(),
            ttft=get(rr, "ttft_ms").mean(),
            p95=np.percentile(get(rr, "e2e_ms"), 95),
            per_minute=len(rr) * 60 / session["wall"],
            peak=get(rr, "active_bytes").max() / 2**30,
        )
    summary["time_unit_frames"] = 16
    co, m = coverage(r)
    summary["coverage"] = co
    features["cost"] = get(m, "top") - get(m, "score")
    summary["intervals"] = boot_groups(r, features)
    statwrite("summary.json", summary)
    print("Verified 540 matched prompts, 1,080 swaps, 8,640 score grids and 22 diagnostics.")


if __name__ == "__main__":
    main()
