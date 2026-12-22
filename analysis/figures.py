"""Regenerate the paper's vector graphics from archived scores and logits."""

import matplotlib as mpl

mpl.use("Agg")
import json

import matplotlib.pyplot as plt
import numpy as np
from analyze import OUTPUT, ROOT, load, masks, tv
from matplotlib.patches import Rectangle

P = OUTPUT / "figures"
P.mkdir(parents=True, exist_ok=True)
s = json.loads((OUTPUT / "summary.json").read_text())
R = load("paired")
navy = "#183851"
green = "#00766C"
blue = "#2169A5"
rust = "#B44322"
grey = "#687E92"
faint = "#D7DFE6"
light = "#EEF3F6"
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 7.5,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "axes.labelcolor": navy,
        "text.color": navy,
        "axes.titlecolor": navy,
        "xtick.color": navy,
        "ytick.color": navy,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "axes.titlesize": 8.3,
        "axes.labelsize": 7.5,
        "legend.fontsize": 7.1,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "axes.titleweight": "bold",
        "axes.axisbelow": True,
        "axes.grid": False,
        "hatch.linewidth": 0.5,
    }
)


def save(f, name):
    f.savefig(
        P / (name + ".pdf"),
        metadata={"CreationDate": None, "Creator": "Matplotlib", "Author": None},
    )
    plt.close(f)


def summary():
    f = plt.figure(figsize=(3.22, 1.57))
    ax = f.add_axes([0.0, 0.0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    def tx(x, y, word, **kw):
        return ax.text(x, y, word, va="center", **kw)

    tx(0.5, 93, "Contrast", weight="bold", size=7.5)
    tx(40.5, 93, "Changed choices", weight="bold", size=7.5)
    for y, k, t, sub in [
        (72, "B_D", "Late release", "349 to 348 correct"),
        (39, "D_Generic", "Prompt swap", "348 to 347 correct"),
    ]:
        e = s["comparisons"][k]
        tx(0.5, y, t, weight="bold", size=7.7)
        tx(0.5, y - 12, sub, size=6.85, color="#40566C")
        x = 40.6
        for key, color, hatch in [
            ("lost", rust, None),
            ("gained", green, "////"),
            ("ww", grey, "...."),
        ]:
            n = e[key]
            w = n * 1.88
            if n:
                ax.add_patch(
                    Rectangle(
                        (x, y - 10.8),
                        w,
                        13,
                        facecolor=color,
                        edgecolor="white",
                        lw=0.4,
                        hatch=hatch,
                    )
                )
            if n >= 4:
                tx(
                    x + w / 2,
                    y - 4.2,
                    str(n),
                    color="white",
                    weight="bold",
                    ha="center",
                    size=7.1,
                    bbox=dict(fc=color, ec="none", pad=0.08),
                )
            x += w
        tx(x + 1.25, y - 4.2, str(e["changes"]), weight="bold", size=8.3)
    for x, c, ha, label in [
        (0.5, rust, None, "Loss"),
        (20, green, "////", "Gain"),
        (40, grey, "....", "Different wrong answer"),
    ]:
        ax.add_patch(Rectangle((x, 3.9), 4, 8.4, fc=c, ec="white", lw=0.1, hatch=ha))
        tx(x + 5.5, 8.2, label, size=7)
    save(f, "changes")


def maps():
    f = plt.figure(figsize=(6.72, 2.03))
    row = next(x for x in R if x["q"] == "251-2")
    with np.load(ROOT / "scores.npz") as z:
        vals, t, d, a, top = masks(z, row)
    h, w = row["grid"]
    grid = np.arange(h * w).reshape(h, w)
    kept = set(d[-1]) & set(t[-1])
    added = set(d[-1]) - set(t[-1])
    removed = set(t[-1]) - kept
    assert len(kept) == 171 and len(added) == len(removed) == 25
    for i, X in enumerate([0.006, 0.345]):
        ax = f.add_axes([X, 0.195, 0.31, 0.635])
        ax.set(xlim=(-0.2, w + 0.2), ylim=(h + 0.2, -0.2))
        ax.set_aspect("equal")
        ax.axis("off")
        for band in np.array_split(grid, 7, axis=0):
            for cell in np.array_split(band, 14, axis=1):
                first = cell[0, 0]
                k = bool(set(cell.ravel()) & set(t[-1]))
                ax.add_patch(
                    Rectangle(
                        (first % w, first // w),
                        cell.shape[1],
                        cell.shape[0],
                        ec="#A9B9C4",
                        lw=0.35,
                        fc=("white" if k else ("#D8EFEA" if i else "#F9E2D7")),
                    )
                )
        for pts, mode, size, co in [
            (kept, "s", 3.7, navy),
            ((added if i else removed), "o" if i else "x", 9, green if i else rust),
        ]:
            a1 = np.array(sorted(pts))
            ax.scatter(
                a1 % w + 0.5,
                a1 // w + 0.5,
                marker=mode,
                s=size,
                c=co,
                linewidths=0.8 if mode == "x" else 0,
            )
        f.text(
            X + 0.001,
            0.915,
            ("(a)  Top 196 per step", "(b)  Coverage constraint")[i],
            weight="bold",
            size=8.2,
        )
        f.text(
            X + 0.001,
            0.818,
            ("73 of 98 cells represented", "98 of 98 cells represented")[i],
            size=7.5,
        )
    f.text(0.013, 0.095, "■  171 kept", color=navy, weight="bold", size=7.3)
    f.text(0.201, 0.095, "×  25 removed", color=rust, weight="bold", size=7.3)
    f.text(0.423, 0.095, "●  25 added", color=green, weight="bold", size=7.3)
    ax = f.add_axes([0.735, 0.249, 0.239, 0.544])
    g = np.array(s["coverage"]["coverage_cost"])
    ax.set_xlim(-2, 102)
    ax.set_ylim(-0.02, 1.03)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1], ["0", ".25", ".50", ".75", "1"])
    ax.set_xticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100"])
    ax.grid(axis="y", lw=0.52, color=faint)
    ax.plot(np.arange(101), g, color=green, lw=1.6)
    ax.plot([0, 25, 50, 75, 100], g[::25], "o", ms=2.9, color=green)
    ax.set_xlabel("Missing cells filled (%)", labelpad=3)
    ax.text(93, 0.92, "0.94", ha="right", va="center", size=7, color=green, weight="bold")
    f.text(0.683, 0.915, "(c)  Score cost of coverage", weight="bold", size=8.1)
    f.text(0.683, 0.818, "Visual score mass lost (pp)", size=7.4)
    save(f, "coverage")


def distribution():
    f = plt.figure(figsize=(6.70, 2.02))
    b = [r["B"] for r in R]
    d = [r["D"] for r in R]
    g = [r["selector"]["Generic"] for r in R]
    ax = f.add_axes([0.068, 0.24, 0.362, 0.598])
    x = np.linspace(0, 0.25, 501)
    ax.grid(axis="y", lw=0.5, color=faint)
    for other, c, sty, label in [(g, rust, "-", "Prompt swap"), (b, blue, "--", "Late release")]:
        v = tv(d, other)
        ax.step(
            x, 100 * (v[:, None] > x).mean(0), where="post", color=c, ls=sty, lw=1.4, label=label
        )
    ax.set(xlim=(0, 0.25), ylim=(0, 100))
    ax.set_xticks([0, 0.05, 0.10, 0.15, 0.20, 0.25], ["0", ".05", ".10", ".15", ".20", ".25"])
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Questions (%)", labelpad=1)
    ax.set_xlabel("TV threshold", labelpad=2)
    ax.legend(loc="upper right", frameon=False, borderaxespad=0)
    f.text(0.017, 0.917, "(a)  Fraction above each TV threshold", weight="bold", size=8.25)
    ax = f.add_axes([0.56, 0.24, 0.426, 0.598])
    a = np.array(s["tie_audit"]["all_orders"])
    ix = np.lexsort((a[:, 0], a[:, 1]))
    a = a[ix]
    x = np.arange(1, 25)
    ax.grid(axis="y", lw=0.5, color=faint)
    ax.vlines(x, a[:, 0], a[:, 1], color="#AABAC5", lw=0.94)
    ax.scatter(x, a[:, 0], marker="s", s=9, color=blue, zorder=4)
    ax.scatter(x, a[:, 1], s=10, color=rust, zorder=4)
    ax.set(xlim=(0.2, 24.8), ylim=(-1, 32))
    ax.set_xticks([1, 6, 12, 18, 24])
    ax.set_yticks([0, 10, 20, 30])
    ax.set_xlabel("Shared tie orders, sorted by change count", labelpad=2)
    ax.set_ylabel("Changed choices", labelpad=1)
    ax.text(
        12.5,
        15,
        "Gap of 21–25 questions",
        ha="center",
        va="center",
        size=7.5,
        weight="bold",
        bbox=dict(ec="none", fc="white", pad=1.6),
    )
    f.text(0.511, 0.917, "(b)  Paired counts under all 24 tie orders", weight="bold", size=8.25)
    save(f, "sensitivity")


def schedule():
    f = plt.figure(figsize=(3.22, 1.60))
    ax = f.add_axes([0.157, 0.22, 0.825, 0.65])
    ax.grid(axis="y", color=faint, lw=0.5)
    ax.set_ylim(-600, 12800)
    ax.set_xlim(0, 36)
    ax.set_yticks([0, 1568, 3136, 11520], ["0", "1,568", "3,136", "11,520"])
    ax.set_xticks([0, 3, 12, 24, 36], ["", "3", "12", "24", "36"])
    ax.set_xlabel("Decoder layer completed", labelpad=1.6)
    ax.fill_between([0, 3, 24, 36], [11520, 3136, 0, 0], step="post", color="#DDEEEB")
    ax.step([0, 3, 24], [11520, 3136, 3136], where="post", lw=1.65, color=navy)
    ax.step([24, 24, 36], [3136, 1568, 1568], where="post", lw=1.6, color=rust, ls="--")
    ax.step([24, 24, 36], [3136, 0, 0], where="post", lw=1.65, color=green)
    f.text(0.013, 0.922, "Visual positions per layer", size=8, weight="bold")
    ax.text(4.4, 11400, "Full prefix", va="center", size=7.2)
    ax.text(4.4, 4900, "Same 3,136 positions", size=7.1)
    ax.text(25, 7680, "Retain 1,568", color=rust, weight="bold", size=7.05)
    ax.text(25, 5100, "Release all", color=green, weight="bold", size=7.05)
    save(f, "schedule")


if __name__ == "__main__":
    summary()
    maps()
    distribution()
    schedule()
