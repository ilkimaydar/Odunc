"""The picture of the front page, from results_odunc/tables/types.csv. Started by plot_odunc_figures.py, which names the folder in FIGURE_FOLDER."""
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                              # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
INK, SOFT, LINE, BORROWED, OWN = "#1c2327", "#56616a", "#cfd6da", "#f47230", "#257de0"
plt.rcParams.update({"font.size": 9.5, "axes.edgecolor": LINE, "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": SOFT, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "font.sans-serif": ["Liberation Sans", "Arial", "Helvetica", "DejaVu Sans"]})


def apart(x, width, log):
    """heights at which dots of this width do not cover each other: from the middle, up and down in turn"""
    out, put = [None] * len(x), []
    for i in sorted(range(len(x)), key=lambda i: x[i]):
        for h in (0, 1, -1, 2, -2, 3, -3, 4, -4):
            if all(abs(log(x[i]) - a) > width or abs(h - b) >= 1 for a, b in put):
                break
        put.append((log(x[i]), h))
        out[i] = h
    return out


def main(folder):
    import math
    with open(os.path.join(HERE, "..", "results_odunc", "tables", "types.csv"), encoding="utf-8", newline="") as f:
        T = list(csv.DictReader(f))
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.2, 3.3), gridspec_kw={"width_ratios": [1, 1.75], "wspace": .52})
    a.plot([0, 100], [0, 100], color=LINE, lw=1.2, zorder=1)
    a.scatter([float(r["borrowed"]) for r in T], [float(r["own50"]) for r in T], s=34, color=INK, edgecolor="white", linewidth=.8, zorder=3)
    a.set(xlim=(0, 100), ylim=(0, 100), xlabel="without any failure of its own", ylabel="with its own first\n50 failures", xticks=(0, 50, 100), yticks=(0, 50, 100))
    a.set_aspect("equal")
    a.set_title("Failures found, of 100", loc="left", fontsize=10.5, fontweight="bold")
    a.text(97, 6, "each dot: a disk type", ha="right", color=SOFT, fontsize=8.5)
    b.axvline(1, color=INK, lw=1, zorder=1)
    b.text(1.06, 1.62, "asked for: 1", color=INK, fontsize=8.5, va="center")
    for y, k, c, name in ((1, "false_others", BORROWED, "limit taken\nfrom other types"), (0, "false_own", OWN, "limit set on its\nown healthy disks")):
        x = [float(r[k]) for r in T]
        h = apart(x, .062, math.log10)
        b.scatter(x, [y + .115 * v for v in h], s=40, color=c, edgecolor="white", linewidth=.8, zorder=3)
        b.text(.021, y, name, ha="right", va="center", fontsize=9.5)
        if k == "false_others":
            for i in (x.index(min(x)), x.index(max(x))):
                b.annotate(f"{x[i]:.2f}" if x[i] < 1 else f"{x[i]:.1f}", (x[i], y + .115 * h[i]), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=8.5, color=SOFT)
    b.set_xscale("log")
    b.set(xlim=(.027, 20), ylim=(-.55, 1.75), yticks=[], xticks=(.03, .1, .3, 1, 3, 10), xlabel="per 100 healthy disks in two weeks")
    b.set_xticklabels(["0.03", "0.1", "0.3", "1", "3", "10"])
    b.minorticks_off()
    b.spines["left"].set_visible(False)
    b.set_title("False alarms, by the origin of the limit", loc="left", fontsize=10.5, fontweight="bold")
    for e in ("pdf", "png"):
        fig.savefig(os.path.join(folder, "origins." + e), dpi=200, bbox_inches="tight", pad_inches=.06, metadata={"CreationDate": None, "ModDate": None} if e == "pdf" else {"Software": None})
    plt.close(fig)


if __name__ == "__main__":
    main(os.environ.get("FIGURE_FOLDER", "."))
