"""Schematic projection and measured cross-day margins for the IV-2a window scores."""
import argparse
import json

import numpy as np

from plot_calibration_budget import ROOT, blue, font, grid, ink, orange, plt


def plot(seed):
    folder = ROOT / "window_subspace"
    data = json.loads((folder / "results.json").read_text())
    assert data["seed"] == seed
    test = data["E"]
    a, b = [np.array(test["mean"][k]["by_person"]) for k in ("inside", "outside")]
    np.testing.assert_allclose(a + b, test["own"]["by_person"])

    fig = plt.figure(figsize=(8.25, 3.68))
    fig.text(.022, .926, "(a)  本人任务方向的分解示意", fontproperties=font(11, True))
    fig.text(.461, .926, "(b)  两部分在第二天的平均类别分差", fontproperties=font(11, True))
    ax = fig.add_axes([.008, .015, .408, .872])
    ax.set(xlim=(0, 10), ylim=(0, 10))
    ax.axis("off")
    ax.fill([.18, 8.28, 9.88, 1.78], [1, 1, 4.65, 4.65], fc="#eff3fa", ec="#b0bfd2")
    for start, end, c in [((1.8, 2.75), (7.4, 2.75), blue),
                          ((7.4, 2.75), (7.4, 8.7), orange),
                          ((1.8, 2.75), (7.4, 8.7), ink)]:
        ax.annotate("", end, start, arrowprops=dict(arrowstyle="-|>", lw=1.8,
                                                    shrinkA=0, shrinkB=0, color=c))
    ax.plot([6.98, 6.98, 7.4], [2.75, 3.17, 3.17], color=ink, lw=.8)
    ax.scatter(1.8, 2.75, s=16, color=ink)
    for x, y, text, color, angle in [(3.95, 6.5, "本人方向", ink, 45),
                                     (4.6, 2.08, "投影部分", blue, 0),
                                     (8.45, 6.28, "剩余部分", orange, 90),
                                     (5, .29, "八人平均方向张成的空间", blue, 0)]:
        ax.text(x, y, text, ha="center", va="center", rotation=angle,
                fontproperties=font(10.3), color=color)

    ax = fig.add_axes([.512, .107, .469, .69])
    y = np.arange(9)
    ax.barh(y, a, height=.72, color=blue, label="投影部分")
    ax.barh(y, b, height=.72, left=a, color=orange, label="剩余部分")
    for i in y:
        for x, val in [(a[i]/2, a[i]), (a[i]+b[i]/2, b[i])]:
            ax.text(x, i, f"{val:.2f}", ha="center", va="center", color="white", fontsize=9)
    ax.set_yticks(y, [f"S{i+1:02d}" for i in y])
    ax.set(xlim=(0, 1.82), ylim=(8.52, -.52), xticks=[0, .4, .8, 1.2, 1.6])
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=grid, lw=.6)
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1), frameon=False, ncol=2,
              borderaxespad=0, prop=font(10))
    fig.savefig(folder / "directions.png", dpi=360)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=[42], required=True)
    plot(parser.parse_args().seed)
