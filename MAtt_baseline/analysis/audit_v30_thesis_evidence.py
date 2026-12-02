"""Describe frozen E predictions and replay template sources at matched T gains."""

import argparse
import json
import subprocess

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import MultipleLocator
import numpy as np
import torch

from exp_shared_model_display import (
    BUNDLE, CLASSES, OUT, SUBJECTS, T_FREEZE, TRIALS, adjust, digest,
    electronic_features, evaluation_labels, infer_member, load_cohort, make_scores,
    nll, spectrum_scores, write_json,
)


def paired(reference, candidate, labels):
    """Count transitions on matching trial rows, by class or person as needed."""
    before = reference.argmax(axis=1) == labels
    after = candidate.argmax(axis=1) == labels
    return [int((~before & after).sum()), int((before & ~after).sum())]


def summary(probs, labels):
    pred = probs.argmax(axis=1)
    return {
        "correct": int((pred == labels).sum()),
        "per_subject_correct": (pred == labels).reshape(len(SUBJECTS), TRIALS).sum(1).tolist(),
        "confusion": np.bincount(4 * labels + pred, minlength=16).reshape(4, 4).tolist(),
        "nll": nll(probs, labels),
    }


def plot_topography(source, maps, output):
    data = json.loads(source.read_text())
    with np.load(maps) as topography:
        target, donor = (np.stack([topography[f"beta_{day}_{s}"][2] for s in SUBJECTS])
                         for day in ("E", "T"))
    feet = (target / np.linalg.norm(target, axis=1, keepdims=True)) @ (
        donor / np.linalg.norm(donor, axis=1, keepdims=True)
    ).T
    reference = data["bands"]["beta"]["per_class"]["feet"]
    np.testing.assert_allclose(np.diag(feet).mean(), reference["own_mean_cosine"])
    np.testing.assert_allclose(feet[~np.eye(len(SUBJECTS), dtype=bool)].mean(),
                               reference["other8_mean_cosine"])
    names = ("μ 带", "β 带")
    left = [data["lateralization"]["bands"][band]["E"]["per_subject"] for band in ("mu", "beta")]
    font = subprocess.check_output(
        ["fc-match", "-f", "%{file}", "SimHei:lang=zh-cn"], text=True
    ).strip()
    font_manager.fontManager.addfont(font)
    plt.rcParams.update({"font.family": font_manager.FontProperties(fname=font).get_name(),
                         "axes.unicode_minus": False})
    fig, (ax, heat) = plt.subplots(1, 2, figsize=(9.2, 4.5), width_ratios=(1.15, 1), layout="constrained")
    y = np.arange(len(SUBJECTS))
    for offset, arm, name, color, marker in zip(
        [-0.13, 0.13], left, names, ["#275a90", "#a74713"], ["o", "s"]
    ):
        ax.scatter([arm[s]["delta_right_minus_left"] for s in SUBJECTS], y + offset, label=name, c=color, marker=marker, s=36)
    ax.axvline(0, color="0.45", linewidth=0.9, linestyle="--")
    ax.set(yticks=y, yticklabels=SUBJECTS, xlabel="右手减左手的 C4-C3 对数功率差", title="(a) E 日手类偏侧差")
    ax.invert_yaxis()
    ax.xaxis.set_major_locator(MultipleLocator(0.2))
    ax.grid(axis="x", linewidth=0.45, alpha=0.45)
    ax.legend(frameon=False, loc="lower right")
    image = heat.imshow(feet, cmap="RdBu_r", vmin=-1, vmax=1)
    heat.set(title="(b) β 带脚类拓扑的跨日余弦", xlabel="T 日模板被试", ylabel="E 日目标被试",
             xticks=y, yticks=y, xticklabels=SUBJECTS, yticklabels=SUBJECTS)
    heat.tick_params(axis="x", labelrotation=50)
    for i in y:
        heat.add_patch(plt.Rectangle((i - .5, i - .5), 1, 1, fill=False, edgecolor="black", linewidth=1))
    fig.colorbar(image, ax=heat, shrink=.80, pad=.03, ticks=[-1, -.5, 0, .5, 1])
    fig.savefig(output, dpi=300, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", required=True, type=int, choices=[42])
    args = parser.parse_args()
    torch.set_num_threads(2)
    frozen = json.loads(T_FREEZE.read_text())
    assert frozen["bundle_sha256"] == digest(BUNDLE)
    bundle = torch.load(BUNDLE, map_location="cpu", weights_only=True)
    assert bundle["seed"] == args.seed == frozen["seed"]
    source = OUT / "E_predictions.npz"
    saved = np.load(source)
    labels = evaluation_labels()
    np.testing.assert_array_equal(labels, saved["labels"])
    assert np.all(np.stack([np.bincount(y) for y in labels.reshape(9, TRIALS)]) == 72)
    people = np.arange(len(labels)) // TRIALS
    meta = bundle["member_metadata"][bundle["template_member"]]
    signals, raw, _, keys = load_cohort("E", (meta["coordinates"],))
    np.testing.assert_array_equal(keys, saved["keys"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    probability, windows = infer_member(meta, bundle["states"][bundle["template_member"]],
                                        signals, device, capture=True)
    np.testing.assert_allclose(probability, saved["d12"], rtol=1e-4, atol=1e-5)
    params = {
        name: (None, t["center"].numpy(), {k: v.numpy() for k, v in t["directions"].items()},
               t["scale"].numpy())
        for name, t in bundle["templates"].items()
    }
    rows = np.arange(len(keys))
    validation = bundle["validation"].numpy()
    train = np.setdiff1d(rows, validation)
    scores = make_scores(electronic_features(raw, windows), params, rows)
    scores.update(spectrum_scores(raw, train, validation))
    base = saved["shared"]
    predictions = {k: saved[k] for k in ("classic", "shared", "sensor_own", "e2r_own", "spectrum_personal")}
    predictions["deep_mean"] = (saved["d12"] + saved["d18"]) / 2
    np.testing.assert_allclose(
        base, .35 * predictions["classic"] + .65 * predictions["deep_mean"], atol=1e-12
    )
    matched = {}
    for names in (("sensor_own", "sensor_other8", "sensor_donor"),
                  ("e2r_own", "e2r_other8", "e2r_donor"),
                  ("spectrum_personal", "spectrum_pooled", "spectrum_donor")):
        gain = bundle["gains"][names[0]]
        arms = {}
        for name in names:
            observed = adjust(base, scores[name], bundle["gains"][name], people)
            np.testing.assert_allclose(observed, saved[name], rtol=1e-4, atol=1e-5)
            np.testing.assert_array_equal(observed.argmax(1), saved[name].argmax(1))
            arms[name] = summary(adjust(base, scores[name], gain, people), labels)
        matched[names[0]] = {"shared_gains": gain, "arms": arms}
    names = {
        "fusion_vs_classic": ("classic", "shared"),
        "fusion_vs_deep": ("deep_mean", "shared"),
        "sensor_vs_shared": ("shared", "sensor_own"),
        "e2r_vs_shared": ("shared", "e2r_own"),
        "spectrum_vs_shared": ("shared", "spectrum_personal"),
    }
    transitions = {}
    for name, (before, after) in names.items():
        a, b = predictions[before], predictions[after]
        transitions[name] = {
            "all": paired(a, b, labels),
            "per_class": {c: paired(a[labels == i], b[labels == i], labels[labels == i])
                          for i, c in enumerate(CLASSES)},
        }

    sensor = OUT.parent / "sensor_band_contrasts" / "results.json"
    maps = sensor.with_name("class_maps.npz")
    results = {
        "seed": args.seed,
        "scope": "Descriptive analysis of historical E. Gains for matching are from the frozen own arm's T selection. No training or E-based selection.",
        "source_sha256": {f.name: digest(f) for f in (source, T_FREEZE, BUNDLE, sensor, maps)},
        "class_order": list(CLASSES),
        "transition_order": ["corrected", "spoiled"],
        "predictions": {k: summary(p, labels) for k, p in predictions.items()},
        "transitions": transitions,
        "matched_gain": matched,
    }
    out = OUT.parent / "v30_thesis_evidence"
    out.mkdir(exist_ok=True)
    write_json(out / "results.json", results)
    plot_topography(sensor, maps, out / "头皮类别拓扑.png")
    print("Frozen counts:", {k: row["correct"] for k, row in results["predictions"].items()})
    print("Transitions:", transitions)
    print("Matched-gain counts:", {k: {arm: row["correct"] for arm, row in v["arms"].items()}
                                  for k, v in matched.items()})


if __name__ == "__main__":
    main()
