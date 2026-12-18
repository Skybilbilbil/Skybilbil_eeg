"""Decode raw BCI-2a training-day runs with explicit class templates."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from audit_mounting_sites import (
    BANDS, BASELINE, CLASSES, MONTAGES, SUBJECTS, TASK, load_record,
    two_window_log_covariance,
)


HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "results" / "erd_template_decoder"
ARMS = ("shared9", "other8", "own", "donor", "half_own", "own_equal_weight")
N_CLASSES = len(CLASSES)


def features(records):
    erd = np.stack([r["erd_db"] for r in records])
    level = erd.mean(axis=-1, keepdims=True)
    views = {
        "pre_cue_22": np.stack([r["baseline_db"] for r in records]),
        "task_power_22": np.stack([r["task_db"] for r in records]),
        "erd_level_22": level,
        "erd_topography_22": erd - level,
        "erd_22": erd,
        "erd_4": erd[..., MONTAGES["target_4"]],
        "two_window_covariance_22": np.stack([
            two_window_log_covariance(r["task"], MONTAGES["original_22"]) for r in records
        ]),
    }
    return {name: view.reshape(*erd.shape[:2], -1) for name, view in views.items()}


def estimate_person(x, y):
    # The subject's mean across classes is the background in this feature space.
    means = np.stack([x[y == cls].mean(axis=0) for cls in range(N_CLASSES)])
    background = means.mean(axis=0)
    residual = x - means[y]
    noise = (residual ** 2).sum(axis=0) / (len(y) - N_CLASSES)
    # A fixed shrinkage toward equal variances keeps very quiet features from dominating.
    variance = 0.95 * noise + 0.05 * noise.mean()
    assert np.isfinite(variance).all() and np.min(variance) > 0
    return background, means - background, variance


def cross_validate(values, y, runs, clean):
    distances = {arm: np.full((*y.shape, N_CLASSES), np.nan) for arm in ARMS}
    background_distance = np.full(y.shape, np.nan)
    for run in range(6):
        fit = clean & (runs != run)
        held = clean & (runs == run)
        assert not (fit & held).any()
        assert all(np.min(np.bincount(y[i, ids], minlength=N_CLASSES)) > 1
                   for i, ids in enumerate(fit))
        b, own, variance = map(np.stack, zip(*[
            estimate_person(x[ids], labels[ids]) for x, labels, ids in zip(values, y, fit)
        ]))
        shared = own.mean(axis=0)
        others = (own.sum(axis=0) - own) / (len(SUBJECTS) - 1)
        templates = {
            "shared9": np.broadcast_to(shared, own.shape),
            "other8": others,
            "own": own,
            "donor": np.roll(own, -1, axis=0),
            "half_own": (own + others) / 2,
            "own_equal_weight": own,
        }
        for i, ids in enumerate(held):
            x = values[i, ids] - b[i]
            background_distance[i, ids] = np.mean(x ** 2 / variance[i], axis=-1)
            for arm in ARMS:
                scale = variance[i].mean() if arm == "own_equal_weight" else variance[i]
                residual = x[:, None, :] - templates[arm][i]
                # Divide by feature count to put the two modalities on a common scale for fusion.
                distances[arm][i, ids] = np.mean(residual ** 2 / scale, axis=-1)
    for errors in distances.values():
        assert np.array_equal(np.isfinite(errors).all(axis=-1), clean)
    return distances, background_distance


def summarize(distances, background, y, clean):
    people, _ = np.where(clean)
    labels = y[clean]
    rows = np.arange(labels.size)
    original = distances["shared9"][clean].argmin(axis=-1) == labels
    report = {}
    for arm, errors in distances.items():
        distance = errors[clean]
        pred = distance.argmin(axis=-1)
        correct = pred == labels
        confusion = np.zeros((N_CLASSES, N_CLASSES), dtype=int)
        np.add.at(confusion, (labels, pred), 1)
        recall = confusion.diagonal() / confusion.sum(axis=1)
        paired = [[int((condition & (labels == c)).sum()) for c in range(N_CLASSES)]
                  for condition in (correct & ~original, ~correct & original)]
        report[arm] = {
            "accuracy": float(correct.mean()), "balanced_accuracy": float(recall.mean()),
            "trial_count": len(labels), "correct_count": int(correct.sum()),
            "recall": recall.tolist(), "confusion": confusion.tolist(),
            "accuracy_by_subject": [float(correct[people == i].mean()) for i in range(len(SUBJECTS))],
            "corrected_vs_shared9_by_class": paired[0], "new_errors_vs_shared9_by_class": paired[1],
            "held_run_fit_reduction_vs_background": (
                None if arm == "own_equal_weight" else
                float(1.0 - distance[rows, labels].sum() / background[clean].sum())
            ),
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", required=True, type=int, choices=[42])
    parser.add_argument("--gdf-dir", required=True, type=Path)
    args = parser.parse_args()
    if (OUT / "results.json").exists() or (OUT / "predictions.npz").exists():
        raise FileExistsError(OUT)

    records, source_hashes = zip(*(load_record(args.gdf_dir, i, "T") for i in range(1, 10)))
    y, runs, clean = (np.stack([record[k] for record in records]) for k in ("labels", "runs", "clean"))
    measured = features(records)
    scores = {name: cross_validate(x, y, runs, clean) for name, x in measured.items()}
    erd, erd_base = scores["erd_22"]
    cov, cov_base = scores["two_window_covariance_22"]
    scores["erd_and_covariance_22"] = ({arm: (erd[arm] + cov[arm]) / 2 for arm in ARMS},
                                      (erd_base + cov_base) / 2)

    report = {
        "config": {
            "seed": args.seed, "subjects": SUBJECTS, "class_order": CLASSES,
            "gdf_sha256": dict(zip(SUBJECTS, source_hashes)),
            "validation": "six deterministic held-run folds across all nine participants, day T",
            "included_by_subject": clean.sum(axis=-1).tolist(),
            "baseline_seconds": BASELINE, "task_seconds": TASK, "bands_hz": BANDS,
            "arms": ARMS, "noise_shrinkage": 0.05, "own_weight_for_half_own": 0.5,
            "feature_dimensions": {name: x.shape[-1] for name, x in measured.items()},
            "sha256_script": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "sha256_gdf_reader": hashlib.sha256((HERE / "audit_mounting_sites.py").read_bytes()).hexdigest(),
        },
        "analysis": {name: summarize(d, b, y, clean) for name, (d, b) in scores.items()},
    }
    OUT.mkdir(parents=True, exist_ok=True)
    arrays = {f"{name}__{arm}": value for name, (d, b) in scores.items()
              for arm, value in {**d, "background": b}.items()}
    with (OUT / "predictions.npz").open("xb") as stream:
        np.savez_compressed(stream, label=y, run=runs, clean=clean, erd_db=measured["erd_22"], **arrays)
    with (OUT / "results.json").open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    for name, row in report["analysis"].items():
        print(name, "balanced accuracy", {k: round(v["balanced_accuracy"] * 100, 2) for k, v in row.items()})


if __name__ == "__main__":
    main()
