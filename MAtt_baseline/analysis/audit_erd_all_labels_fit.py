"""Compare all-label fits with equally refitted within-run label permutations."""

import argparse
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from exp_erd_measurement_contribution import (
    OUT, balanced_accuracy, measured_iv2a, power_views, save_scores, write_json,
)


PERMUTATIONS = 499
NAMES = ("pre", "power", "ratio", "correlation")


def labels_with_permutations(y, blocks, rng):
    assignments = np.broadcast_to(y, (PERMUTATIONS + 1, len(y))).copy()
    for b in np.unique(blocks):
        mask = blocks == b
        assignments[1:, mask] = rng.permuted(assignments[1:, mask], axis=1)
    return assignments


def fit_both(values, assignments):
    """Use class averages; the scale uses pooled EEG values without class labels."""
    centered = values - values.mean(axis=0)
    whitened = centered / np.sqrt(np.mean(centered ** 2, axis=0))
    gram = whitened @ whitened.T
    membership = assignments[:, :, None] == np.arange(4)
    counts = membership.sum(axis=1)
    weights = membership / counts[:, None, :]
    n = len(values)
    product = (gram @ weights.transpose(1, 0, 2).reshape(n, -1)).reshape(n, -1, 4).transpose(1, 0, 2)
    means_sq = (weights * product).sum(axis=1)
    distances = (np.diag(gram)[None, :, None] + means_sq[:, None] - 2 * product).clip(min=0)
    fit = distances.argmin(axis=-1)
    # Removing a trial changes only its own class sum. This is equivalent to
    # refitting four fresh class centers on every other trial for each query.
    distances *= np.where(membership, (counts[:, None, :] / (counts[:, None, :] - 1)) ** 2, 1.0)
    omitted = distances.argmin(axis=-1)
    return fit, omitted


def measures(records):
    keys = ("pre", "power", "correlation", "labels")
    pre, power, correlation, labels = [
        np.concatenate([record[key][record["clean"]] for record in records]) for key in keys
    ]
    # Estimate the single-person baseline level. A fixed full subtraction
    # in the ratio arm is identical up to this class-independent offset.
    baseline = pre.mean(axis=0)
    slope = np.zeros(power.shape[1:3])
    features = power_views(pre, power, baseline, slope)
    features["correlation"] = correlation
    blocks = np.concatenate([row["runs"][row["clean"]] + 6 * day for day, row in enumerate(records)])
    return features, labels, blocks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True, choices=[42])
    parser.add_argument("--gdf-dir", type=Path, required=True)
    parser.add_argument("--labels-zip", type=Path, required=True)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    all_scores = np.empty((9, len(NAMES), 2, PERMUTATIONS + 1))
    with ZipFile(args.labels_zip) as official:
        for i in range(9):
            records = [measured_iv2a(args.gdf_dir, official, i + 1, day) for day in ("T", "E")]
            features, labels, blocks = measures(records)
            assigned = labels_with_permutations(labels, blocks, rng)
            for j, name in enumerate(NAMES):
                fitted, omitted = fit_both(features[name], assigned)
                for mode, pred in enumerate((fitted, omitted)):
                    all_scores[i, j, mode] = [balanced_accuracy(y, x == y) for y, x in zip(assigned, pred)]
            print(f"Participant {i+1} complete, {len(labels)} trials.", flush=True)
    result = {"subjects": 9, "permutations": PERMUTATIONS, "seed": args.seed, "results": {}}
    macro = all_scores.mean(axis=0)
    for j, name in enumerate(NAMES):
        result["results"][name] = {}
        for mode, label in enumerate(("fit_and_score_all", "query_removed_from_its_template")):
            observed, null = macro[j, mode, 0], macro[j, mode, 1:]
            result["results"][name][label] = {
                "average_recall": float(observed),
                "permutation_mean": float(null.mean()),
                "permutation_upper_95": float(np.quantile(null, 0.95)),
                "permutation_p": float((1 + (null >= observed).sum()) / (PERMUTATIONS + 1)),
                "by_subject": all_scores[:, j, mode, 0].tolist(),
            }
            print(label, name, f"actual {observed:.2%}, randomized {null.mean():.2%}", flush=True)
    save_scores(OUT / "all_labels_fits.npz", {"scores": all_scores})
    write_json(OUT / "all_labels_fits.json", result)


if __name__ == "__main__":
    main()
