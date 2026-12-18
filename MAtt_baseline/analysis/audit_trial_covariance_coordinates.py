"""Compare direct and log coordinates for the frozen IV-2a T-day decoder."""

import argparse
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from audit_mounting_sites import MONTAGES, SUBJECTS, load_record
from finalize_measurement_decoder import OUT as FROZEN
from finalize_measurement_decoder import covariance_view, predict_runs


HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "results" / "trial_covariance_coordinates"


def direct_coordinates(log_coordinates, dimension):
    """Recover the same regularized covariances from their archived log representation."""
    row, col = np.triu_indices(dimension)
    weight = np.where(row == col, 1.0, np.sqrt(2.0))
    windows = log_coordinates.reshape(len(log_coordinates), 2, -1)
    matrix_logs = np.empty((len(windows), 2, dimension, dimension))
    matrix_logs[..., row, col] = windows / weight
    matrix_logs[..., col, row] = windows / weight
    values, directions = np.linalg.eigh(matrix_logs)
    covariances = (directions * np.exp(values)[..., None, :]) @ directions.swapaxes(-1, -2)
    np.testing.assert_allclose(np.trace(covariances, axis1=-2, axis2=-1), 1)
    return (covariances[..., row, col] * weight).reshape(len(windows), -1)


def mean_recall(labels, predictions):
    hit = predictions == labels
    return float(np.mean(np.bincount(labels[hit], minlength=4) / np.bincount(labels, minlength=4)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gdf-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True, choices=[42])
    args = parser.parse_args()
    reference = json.loads((FROZEN / "T_results.json").read_text())
    records = [load_record(args.gdf_dir, i, "T") for i in range(1, len(SUBJECTS) + 1)]
    hashes = dict(zip(SUBJECTS, (digest for _, digest in records)))
    assert hashes == reference["sources"]
    labels = [r["labels"][r["clean"]] for r, _ in records]
    runs = [r["runs"][r["clean"]] for r, _ in records]
    picks = MONTAGES["original_22"]
    log_views = [covariance_view(r["task"][r["clean"]], picks, "ordered_two") for r, _ in records]
    raw_views = [direct_coordinates(view, len(picks)) for view in log_views]

    scores = {
        name: np.concatenate(predict_runs(view, labels, runs, "shrink_half")["own"])
        for name, view in (("direct", raw_views), ("log", log_views))
    }
    truth = np.concatenate(labels)
    subject = np.repeat(np.arange(len(SUBJECTS)), [len(y) for y in labels])
    with np.load(FROZEN / "T_predictions.npz") as saved:
        np.testing.assert_array_equal(truth, saved["labels"])
        np.testing.assert_array_equal(subject, saved["subject"])
        np.testing.assert_array_equal(np.concatenate(runs), saved["run"])
        expected = saved["ordered_two_shrink_half__own"]
        np.testing.assert_allclose(scores["log"], expected, rtol=1e-9, atol=1e-10)
    prediction = {name: d.argmin(axis=1) for name, d in scores.items()}
    changed = {name: y == truth for name, y in prediction.items()}

    per_person = {}
    for i, name in enumerate(SUBJECTS):
        mask = subject == i
        per_person[name] = {
            method: mean_recall(truth[mask], y[mask])
            for method, y in prediction.items()
        }
    delta = np.array([x["log"] - x["direct"] for x in per_person.values()])
    samples = np.random.default_rng(args.seed).choice(delta, (10000, len(delta)), replace=True)
    result = {
        "setting": "IV-2a T only. Six held-run folds. Same two ordered trace-normalized "
                   "regularized covariances, Frobenius vectorization, own class templates "
                   "and shrink_half classifier, with all fitting repeated in each coordinate system.",
        "seed": args.seed,
        "n": len(truth),
        "source_sha256": hashes,
        "matches_frozen_log_distances": True,
        "macro_recall": {name: mean_recall(truth, y) for name, y in prediction.items()},
        "corrected": int(np.sum(changed["log"] & ~changed["direct"])),
        "new_errors": int(np.sum(changed["direct"] & ~changed["log"])),
        "subject_macro_recall": per_person,
        "subject_mean_log_minus_direct": float(np.mean(delta)),
        "subject_bootstrap_95": np.quantile(samples.mean(axis=1), [0.025, 0.975]).tolist(),
    }
    OUT.mkdir(exist_ok=True)
    with (OUT / "results.json").open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    with (OUT / "predictions.npz").open("xb") as f:
        np.savez_compressed(f, labels=truth, subject=subject, run=np.concatenate(runs), **scores)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()

