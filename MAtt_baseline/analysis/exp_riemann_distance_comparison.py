"""Compare SPD geometries and statistical distances on the IV-2a direct-template task."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt
from threadpoolctl import threadpool_limits

from exp_calibration_budget import iv_data
from finalize_measurement_decoder import OUT as FROZEN, predict


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "MAtt_baseline/results/riemann_distance_comparison"
GDF = ROOT.parent / "EEG_Data/BCI_IIa/BCICIV_2a_gdf.zip"
TRUTH = FROZEN.parent / "erd_same_session_fit/true_labels.zip"

METHODS = (
    "frob_nc",
    "frob_diag",
    "frob_mahalanobis",
    "le_nc",
    "le_diag",
    "le_mahalanobis",
    "airm_mdm",
    "airm_tangent_diag",
    "airm_tangent_mahalanobis",
)


def window_covariances(task, dimension=22, fs=250):
    """Trace-normalized and 5%-shrunk covariances for two ordered task windows."""
    sos = butter(4, [8, 30], btype="bandpass", fs=fs, output="sos")
    signal = sosfiltfilt(sos, task[:, :dimension], axis=-1)
    windows = np.stack(np.split(signal, 2, axis=-1), axis=1)
    windows -= windows.mean(axis=-1, keepdims=True)
    cov = windows @ windows.swapaxes(-2, -1)
    trace = np.trace(cov, axis1=-2, axis2=-1)
    assert np.min(trace) > 0
    return 0.95 * cov / trace[..., None, None] + 0.05 * np.eye(dimension) / dimension


def spd_power(matrix, power):
    matrix = (matrix + matrix.swapaxes(-1, -2)) / 2
    values, vectors = np.linalg.eigh(matrix)
    values = np.clip(values, 1e-12, None)
    return (vectors * (values ** power)[..., None, :]) @ vectors.swapaxes(-1, -2)


def vectorize(matrix, dimension=22):
    row, col = np.triu_indices(dimension)
    weight = np.where(row == col, 1.0, np.sqrt(2.0))
    return (matrix[..., row, col] * weight).reshape(len(matrix), -1)


def log_vector(covariances):
    values, vectors = np.linalg.eigh(covariances)
    logged = (vectors * np.log(values)[..., None, :]) @ vectors.swapaxes(-1, -2)
    return vectorize(logged)


def karcher_mean(matrices, max_iter=30, tolerance=1e-7):
    """Affine-invariant geometric mean of a batch of SPD matrices."""
    current = np.mean(matrices, axis=0)
    for iteration in range(max_iter):
        root = spd_power(current, 0.5)
        inverse_root = spd_power(current, -0.5)
        whitened = inverse_root @ matrices @ inverse_root
        values, vectors = np.linalg.eigh(whitened)
        logged = (vectors * np.log(np.clip(values, 1e-12, None))[..., None, :]) @ vectors.swapaxes(-1, -2)
        tangent = root @ logged @ root
        gradient = tangent.mean(axis=0)
        if np.linalg.norm(gradient) < tolerance:
            break
        step = inverse_root @ gradient @ inverse_root
        values, vectors = np.linalg.eigh((step + step.T) / 2)
        exponential = (vectors * np.exp(values)[..., None, :]) @ vectors.swapaxes(-1, -2)
        current = root @ exponential @ root
        current = (current + current.T) / 2
    return current, iteration + 1


def tangent_at(reference, covariances):
    """Standard AIRM tangent coordinates at the common reference."""
    inverse_root = spd_power(reference, -0.5)
    whitened = inverse_root @ covariances @ inverse_root
    values, vectors = np.linalg.eigh(whitened)
    logged = (vectors * np.log(np.clip(values, 1e-12, None))[..., None, :]) @ vectors.swapaxes(-1, -2)
    return logged


def airm_squared_distances(covariances, centers):
    """Per-window squared AIRM distances; centers shape (4, 2, d, d)."""
    inverse_root = spd_power(covariances, -0.5)
    distances = np.empty((len(covariances), len(centers)))
    for c in range(len(centers)):
        whitened = inverse_root @ centers[c][None] @ inverse_root
        values = np.linalg.eigvalsh(whitened)
        distances[:, c] = (np.log(np.clip(values, 1e-12, None)) ** 2).sum(axis=(-1, -2))
    return distances


def nearest_center_scores(train, labels, held):
    scores = []
    for x_train, y_train, x_held in zip(train, labels, held):
        centers = np.stack([x_train[y_train == c].mean(axis=0) for c in range(4)])
        scores.append(-((x_held[:, None, :] - centers[None]) ** 2).mean(axis=-1))
    return scores


def model_scores(train, labels, held, noise_mode):
    return [-d for d in predict(train, labels, held, noise_mode)["own"]]


def airm_mdm_scores(train_cov, labels, held_cov):
    scores = []
    for x_train, y_train, x_held in zip(train_cov, labels, held_cov):
        centers = np.empty((4, 2, 22, 22))
        for c in range(4):
            for k in range(2):
                centers[c, k], _ = karcher_mean(x_train[y_train == c, k])
        scores.append(-airm_squared_distances(x_held, centers))
    return scores


def tangent_scores(train_cov, labels, held_cov):
    reference, iterations = karcher_mean(np.concatenate([x.reshape(-1, 22, 22) for x in train_cov]))
    train_tangent = [vectorize(tangent_at(reference, x)).reshape(len(x), -1) for x in train_cov]
    held_tangent = [vectorize(tangent_at(reference, x)).reshape(len(x), -1) for x in held_cov]
    scores = {
        "airm_tangent_diag": model_scores(train_tangent, labels, held_tangent, "diagonal"),
        "airm_tangent_mahalanobis": model_scores(train_tangent, labels, held_tangent, "shrink_half"),
    }
    return scores, reference, iterations


def summarize(labels, subject, predictions, reference):
    result = {}
    for name, pred in predictions.items():
        match = pred == labels
        confusion = np.bincount(4 * labels + pred, minlength=16).reshape(4, 4)
        recall = confusion.diagonal() / confusion.sum(axis=1)
        ref = predictions[reference]
        result[name] = {
            "correct": int(match.sum()),
            "accuracy": float(match.mean()),
            "macro_recall": float(recall.mean()),
            "per_class_recall": recall.tolist(),
            "per_subject_macro_recall": {
                f"S{i + 1:02d}": float(np.mean([
                    match[(subject == i) & (labels == c)].mean() for c in range(4)
                ])) for i in range(9)
            },
            "confusion": confusion.tolist(),
            "vs_reference": {
                "corrected": int((match & ~(ref == labels)).sum()),
                "new_errors": int((~(match) & (ref == labels)).sum()),
                "net": int((match & ~(ref == labels)).sum() - (~(match) & (ref == labels)).sum()),
            },
        }
    return result


def evaluate_day_folds(day, cov, labels, runs):
    predictions = {name: [] for name in METHODS}
    offsets = np.cumsum([0] + [len(x) for x in labels[:-1]])
    for fold in range(6):
        train_indices = [np.flatnonzero(r != fold) for r in runs]
        test_indices = [np.flatnonzero(r == fold) for r in runs]
        train_cov = [x[i] for x, i in zip(cov, train_indices)]
        held_cov = [x[i] for x, i in zip(cov, test_indices)]
        y_train = [y[i] for y, i in zip(labels, train_indices)]
        log_train = [log_vector(x).reshape(len(x), -1) for x in train_cov]
        log_held = [log_vector(x).reshape(len(x), -1) for x in held_cov]
        direct_train = [vectorize(x).reshape(len(x), -1) for x in train_cov]
        direct_held = [vectorize(x).reshape(len(x), -1) for x in held_cov]

        fold_scores = {
            "frob_nc": nearest_center_scores(direct_train, y_train, direct_held),
            "frob_diag": model_scores(direct_train, y_train, direct_held, "diagonal"),
            "frob_mahalanobis": model_scores(direct_train, y_train, direct_held, "shrink_half"),
            "le_nc": nearest_center_scores(log_train, y_train, log_held),
            "le_diag": model_scores(log_train, y_train, log_held, "diagonal"),
            "le_mahalanobis": model_scores(log_train, y_train, log_held, "shrink_half"),
            "airm_mdm": airm_mdm_scores(train_cov, y_train, held_cov),
        }
        tangent, _, _ = tangent_scores(train_cov, y_train, held_cov)
        fold_scores.update(tangent)
        for name in METHODS:
            for s in range(9):
                predictions[name].append((offsets[s] + test_indices[s], fold_scores[name][s]))
        print(f"{day} fold {fold + 1}/6", flush=True)

    ordered = {}
    for name, chunks in predictions.items():
        scores = np.empty((sum(len(x) for x in labels), 4))
        for idx, score in chunks:
            scores[idx] = score
        ordered[name] = scores
    return ordered


def evaluate_cross_day(train_cov, y_train, test_cov):
    log_train = [log_vector(x).reshape(len(x), -1) for x in train_cov]
    log_test = [log_vector(x).reshape(len(x), -1) for x in test_cov]
    direct_train = [vectorize(x).reshape(len(x), -1) for x in train_cov]
    direct_test = [vectorize(x).reshape(len(x), -1) for x in test_cov]
    scores = {
        "frob_nc": nearest_center_scores(direct_train, y_train, direct_test),
        "frob_diag": model_scores(direct_train, y_train, direct_test, "diagonal"),
        "frob_mahalanobis": model_scores(direct_train, y_train, direct_test, "shrink_half"),
        "le_nc": nearest_center_scores(log_train, y_train, log_test),
        "le_diag": model_scores(log_train, y_train, log_test, "diagonal"),
        "le_mahalanobis": model_scores(log_train, y_train, log_test, "shrink_half"),
        "airm_mdm": airm_mdm_scores(train_cov, y_train, test_cov),
    }
    tangent, _, _ = tangent_scores(train_cov, y_train, test_cov)
    scores.update(tangent)
    return {name: np.concatenate(scores[name]) for name in METHODS}


def main(seed):
    assert seed == 42
    start = time.perf_counter()
    cohorts = list(iv_data(GDF, TRUTH))
    days = {"T": cohorts[0], "E": cohorts[1]}
    labels = {
        day: [np.asarray(y, dtype=int) for _, y, _ in rows]
        for day, rows in days.items()
    }
    runs = {
        day: [np.asarray(r, dtype=int) for _, _, r in rows]
        for day, rows in days.items()
    }
    cov = {
        day: [window_covariances(np.asarray(task, dtype=float)) for task, _, _ in rows]
        for day, rows in days.items()
    }
    for day in ("T", "E"):
        assert sum(len(x) for x in cov[day]) == (2328 if day == "T" else 2368)

    print(f"loaded IV-2a clean trials in {time.perf_counter() - start:.1f}s", flush=True)
    t_scores = evaluate_day_folds("T", cov["T"], labels["T"], runs["T"])
    truth_t = np.concatenate(labels["T"])
    subject_t = np.repeat(np.arange(9), [len(y) for y in labels["T"]])
    pred_t = {name: scores.argmax(axis=1) for name, scores in t_scores.items()}
    result_t = summarize(truth_t, subject_t, pred_t, "le_mahalanobis")
    assert abs(result_t["le_mahalanobis"]["macro_recall"] - 0.6537) < 1e-4
    assert abs(result_t["frob_mahalanobis"]["macro_recall"] - 0.5500) < 1e-4

    e_scores = evaluate_cross_day(cov["T"], labels["T"], cov["E"])
    truth_e = np.concatenate(labels["E"])
    subject_e = np.repeat(np.arange(9), [len(y) for y in labels["E"]])
    pred_e = {name: scores.argmax(axis=1) for name, scores in e_scores.items()}
    result_e = summarize(truth_e, subject_e, pred_e, "le_mahalanobis")

    payload = {
        "seed": seed,
        "scope": "IV-2a 250 Hz direct-template geometry comparison. T same-day leave-run is the primary comparison; "
                 "T-to-E uses the same historical development day and is a cross-day supplement, not an independent test.",
        "data": {
            "iv2a_gdf_sha256": FROZEN.parent.joinpath("erd_measurement_contribution/iv2a_results.json").exists(),
            "n_T": int(len(truth_t)),
            "n_E": int(len(truth_e)),
            "channels": 22,
            "band_hz": [8, 30],
            "windows": "two equal ordered windows in 0.5-3.5 s after cue",
            "covariance": "trace-normalized plus 5% shrinkage toward I/n",
        },
        "methods": {
            "frob_nc": "direct Frobenius nearest class center",
            "frob_diag": "direct Frobenius coordinates with per-subject class variance, 5% shrinkage",
            "frob_mahalanobis": "direct Frobenius coordinates with pooled residual Mahalanobis, 50% shrinkage",
            "le_nc": "LE nearest class center",
            "le_diag": "LE coordinates with per-subject class variance, 5% shrinkage",
            "le_mahalanobis": "LE coordinates with pooled residual Mahalanobis, 50% shrinkage (current rule)",
            "airm_mdm": "AIRM nearest class center with per-window Karcher class means",
            "airm_tangent_diag": "AIRM tangent space at training-only Karcher common reference, diagonal template rule",
            "airm_tangent_mahalanobis": "AIRM tangent space at training-only Karcher common reference, pooled residual Mahalanobis",
        },
        "T_within_day_leave_run": result_t,
        "T_to_E": result_e,
        "elapsed_s": time.perf_counter() - start,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "results.json").open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    np.savez_compressed(
        OUT / "predictions.npz",
        T_label=truth_t,
        T_subject=subject_t,
        T_run=np.concatenate(runs["T"]),
        E_label=truth_e,
        E_subject=subject_e,
        **{f"T_{name}_score": value for name, value in t_scores.items()},
        **{f"E_{name}_score": value for name, value in e_scores.items()},
    )
    print("T same-day macro recall (%):", flush=True)
    for name in METHODS:
        print(f"  {name:28s} {100 * result_t[name]['macro_recall']:.2f}", flush=True)
    print("T-to-E macro recall (%):", flush=True)
    for name in METHODS:
        print(f"  {name:28s} {100 * result_e[name]['macro_recall']:.2f}", flush=True)
    print(f"total {time.perf_counter() - start:.1f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", required=True, type=int, choices=[42])
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        main(args.seed)
