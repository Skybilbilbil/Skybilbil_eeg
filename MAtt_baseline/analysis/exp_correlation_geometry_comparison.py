"""Compare power, direct correlation, and log-correlation features under one readout."""

import argparse
import io
import json
import struct
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import mne
import numpy as np
from scipy.io import loadmat
from scipy.linalg import cholesky
from scipy.signal import butter, sosfiltfilt
from threadpoolctl import threadpool_limits

from audit_mounting_sites import BANDS, BASELINE, FS, TASK, load_record
from exp_erd_measurement_contribution import (
    estimate_baseline,
    power_views,
    residual_covariance,
    centroid_statistics,
    measure_distance,
)
from finalize_measurement_decoder import OUT as FROZEN


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "MAtt_baseline/results/correlation_geometry_comparison"
GDF_ZIP = ROOT.parent / "EEG_Data/BCI_IIa/BCICIV_2a_gdf.zip"
TRUTH_ZIP = FROZEN.parent / "erd_same_session_fit/true_labels.zip"
MI4_FOLDER = ROOT / "saved_data/zju_mi4"
MI4_CHANNELS = ROOT / "saved_data/zju_mi4/62channels_gNautilus.ced"
MI4_EEG_OFFSET = 200
MI4_FS = 256
MI4_TRIALS = 80

ARMS = (
    "task_power",
    "adjusted_power",
    "corr_direct",
    "corr_log",
    "adjusted_plus_direct",
    "adjusted_plus_log",
)


def band_measurements_dual(pre, task, fs):
    """Return pre power, task power, direct correlation, and log-correlation coords."""
    prestimulus, task_power, direct, logged = [], [], [], []
    row, col = np.triu_indices(pre.shape[1])
    weight = np.where(row == col, 1.0, np.sqrt(2.0))
    for low, high in BANDS:
        sos = butter(4, (low, high), btype="bandpass", output="sos", fs=fs)
        pre_band = sosfiltfilt(sos, pre, axis=-1)
        prestimulus.append(10 * np.log10(np.var(pre_band, axis=-1)))
        post_band = sosfiltfilt(sos, task, axis=-1)
        windows = np.stack(np.split(post_band, 2, axis=-1), axis=1)
        windows -= windows.mean(axis=-1, keepdims=True)
        cov = windows @ windows.swapaxes(-2, -1) / windows.shape[-1]
        var = np.diagonal(cov, axis1=-2, axis2=-1)
        scale = np.sqrt(var)
        corr = cov / (scale[..., None] * scale[..., None, :])
        np.testing.assert_allclose(np.diagonal(corr, axis1=-2, axis2=-1), 1.0, atol=1e-12)
        task_power.append(10 * np.log10(var))
        corr = 0.95 * corr + 0.05 * np.eye(corr.shape[-1])
        eig, basis = np.linalg.eigh(corr)
        log_corr = (basis * np.log(eig)[..., None, :]) @ basis.swapaxes(-2, -1)
        direct.append(corr[..., row, col] * weight)
        logged.append(log_corr[..., row, col] * weight)
    return (
        np.stack(prestimulus, axis=1),
        np.stack(task_power, axis=2),
        np.stack(direct, axis=2).reshape(len(pre), -1),
        np.stack(logged, axis=2).reshape(len(pre), -1),
    )


def measured_iv2a(folder, official, number, day):
    record, digest = load_record(folder, number, day, official)
    raw = mne.io.read_raw_gdf(folder / f"A{number:02d}{day}.gdf", verbose="ERROR")
    events, codes = mne.events_from_annotations(raw, verbose="ERROR")
    starts = events[events[:, 2] == codes["768"], 0]
    signal = raw.get_data(picks=np.arange(22))

    def epoch(window):
        offset = np.arange(round(window[0] * FS), round(window[1] * FS))
        return signal[:, starts[:, None] + offset].transpose(1, 0, 2)

    pre, power, direct, logged = band_measurements_dual(epoch(BASELINE), epoch(TASK), FS)
    return {
        "pre": pre,
        "power": power,
        "corr_direct": direct,
        "corr_log": logged,
        "hash": digest,
        "labels": record["labels"],
        "clean": record["clean"],
        "runs": record["runs"],
    }


def measured_mi4(path, picks, labelled):
    with path.open("rb") as stream:
        header = stream.read(MI4_EEG_OFFSET)
    matlab_header = header[:128]
    n_values = 62 * 1280 * MI4_TRIALS
    assert len(header) == MI4_EEG_OFFSET and header[126:128] == b"IM"
    assert header[184:192] == b"EEG_data"
    assert struct.unpack_from("<3I", header, 160) == (62, 1280, 240)
    assert path.stat().st_size == MI4_EEG_OFFSET + n_values * 4
    signal = np.fromfile(path, dtype="<f4", count=n_values, offset=MI4_EEG_OFFSET)
    assert np.isfinite(signal).all() and np.max(np.abs(signal)) < 1e6
    signal = signal.reshape((62, 1280, MI4_TRIALS), order="F")
    signal = signal[picks].transpose(2, 0, 1).astype(np.float64)
    pre, power, direct, logged = band_measurements_dual(
        signal[..., :MI4_FS], signal[..., 3 * MI4_FS // 2:9 * MI4_FS // 2], MI4_FS)
    record = {
        "pre": pre,
        "power": power,
        "corr_direct": direct,
        "corr_log": logged,
        "clean": np.ones(MI4_TRIALS, dtype=bool),
    }
    if labelled:
        # Release order: left hand, right hand, tongue, feet.
        labels = loadmat(io.BytesIO(matlab_header + path.with_suffix(".labels").read_bytes()),
                         variable_names=["labels"])["labels"].ravel().astype(int) - 1
        assert np.array_equal(np.bincount(labels[:MI4_TRIALS], minlength=4), [20] * 4)
        record["labels"] = np.array([0, 1, 3, 2])[labels[:MI4_TRIALS]]
    return record


def fit_view(blocks, labels):
    stats = [centroid_statistics(train_values, labels) for train_values, _ in blocks]
    b = np.concatenate([x[0] for x in stats], axis=-1)
    delta = np.concatenate([x[1] for x in stats], axis=-1)
    v = np.concatenate([x[2] for x in stats], axis=-1)
    train_values = [np.concatenate([block[0][i] for block in blocks], axis=-1)
                    for i in range(len(labels))]
    held_values = [np.concatenate([block[1][i] for block in blocks], axis=-1)
                   for i in range(len(blocks[0][1]))]
    factor = cholesky(residual_covariance(train_values, labels, b, delta, v), lower=True)
    result = []
    for i, x in enumerate(held_values):
        distances, _, _ = measure_distance(x, b[i], delta[i], v[i], factor)
        result.append(distances)
    return result


def evaluate_records(train, held, by_run):
    """Fit all parameters inside each fold; return one prediction array per arm."""
    offsets = np.cumsum([0] + [int(r["clean"].sum()) for r in held[:-1]])
    total = sum(int(r["clean"].sum()) for r in held)
    scores = {name: np.full((total, 4), np.nan) for name in ARMS}
    truth = np.concatenate([r["labels"][r["clean"]] for r in held])
    subject = np.concatenate([np.full(int(r["clean"].sum()), i) for i, r in enumerate(held)])
    folds = range(6) if by_run else (None,)
    for fold in folds:
        train_sets, held_sets = [], []
        for record in train:
            if fold is None:
                use = np.ones(int(record["clean"].sum()), dtype=bool)
            else:
                clean_runs = record["runs"][record["clean"]]
                use = clean_runs != fold
            train_sets.append((use, record))
        for record in held:
            if fold is None:
                use = np.ones(int(record["clean"].sum()), dtype=bool)
            else:
                clean_runs = record["runs"][record["clean"]]
                use = clean_runs == fold
            held_sets.append((use, record))

        # Fit baseline coefficients on the training fold only, for every subject.
        adjusted_train, adjusted_held = [], []
        for (use_train, tr), (use_held, he) in zip(train_sets, held_sets):
            baseline, slope = estimate_baseline(
                tr["pre"][tr["clean"]][use_train],
                tr["power"][tr["clean"]][use_train],
                tr["labels"][tr["clean"]][use_train],
            )
            adjusted_train.append(power_views(
                tr["pre"][tr["clean"]][use_train],
                tr["power"][tr["clean"]][use_train],
                baseline,
                slope,
            )["adjusted"])
            adjusted_held.append(power_views(
                he["pre"][he["clean"]][use_held],
                he["power"][he["clean"]][use_held],
                baseline,
                slope,
            )["adjusted"])

        train_power = [tr["power"][tr["clean"]][use] for use, tr in train_sets]
        held_power = [he["power"][he["clean"]][use] for use, he in held_sets]
        train_direct = [tr["corr_direct"][tr["clean"]][use] for use, tr in train_sets]
        held_direct = [he["corr_direct"][he["clean"]][use] for use, he in held_sets]
        train_log = [tr["corr_log"][tr["clean"]][use] for use, tr in train_sets]
        held_log = [he["corr_log"][he["clean"]][use] for use, he in held_sets]
        labels = [tr["labels"][tr["clean"]][use] for use, tr in train_sets]

        views = {
            "task_power": [([x.reshape(len(x), -1) for x in train_power],
                            [x.reshape(len(x), -1) for x in held_power])],
            "adjusted_power": [(adjusted_train, adjusted_held)],
            "corr_direct": [(train_direct, held_direct)],
            "corr_log": [(train_log, held_log)],
            "adjusted_plus_direct": [(adjusted_train, adjusted_held), (train_direct, held_direct)],
            "adjusted_plus_log": [(adjusted_train, adjusted_held), (train_log, held_log)],
        }
        for name in ARMS:
            parts = fit_view(views[name], labels)
            for i, (part, use) in enumerate(zip(parts, held_sets)):
                idx = offsets[i] + np.flatnonzero(use[0])
                scores[name][idx] = part
    assert all(np.isfinite(x).all() for x in scores.values())
    return scores, truth, subject


def summarize(labels, subject, predictions, reference):
    result = {}
    base = predictions[reference]
    for name, pred in predictions.items():
        match = pred == labels
        confusion = np.bincount(4 * labels + pred, minlength=16).reshape(4, 4)
        recall = confusion.diagonal() / confusion.sum(axis=1)
        ref = base == labels
        result[name] = {
            "correct": int(match.sum()),
            "accuracy": float(match.mean()),
            "average_recall": float(recall.mean()),
            "per_class_recall": recall.tolist(),
            "per_subject_macro_recall": {
                f"S{i + 1:02d}": float(np.mean([
                    match[(subject == i) & (labels == c)].mean() for c in range(4)
                ])) for i in range(len(np.unique(subject)))
            },
            "confusion": confusion.tolist(),
            "vs_reference": {
                "corrected": int((match & ~ref).sum()),
                "new_errors": int((~match & ref).sum()),
                "net": int((match & ~ref).sum() - (~match & ref).sum()),
            },
        }
    return result


def run_iv2a(seed):
    expected_hashes = json.loads(
        (FROZEN.parent / "erd_measurement_contribution/iv2a_results.json").read_text()
    )["config"]["inputs"]
    with TemporaryDirectory() as folder, ZipFile(GDF_ZIP) as archive, ZipFile(TRUTH_ZIP) as official:
        archive.extractall(folder)
        days = {
            day: [measured_iv2a(Path(folder), official, i, day) for i in range(1, 10)]
            for day in ("T", "E")
        }
    for day in ("T", "E"):
        for i, row in enumerate(days[day], start=1):
            assert row["hash"] == expected_hashes[day][f"S{i:02d}"]
    results = {}
    predictions = {}
    for setting, train, held, by_run in (
        ("T_within_day", days["T"], days["T"], True),
        ("T_to_E", days["T"], days["E"], False),
    ):
        scores, labels, subject = evaluate_records(train, held, by_run)
        predictions[setting] = (scores, labels, subject)
        pred = {name: scores[name].argmin(axis=1) for name in ARMS}
        results[setting] = summarize(labels, subject, pred, "adjusted_plus_log")
        print(setting, {name: round(100 * results[setting][name]["average_recall"], 2)
                        for name in ARMS}, flush=True)
    return results, predictions


def mi4_picks():
    names = [line.split()[1].upper() for line in MI4_CHANNELS.read_text().splitlines()[1:] if line.strip()]
    from audit_mounting_sites import BCI2A_CHANNELS
    return [names.index(name.upper()) for name in BCI2A_CHANNELS]


def run_mi4():
    picks = mi4_picks()
    train = [measured_mi4(MI4_FOLDER / f"s{s:02d}_d1.prefix", picks, True) for s in range(1, 16)]
    held = [measured_mi4(MI4_FOLDER / f"s{s:02d}_d2.prefix", picks, True) for s in range(1, 16)]
    scores, labels, subject = evaluate_records(train, held, False)
    pred = {name: scores[name].argmin(axis=1) for name in ARMS}
    results = summarize(labels, subject, pred, "adjusted_plus_log")
    print("MI4_T_to_E", {name: round(100 * results[name]["average_recall"], 2) for name in ARMS}, flush=True)
    return results, scores, labels, subject


def main(seed):
    assert seed == 42
    OUT.mkdir(parents=True, exist_ok=True)
    iv_results, iv_pred = run_iv2a(seed)
    # Reuse the historical adjusted-power / log-correlation / joint readout as verification.
    assert abs(iv_results["T_to_E"]["adjusted_power"]["average_recall"] - 0.4823) < 1e-4
    assert abs(iv_results["T_to_E"]["corr_log"]["average_recall"] - 0.6232) < 1e-4
    assert abs(iv_results["T_to_E"]["adjusted_plus_log"]["average_recall"] - 0.6424) < 1e-4
    mi4_results, mi4_scores, mi4_labels, mi4_subject = run_mi4()
    assert abs(mi4_results["adjusted_power"]["average_recall"] - 0.4300) < 1e-4
    assert abs(mi4_results["corr_log"]["average_recall"] - 0.4675) < 1e-4
    assert abs(mi4_results["adjusted_plus_log"]["average_recall"] - 0.4958) < 1e-4

    payload = {
        "seed": seed,
        "scope": "Development comparison on IV-2a (T leave-run and T-to-E) and MI4 (day1-to-day2). "
                 "All arms use the same direct-template readout: personal background and class template, "
                 "5% variance shrinkage, pooled residual Mahalanobis with 50% shrinkage.",
        "features": {
            "task_power": "direct task-window single-channel power, 88 coordinates",
            "adjusted_power": "task power adjusted by the training-fold baseline slope, 88 coordinates",
            "corr_direct": "vectorized 0.95*corr+0.05*I, 1,012 coordinates",
            "corr_log": "vectorized matrix logarithm of 0.95*corr+0.05*I, 1,012 coordinates",
            "adjusted_plus_direct": "adjusted power concatenated with direct correlation, 1,100 coordinates",
            "adjusted_plus_log": "adjusted power concatenated with log correlation, 1,100 coordinates",
        },
        "IV2a": iv_results,
        "MI4": mi4_results,
        "elapsed_note": "IV-2a uses the 250 Hz raw GDF; MI4 uses the archived 256 Hz prefix recordings and 22 matching channels.",
    }
    with (OUT / "results.json").open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    arrays = {"MI4_label": mi4_labels, "MI4_subject": mi4_subject,
              **{f"MI4_{name}_score": mi4_scores[name] for name in ARMS}}
    for setting, (scores, labels, subject) in iv_pred.items():
        arrays[f"IV2a_{setting}_label"] = labels
        arrays[f"IV2a_{setting}_subject"] = subject
        arrays.update({f"IV2a_{setting}_{name}_score": scores[name] for name in ARMS})
    np.savez_compressed(OUT / "predictions.npz", **arrays)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", required=True, type=int, choices=[42])
    with threadpool_limits(limits=1):
        main(parser.parse_args().seed)
