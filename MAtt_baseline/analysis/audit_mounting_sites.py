"""Check project electrode sites on public recordings, without fitting a decoder."""

import argparse
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import mne
import numpy as np
from scipy.io import loadmat
from scipy.signal import butter, sosfiltfilt, welch

from audit_sensor_band_contrasts import BCI2A_CHANNELS, DATA, FOLD_EVIDENCE


OUT = Path(__file__).resolve().parents[1] / "results" / "mounting_sites"
SITES = ("C3", "Cz", "C4", "FCz")
CLASSES = ("left_hand", "right_hand", "feet", "tongue")
SUBJECTS = [f"S{subject:02d}" for subject in range(1, 10)]
FS = 250
BASELINE = (0.5, 1.5)
TASK = (2.5, 5.5)
BANDS = ((8, 13), (13, 30))
MONTAGES = {
    "target_4": [BCI2A_CHANNELS.index(site) for site in SITES],
    "original_22": list(range(22)),
}


def window_band_power(raw, starts):
    """Return pre-cue and task power (trial, band, channel), and task epochs."""
    epochs = []
    powers = []
    for start, end in (BASELINE, TASK):
        offsets = np.arange(round(start * FS), round(end * FS))
        samples = raw[:, starts[:, None] + offsets].transpose(1, 0, 2)
        assert np.isfinite(samples).all()
        epochs.append(samples)
        freq, psd = welch(samples, fs=FS, nperseg=FS, noverlap=FS // 2)
        bands = [(freq >= low) & (freq <= high) for low, high in BANDS]
        powers.append(np.stack([np.trapezoid(psd[..., band], freq[band], axis=-1)
                                for band in bands], axis=1))
    assert np.min(powers) > 0
    return powers[0], powers[1], epochs[1]


def load_record(folder, number, part, official=None):
    name = f"A{number:02d}{part}"
    path = folder / f"{name}.gdf"
    raw = mne.io.read_raw_gdf(path, verbose="ERROR")
    assert raw.info["sfreq"] == FS and len(raw.ch_names) == 25
    # Some GDF header locations are numeric. Verify the named electrodes in
    # the published acquisition order before applying the full montage.
    for position, channel in enumerate(raw.ch_names[:22]):
        assert channel.startswith("EEG-")
        suffix = channel.removeprefix("EEG-")
        assert suffix.isdecimal() or suffix == BCI2A_CHANNELS[position]
    events, codes = mne.events_from_annotations(raw, verbose="ERROR")
    events = events[:, [0, 2]]
    starts = events[events[:, 1] == codes["768"], 0]
    markers = ("769", "770", "771", "772") if part == "T" else ("783",)
    cues = events[np.isin(events[:, 1], [codes[marker] for marker in markers])]
    np.testing.assert_array_equal(cues[:, 0] - starts, np.full(288, 2 * FS))
    run_starts = events[events[:, 1] == codes["32766"], 0][-6:]
    runs = np.searchsorted(run_starts, starts, side="right") - 1
    np.testing.assert_array_equal(runs, np.repeat(np.arange(6), 48))

    label_key = "y_train" if part == "T" else "y_test"
    original = loadmat(DATA / f"BCIC_S{number:02d}_{part}.mat", variable_names=[label_key])
    labels = original[label_key].ravel().astype(int)
    if official is not None:
        organizer = loadmat(io.BytesIO(official.read(f"{name}.mat")))["classlabel"].ravel().astype(int) - 1
        np.testing.assert_array_equal(labels, organizer)
    else:
        assert part == "T", "E has no class cue in the GDF and requires organizer labels."
    if part == "T":
        by_code = {codes[marker]: cls for cls, marker in enumerate(markers)}
        np.testing.assert_array_equal(labels, [by_code[code] for code in cues[:, 1]])
    for run in range(6):
        np.testing.assert_array_equal(np.bincount(labels[runs == run], minlength=4), [12] * 4)

    marks = events[events[:, 1] == codes.get("1023", -1), 0]
    artifact = np.isin(starts, marks)
    np.testing.assert_array_equal(starts[artifact], marks)
    baseline, task_power, task = window_band_power(raw.get_data(picks=np.arange(22)), starts)
    erd = 10 * np.log10(task_power / baseline)
    record = {"beta": erd[:, 1], "labels": labels, "runs": runs, "clean": ~artifact}
    if part == "T":
        record.update(task=task, baseline_db=10 * np.log10(baseline),
                      task_db=10 * np.log10(task_power), erd_db=erd)
    return record, hashlib.sha256(path.read_bytes()).hexdigest()


def unit(values):
    norm = np.linalg.norm(values, axis=-1, keepdims=True)
    return values / np.maximum(norm, np.finfo(float).tiny)


def topology(values, labels, keep):
    selected = [values[keep & (labels == cls)] for cls in range(4)]
    assert min(map(len, selected)) > 0
    means = np.stack([group.mean(axis=0) for group in selected])
    return means - means.mean(axis=0)


def relative_power(beta, picks):
    values = beta[:, picks]
    return values - values.mean(axis=1, keepdims=True)


def scalp_check(days, picks, exclude_marked):
    """Class means and run-halved reproducibility for every subject."""
    profiles = {}
    halves = {}
    hand = {}
    c3 = picks.index(BCI2A_CHANNELS.index("C3"))
    c4 = picks.index(BCI2A_CHANNELS.index("C4"))
    for part, records in days.items():
        profiles[part], halves[part], hand[part] = [], [], []
        for record in records:
            values = relative_power(record["beta"], picks)
            keep = record["clean"] if exclude_marked else np.ones(288, dtype=bool)
            contrasts = topology(values, record["labels"], keep)
            profiles[part].append(unit(contrasts))
            hand[part].append(float(np.diff((contrasts[:, c4] - contrasts[:, c3])[:2])[0]))
            pairs = [
                unit(topology(values, record["labels"], keep & (record["runs"] % 2 == half)))
                for half in (0, 1)
            ]
            halves[part].append(np.sum(pairs[0] * pairs[1], axis=-1))

    cross_day = np.einsum("ecd,tcd->etc", profiles["E"], profiles["T"])
    own = cross_day[np.arange(9), np.arange(9)]
    others = (cross_day.sum(axis=1) - own) / 8
    return {
        "hand_beta_lateralization_db": hand,
        "hand_beta_positive_count": {part: int((np.asarray(x) > 0).sum()) for part, x in hand.items()},
        "cosine_E_by_T_by_class": cross_day.tolist(),
        "own_by_subject_class": own.tolist(),
        "other8_by_subject_class": others.tolist(),
        "own_mean_by_class": own.mean(axis=0).tolist(),
        "other8_mean_by_class": others.mean(axis=0).tolist(),
        "own_greater_count_by_class": (own > others).sum(axis=0).tolist(),
        "odd_even_run_cosine_by_subject_class": {part: np.asarray(x).tolist() for part, x in halves.items()},
        "odd_even_run_mean_by_class": {part: np.mean(x, axis=0).tolist() for part, x in halves.items()},
    }


def window_log_covariances(task, picks, count):
    """Equal task windows, using a fixed ridge and Frobenius coordinates."""
    sos = butter(4, [8, 30], btype="bandpass", fs=FS, output="sos")
    signal = sosfiltfilt(sos, task[:, picks], axis=-1)
    windows = np.stack(np.split(signal, count, axis=-1), axis=1)
    windows -= windows.mean(axis=-1, keepdims=True)
    cov = windows @ windows.swapaxes(-2, -1)
    trace = np.trace(cov, axis1=-2, axis2=-1)
    assert np.min(trace) > 0
    dimension = len(picks)
    cov = 0.95 * cov / trace[..., None, None] + 0.05 * np.eye(dimension) / dimension
    eigenvalues, eigenvectors = np.linalg.eigh(cov)
    log_cov = (eigenvectors * np.log(eigenvalues)[..., None, :]) @ eigenvectors.swapaxes(-2, -1)
    row, col = np.triu_indices(dimension)
    return log_cov[..., row, col] * np.where(row == col, 1.0, np.sqrt(2.0))


def two_window_log_covariance(task, picks):
    return window_log_covariances(task, picks, 2).reshape(task.shape[0], -1)


def template_check(records, feature, order):
    """Compare directions on the existing T validation fold (no E trial involved)."""
    values = [feature(record) for record in records]
    validation = np.isin(np.arange(9 * 288).reshape(9, 288), order[:388])
    training = [~val & r["clean"] for val, r in zip(validation, records)]
    directions = np.stack([topology(x, r["labels"], use) for x, r, use in zip(values, records, training)])
    rows = []
    for subject, (x, record, train, val) in enumerate(zip(values, records, training, validation)):
        y = record["labels"]
        use = val & record["clean"]
        other = directions[np.arange(9) != subject]
        templates = {
            "self": unit(directions[subject])[None],
            "mean_other": unit(other.mean(axis=0))[None],
            "mismatched": unit(other),
        }
        # Same target centering and unit score scale in every arm. The score
        # is a margin for the labelled class, not a four-class prediction.
        trials = unit(x[use] - x[train].mean(axis=0))
        scores = {}
        for arm, template in templates.items():
            similarity = np.einsum("nd,acd->anc", trials, template)
            same = similarity[:, np.arange(use.sum()), y[use]]
            margin = same - (similarity.sum(axis=-1) - same) / 3
            by_class = [margin[:, y[use] == cls].mean() for cls in range(4)]
            assert np.isfinite(by_class).all()
            scores[arm] = list(map(float, by_class))
        rows.append({"subject": SUBJECTS[subject], "train": int(train.sum()), "validation": int(use.sum()),
                     "validation_by_class": np.bincount(y[use], minlength=4).tolist(), **scores})
    arms = ("self", "mean_other", "mismatched")
    matrices = {arm: np.stack([row[arm] for row in rows]) for arm in arms}
    self_mean = matrices["self"].mean(axis=1)
    return {
        "by_subject": rows,
        "mean_by_class": {arm: m.mean(axis=0).tolist() for arm, m in matrices.items()},
        "mean": {arm: float(m.mean()) for arm, m in matrices.items()},
        "self_greater_count": {arm: int((self_mean > matrices[arm].mean(axis=1)).sum()) for arm in arms[1:]},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True, choices=[42])
    parser.add_argument("--gdf-dir", type=Path, required=True)
    parser.add_argument("--labels-zip", type=Path, required=True)
    args = parser.parse_args()
    days = {}
    input_hashes = {}
    with ZipFile(args.labels_zip) as official:
        for part in ("T", "E"):
            days[part] = []
            for number in range(1, 10):
                record, digest = load_record(args.gdf_dir, number, part, official)
                days[part].append(record)
                input_hashes[f"A{number:02d}{part}.gdf"] = digest

    order = np.random.default_rng(args.seed).permutation(2592)
    labels_t = np.concatenate([record["labels"] for record in days["T"]])
    with np.load(FOLD_EVIDENCE) as reference_fold:
        np.testing.assert_array_equal(labels_t[order[:388]], reference_fold["yva"])
    analysis = {}
    for name, picks in MONTAGES.items():
        print(f"Computing public-recording checks for {name}", flush=True)
        scalp = scalp_check(days, picks, exclude_marked=True)
        all_trials = scalp_check(days, picks, exclude_marked=False)
        analysis[name] = {
            "sites": [BCI2A_CHANNELS[idx] for idx in picks],
            "scalp_primary": scalp,
            "scalp_all_trials": all_trials,
            "t_template_beta": template_check(days["T"], lambda r: relative_power(r["beta"], picks), order),
            "t_template_covariance": template_check(days["T"], lambda r: two_window_log_covariance(r["task"], picks), order),
        }
    for key in ("scalp_primary", "scalp_all_trials"):
        np.testing.assert_allclose(analysis["target_4"][key]["hand_beta_lateralization_db"]["T"],
                                   analysis["original_22"][key]["hand_beta_lateralization_db"]["T"])
        np.testing.assert_allclose(analysis["target_4"][key]["hand_beta_lateralization_db"]["E"],
                                   analysis["original_22"][key]["hand_beta_lateralization_db"]["E"])

    meta = {
        "source": "BCI Competition IV-2a raw GDF with organizer labels",
        "organizer_labels_url": "https://www.bbci.de/competition/iv/results/ds2a/true_labels.zip",
        "labels_zip_sha256": hashlib.sha256(args.labels_zip.read_bytes()).hexdigest(),
        "gdf_sha256": input_hashes,
        "subjects": SUBJECTS,
        "classes_order": CLASSES,
        "sampling_hz": FS,
        "baseline_seconds_from_trial_start": BASELINE,
        "task_seconds_from_trial_start": TASK,
        "raw_reference": "Left mastoid; no re-reference or EA",
        "band_power": "Welch Hann, 250 samples, 125 overlap; 13–30 Hz, task/baseline in dB",
        "template_fold": "T only, seed42 existing 2204/388 fold before filtering marked artifacts",
        "artifact_mark": 1023,
        "retained_by_day_subject_class": {
            part: [np.bincount(r["labels"][r["clean"]], minlength=4).tolist() for r in rows]
            for part, rows in days.items()
        },
        "scope": "Descriptive same-cohort recording comparison; T-only diagnostic margins. No decoder or prototype EEG.",
    }
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "results.json").open("x", encoding="utf-8") as stream:
        json.dump({"meta": meta, "analysis": analysis}, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
