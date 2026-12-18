"""Test the contribution of separately measured EEG power and correlation."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import mne
import numpy as np
from scipy.linalg import cholesky
from scipy.signal import butter, sosfiltfilt

from audit_erd_template_decoder import estimate_person
from audit_mounting_sites import BANDS, BASELINE, CLASSES, FS, SUBJECTS, TASK, load_record
from finalize_measurement_decoder import measure_distance


OUT = Path(__file__).resolve().parents[1] / "results" / "erd_measurement_contribution"
CONTRASTS = {
    "baseline_adjustment_vs_trial_ratio": ("ratio__own", "adjusted__own"),
    "baseline_adjustment_vs_task_power": ("power__own", "adjusted__own"),
    "person_power_template": ("adjusted__shared", "adjusted__own"),
    "person_correlation_template": ("correlation__shared", "correlation__own"),
    "person_joint_template": ("joint__shared", "joint__own"),
    "power_added_to_correlation": ("correlation__own", "joint__own"),
    "correlation_added_to_power": ("adjusted__own", "joint__own"),
    "person_power_in_joint": ("joint__shared_power", "joint__own"),
    "person_correlation_in_joint": ("joint__shared_correlation", "joint__own"),
    "person_background_in_joint": ("joint__shared_background", "joint__own"),
    "person_variance_in_joint": ("joint__shared_variance", "joint__own"),
}


def band_measurements(pre, task, fs):
    """Return pre-cue power, task power, and correlation in the same bands."""
    prestimulus, task_power, correlation = [], [], []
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
        row, col = np.triu_indices(corr.shape[-1])
        correlation.append(log_corr[..., row, col] * np.where(row == col, 1.0, np.sqrt(2)))
    return (np.stack(prestimulus, axis=1), np.stack(task_power, axis=2),
            np.stack(correlation, axis=2).reshape(len(pre), -1))


def measured_iv2a(folder, official, number, day):
    record, digest = load_record(folder, number, day, official)
    raw = mne.io.read_raw_gdf(folder / f"A{number:02d}{day}.gdf", verbose="ERROR")
    events, codes = mne.events_from_annotations(raw, verbose="ERROR")
    starts = events[events[:, 2] == codes["768"], 0]
    signal = raw.get_data(picks=np.arange(22))
    def epoch(window):
        offset = np.arange(round(window[0] * FS), round(window[1] * FS))
        return signal[:, starts[:, None] + offset].transpose(1, 0, 2)
    pre, power, correlation = band_measurements(epoch(BASELINE), epoch(TASK), FS)
    return {"pre": pre, "power": power, "correlation": correlation, "hash": digest,
            **{k: record[k] for k in ("labels", "clean", "runs")}}


def within_class(values, labels):
    centers = np.stack([values[labels == c].mean(axis=0) for c in range(4)])
    return values - centers[labels]


def estimate_baseline(pre, power, labels):
    # Fit each person/window/band slope from paired within-class fluctuations.
    pre_residual = within_class(pre, labels)[:, None]
    power_residual = within_class(power, labels)
    cross = (pre_residual * power_residual).sum(axis=(0, -1))
    baseline_variance = (pre_residual ** 2).sum(axis=(0, -1))
    return pre.mean(axis=0), np.clip(cross / baseline_variance, 0.0, 1.0)


def power_views(pre, power, baseline, slope):
    b = (pre - baseline)[:, None]
    n = len(pre)
    return {
        "pre": pre.reshape(n, -1),
        "power": power.reshape(n, -1),
        "ratio": (power - b).reshape(n, -1),
        "adjusted": (power - slope[None, ..., None] * b).reshape(n, -1),
    }


def centroid_statistics(values, labels):
    return tuple(map(np.stack, zip(*(estimate_person(x, y) for x, y in zip(values, labels)))))


def residual_covariance(values, labels, b, delta, v):
    residual = np.concatenate([(x - center - d[y]) / np.sqrt(var)
                               for x, y, center, d, var in zip(values, labels, b, delta, v)])
    covariance = residual.T @ residual / len(residual)
    return (covariance + np.eye(covariance.shape[0])) / 2


def distances(held, b, delta, v, factor, controls):
    """Alter only the measured term named by an arm; all scoring uses the same rule."""
    by_arm = {"background_only": [], **{k: [] for k in controls}}
    for i, x in enumerate(held):
        for name, (centers, directions, variances) in controls.items():
            score, white, _ = measure_distance(x, centers[i], directions[i], variances[i], factor)
            by_arm[name].append(score)
            if name == "own":
                by_arm["background_only"].append((white ** 2).mean(axis=-1))
    return by_arm


def ordinary_controls(b, delta, v):
    n = len(delta)
    return {
        "own": (b, delta, v),
        "shared": (b, np.broadcast_to(delta.mean(axis=0), delta.shape), v),
        "others": (b, (delta.sum(axis=0) - delta) / (n - 1), v),
        "mismatched": (b, np.roll(delta, -1, axis=0), v),
    }


def one_view(train, y_train, held):
    b, delta, v = centroid_statistics(train, y_train)
    factor = cholesky(residual_covariance(train, y_train, b, delta, v), lower=True)
    return distances(held, b, delta, v, factor, ordinary_controls(b, delta, v))


def score_split(train, held, fit_masks, query_masks):
    labels = [row["labels"][idx] for row, idx in zip(train, fit_masks)]
    measured_train, measured_held, slopes = [], [], []
    for record, future, include, query, y in zip(train, held, fit_masks, query_masks, labels):
        train_pre, train_power = record["pre"][include], record["power"][include]
        baseline, slope = estimate_baseline(train_pre, train_power, y)
        slopes.append(slope)
        measured_train.append(power_views(train_pre, train_power, baseline, slope))
        measured_held.append(power_views(future["pre"][query], future["power"][query], baseline, slope))
    results = {}
    for mode in ("pre", "power", "ratio"):
        results[mode] = one_view([view[mode] for view in measured_train], labels,
                                 [view[mode] for view in measured_held])

    train_ratio = [row["correlation"][mask] for row, mask in zip(train, fit_masks)]
    held_ratio = [row["correlation"][mask] for row, mask in zip(held, query_masks)]
    train_power = [view["adjusted"] for view in measured_train]
    held_power = [view["adjusted"] for view in measured_held]
    r_size = train_ratio[0].shape[-1]
    r, p = slice(0, r_size), slice(r_size, None)
    b, delta, v = (np.concatenate((a, b), axis=-1) for a, b in
                   zip(centroid_statistics(train_ratio, labels), centroid_statistics(train_power, labels)))
    joint = [np.concatenate(pair, axis=-1) for pair in zip(train_ratio, train_power)]
    future = [np.concatenate(pair, axis=-1) for pair in zip(held_ratio, held_power)]
    cov = residual_covariance(joint, labels, b, delta, v)
    factor = cholesky(cov, lower=True)
    controls = ordinary_controls(b, delta, v)
    average = controls["shared"][1]
    controls.update(
        shared_power=(b, np.concatenate((delta[..., r], average[..., p]), axis=-1), v),
        shared_correlation=(b, np.concatenate((average[..., r], delta[..., p]), axis=-1), v),
        shared_background=(np.broadcast_to(b.mean(axis=0), b.shape), delta, v),
        shared_variance=(b, delta, np.broadcast_to(v.mean(axis=0), v.shape)),
    )
    results["joint"] = distances(future, b, delta, v, factor, controls)
    # The principal covariance blocks keep every retained estimate fixed.
    results["correlation"] = distances(
        held_ratio, b[:, r], delta[..., r], v[:, r], factor[r, r],
        ordinary_controls(b[:, r], delta[..., r], v[:, r]))
    results["adjusted"] = distances(
        held_power, b[:, p], delta[..., p], v[:, p], cholesky(cov[p, p], lower=True),
        ordinary_controls(b[:, p], delta[..., p], v[:, p]))
    n_dims = joint[0].shape[-1]
    for full, partial in zip(results["joint"]["own"], results["correlation"]["own"]):
        # Block Cholesky decomposes the full squared distance into the
        # correlation distance plus the remaining conditional power distance.
        assert np.min(full * n_dims - partial * r_size) > -1e-8
    return {f"{view}__{name}": x for view, arms in results.items() for name, x in arms.items()}, np.stack(slopes)


def evaluate(train, held, by_run=False):
    all_values, people, ids, slopes = {}, [], [], []
    for fold in range(6) if by_run else (None,):
        fit = [r["clean"] & (r["runs"] != fold) if by_run else r["clean"] for r in train]
        test = [r["clean"] & (r["runs"] == fold) if by_run else r["clean"] for r in held]
        if by_run:
            assert all(not (a & b).any() for a, b in zip(fit, test))
        scores, slope = score_split(train, held, fit, test)
        slopes.append(slope)
        for arm, rows in scores.items():
            all_values.setdefault(arm, []).append(np.concatenate(rows))
        people.extend(np.repeat(np.arange(len(held)), [mask.sum() for mask in test]))
        ids.extend(np.concatenate([np.flatnonzero(idx) for idx in test]))
    values = {arm: np.concatenate(x) for arm, x in all_values.items()}
    values.update(subject=np.asarray(people), trial=np.asarray(ids), slopes=np.stack(slopes))
    assert len(set(zip(people, ids))) == len(people) == sum(row["clean"].sum() for row in held)
    return values


def balanced_accuracy(labels, match):
    return np.mean(np.bincount(labels[match], minlength=4) / np.bincount(labels, minlength=4))


def report(predictions, labels, seed):
    people = predictions["subject"]
    selected = np.array([labels[i][j] for i, j in zip(people, predictions["trial"])])
    correct, rows = {}, {}
    for arm, distance in predictions.items():
        if not arm.count("__") or arm.endswith("__background_only"):
            continue
        pred = distance.argmin(axis=-1)
        match = correct[arm] = pred == selected
        confusion = np.bincount(selected * 4 + pred, minlength=16).reshape(4, 4)
        true_distance = distance[np.arange(len(selected)), selected]
        background = predictions[arm.split("__")[0] + "__background_only"]
        rows[arm] = {
            "average_recall": float(balanced_accuracy(selected, match)),
            "correct": int(match.sum()), "confusion": confusion.tolist(),
            "true_class_loss_reduction": float(1 - true_distance.sum() / background.sum()),
        }
        if arm in ("joint__shared_background", "joint__shared_variance"):
            rows[arm].pop("true_class_loss_reduction")
    n = len(np.unique(people))
    bootstrap = np.random.default_rng(seed).integers(n, size=(10000, n))
    gains = {}
    for name, (old, new) in CONTRASTS.items():
        a, b = correct[old], correct[new]
        effects = np.array([
            balanced_accuracy(selected[idx], b[idx]) - balanced_accuracy(selected[idx], a[idx])
            for idx in [people == i for i in range(n)]
        ])
        gains[name] = {
            "average_recall_change": rows[new]["average_recall"] - rows[old]["average_recall"],
            "corrected_by_class": np.bincount(selected[b & ~a], minlength=4).tolist(),
            "new_error_by_class": np.bincount(selected[a & ~b], minlength=4).tolist(),
            "by_subject": effects.tolist(),
            "subject_bootstrap_95": np.quantile(effects[bootstrap].mean(axis=1), [0.025, 0.975]).tolist(),
        }
    return {"n": len(selected), "with_scores": rows, "paired": gains}


def profile_recurrence(day_t, day_e):
    profiles = {"ratio": ([], []), "adjusted": ([], []), "correlation": ([], [])}
    for t, e in zip(day_t, day_e):
        use_t = t["clean"]
        baseline, slope = estimate_baseline(t["pre"][use_t], t["power"][use_t], t["labels"][use_t])
        for i, row in enumerate((t, e)):
            keep = row["clean"]
            features = power_views(row["pre"][keep], row["power"][keep], baseline, slope)
            features["correlation"] = row["correlation"][keep]
            for name, halves in profiles.items():
                direction = estimate_person(features[name], row["labels"][keep])[1]
                halves[i].append(direction / np.linalg.norm(direction, axis=-1, keepdims=True))
    result = {}
    for name, (t, e) in profiles.items():
        comparison = np.einsum("scd,tcd->stc", t, e)
        self_match = comparison[np.arange(len(t)), np.arange(len(t))]
        other = (comparison.sum(axis=0) - self_match) / (len(t) - 1)
        result[name] = {"own_similarity": self_match.tolist(), "others_similarity": other.tolist()}
    return result


def write_json(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)


def save_scores(path, scores):
    with path.open("xb") as stream:
        np.savez_compressed(stream, **scores)


def test_iv2a(folder, labels, seed):
    with ZipFile(labels) as official:
        days = {}
        for day in ("T", "E"):
            days[day] = [measured_iv2a(folder, official, i, day) for i in range(1, 10)]
    t, e = days["T"], days["E"]
    config = {
        "subjects": SUBJECTS, "classes": CLASSES, "bands": BANDS, "baseline_seconds": BASELINE,
        "task_seconds": TASK, "seed": seed, "correlation_shrinkage": 0.05, "residual_shrinkage": 0.5,
        "inputs": {day: {person: row["hash"] for person, row in zip(SUBJECTS, cohort)}
                   for day, cohort in days.items()},
        "source_hash": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    result = {"config": config, "cross_day_profile_recurrence": profile_recurrence(t, e), "readouts": {}}
    for name, train, held, leave_run in (("T_within_day", t, t, True),
                                        ("T_to_E", t, e, False),
                                        ("E_within_day", e, e, True)):
        scores = evaluate(train, held, by_run=leave_run)
        stats = report(scores, [row["labels"] for row in held], seed)
        result["readouts"][name] = stats
        save_scores(OUT / f"{name}.npz", scores)
        print(name, "included", stats["n"], "slope median", np.median(scores["slopes"], axis=(0, 1)), flush=True)
        for mode, row in stats["with_scores"].items():
            if mode.endswith("__own"):
                print(mode, f"{row['average_recall']:.2%}", row["correct"])
        for contrast, row in stats["paired"].items():
            print(contrast, f"{row['average_recall_change']:+.2%}", flush=True)
    write_json(OUT / "iv2a_results.json", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gdf-dir", type=Path, required=True)
    parser.add_argument("--labels-zip", type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=[42], required=True)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    test_iv2a(args.gdf_dir, args.labels_zip, args.seed)


if __name__ == "__main__":
    main()
