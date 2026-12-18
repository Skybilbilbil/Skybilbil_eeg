"""Finish the measurement-based four-class decoder and freeze before external scoring."""

import argparse
import hashlib
import json
from pathlib import Path

import mne
import numpy as np
from scipy.linalg import cholesky, solve_triangular

from audit_erd_template_decoder import estimate_person
from audit_mounting_sites import (
    CLASSES, MONTAGES, SUBJECTS, load_record, window_log_covariances,
)


HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "results" / "measurement_decoder_final"
EXTERNAL_SUBJECTS = ("k3b", "k6b", "l1b")
ARMS = ("shared", "others", "own", "donor", "shared_background", "shared_variance", "fit_amplitude")
COVARIANCE_VIEWS = ("whole", "mean_of_two", "ordered_two")
NOISE_MODES = ("diagonal", "shrink_half")


def source_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_hashes():
    return {p.name: source_hash(p) for p in (Path(__file__), HERE / "audit_mounting_sites.py",
                                             HERE / "audit_erd_template_decoder.py")}


def covariance_view(task, picks, view):
    count = 1 if view == "whole" else 2
    covariances = window_log_covariances(task, picks, count)
    if view == "mean_of_two":
        return covariances.mean(axis=1)
    return covariances.reshape(len(task), -1)


def fit(train, labels, noise_mode):
    background, patterns, variances = map(np.stack, zip(*(estimate_person(x, y) for x, y in zip(train, labels))))
    factor = None
    if noise_mode == "shrink_half":
        standardized = np.concatenate([(x - b - d[y]) / np.sqrt(v)
                                       for x, y, b, d, v in zip(train, labels, background, patterns, variances)])
        # Model the pooled dependence between features after scaling by each person's noise.
        correlation = standardized.T @ standardized / len(standardized)
        factor = cholesky(0.5 * correlation + 0.5 * np.eye(correlation.shape[0]), lower=True)
    return background, patterns, variances, factor


def measure_distance(x, b, d, variance, factor):
    scale = np.sqrt(variance)
    x = (x - b) / scale
    d = d / scale
    if factor is not None:
        stacked = np.concatenate((x, d), axis=0)
        whitened = solve_triangular(factor, stacked.T, lower=True).T
        x, d = whitened[:len(x)], whitened[len(x):]
    fixed = ((x[:, None, :] - d) ** 2).mean(axis=-1)
    return fixed, x, d


def predict(train, labels, held, noise_mode):
    b, own, var, factor = fit(train, labels, noise_mode)
    shared = own.mean(axis=0)
    other = (own.sum(axis=0) - own) / (len(own) - 1)
    group_b, group_var = b.mean(axis=0), var.mean(axis=0)
    predicted = {arm: [] for arm in (*ARMS, "background")}
    for i, values in enumerate(held):
        controls = {
            "shared": (b[i], shared, var[i]),
            "others": (b[i], other[i], var[i]),
            "own": (b[i], own[i], var[i]),
            "donor": (b[i], own[(i + 1) % len(own)], var[i]),
            "shared_background": (group_b, own[i], var[i]),
            "shared_variance": (b[i], own[i], group_var),
        }
        for name, (center, patterns, variance) in controls.items():
            fixed, x, d = measure_distance(values, center, patterns, variance, factor)
            predicted[name].append(fixed)
            if name == "own":
                predicted["background"].append((x ** 2).mean(axis=-1))
                # Fit a nonnegative amplitude with an equally weighted penalty toward one.
                energy = (d ** 2).sum(axis=-1)
                numerator = x @ d.T + energy
                a = np.maximum(0.0, np.divide(numerator, 2 * energy, out=np.ones_like(numerator), where=energy > 0))
                residual = ((x[:, None, :] - a[..., None] * d) ** 2).mean(axis=-1)
                penalty = (a - 1) ** 2 * energy / d.shape[-1]
                predicted["fit_amplitude"].append(residual + penalty)
    return predicted


def summarize(scores, labels, subjects):
    all_labels = np.concatenate(labels)
    base_correct = np.concatenate(scores["shared"]).argmin(axis=-1) == all_labels
    reference = np.concatenate(scores["background"])
    result = {}
    for name in ARMS:
        errors = np.concatenate(scores[name])
        pred = errors.argmin(axis=-1)
        hit = pred == all_labels
        table = np.bincount(4 * all_labels + pred, minlength=16).reshape(4, 4)
        recall = table.diagonal() / table.sum(axis=1)
        result[name] = {
            "balanced_accuracy": float(recall.mean()), "accuracy": float(hit.mean()),
            "confusion": table.tolist(), "correct": int(hit.sum()), "recall": recall.tolist(),
            "per_subject_accuracy": {s: float((d.argmin(axis=-1) == y).mean())
                                     for s, d, y in zip(subjects, scores[name], labels)},
            "corrected": [int((hit & ~base_correct & (all_labels == k)).sum()) for k in range(4)],
            "new_errors": [int((base_correct & ~hit & (all_labels == k)).sum()) for k in range(4)],
        }
        if name not in ("shared_background", "shared_variance"):
            true_distance = errors[np.arange(len(all_labels)), all_labels]
            result[name]["true_class_reduction_vs_background"] = float(1 - true_distance.sum() / reference.sum())
    return result


def predict_runs(values, labels, runs, noise_mode):
    scores = {name: [np.full((len(y),) if name == "background" else (len(y), 4), np.nan)
                     for y in labels] for name in (*ARMS, "background")}
    for k in range(6):
        held = [r == k for r in runs]
        per_run = predict([x[~mask] for x, mask in zip(values, held)],
                          [y[~mask] for y, mask in zip(labels, held)],
                          [x[mask] for x, mask in zip(values, held)], noise_mode)
        for name, parts in per_run.items():
            for all_scores, mask, d in zip(scores[name], held, parts):
                all_scores[mask] = d
    assert all(np.isfinite(x).all() for parts in scores.values() for x in parts)
    return scores


def write_json(filename, payload):
    with (OUT / filename).open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, ensure_ascii=False, allow_nan=False)


def write_trial_scores(filename, predictions, **extra):
    trial_arrays = {f"{model}__{arm}": np.concatenate(parts)
                    for model, scores in predictions.items() for arm, parts in scores.items()}
    with (OUT / filename).open("xb") as stream:
        np.savez_compressed(stream, **extra, **trial_arrays)


def develop(folder):
    assert not (OUT / "frozen_recipe.json").exists()
    records, hashes = zip(*(load_record(folder, i, "T") for i in range(1, len(SUBJECTS) + 1)))
    labels, runs = ([r[key][r["clean"]] for r in records] for key in ("labels", "runs"))
    values = {name: [covariance_view(r["task"][r["clean"]], MONTAGES["original_22"], name)
                     for r in records] for name in COVARIANCE_VIEWS}
    values["ordered_two_4"] = [covariance_view(r["task"][r["clean"]], MONTAGES["target_4"], "ordered_two")
                                for r in records]
    values["erd_22"] = [r["erd_db"][r["clean"]].reshape(len(y), -1) for r, y in zip(records, labels)]
    scores = {f"{name}_{noise}": predict_runs(x, labels, runs, noise)
              for name, x in values.items()
              for noise in (NOISE_MODES if name in COVARIANCE_VIEWS else ("diagonal",))}
    result = {name: summarize(d, labels, SUBJECTS) for name, d in scores.items()}

    # Model selection stays on IV-2a T. The first comparison is the already-tested baseline.
    candidates = [("ordered_two", "diagonal", "own")]
    candidates += [(view, noise, "own") for view in COVARIANCE_VIEWS for noise in NOISE_MODES
                   if (view, noise) != ("ordered_two", "diagonal")]
    chosen = max(candidates, key=lambda c: result[f"{c[0]}_{c[1]}"][c[2]]["balanced_accuracy"])
    freeze = {
        "view": chosen[0], "noise": chosen[1], "decision": chosen[2],
        "selection": "highest held-run balanced accuracy on BCI IV-2a T only; stable tie order",
        "external": {"dataset": "BCI Competition III IIIa", "subjects": EXTERNAL_SUBJECTS,
                     "cue_relative_task_seconds": [0.5, 3.5], "channels": "all 60 native scalp channels",
                     "training": "labelled competition trials", "evaluation": "official held-out trials; clean primary"},
        "source_hashes": source_hashes(), "candidates": candidates,
    }
    write_trial_scores("T_predictions.npz", scores, labels=np.concatenate(labels),
                       subject=np.repeat(np.arange(len(SUBJECTS)), [len(y) for y in labels]),
                       run=np.concatenate(runs))
    write_json("T_results.json", {"n_by_subject": [len(y) for y in labels], "subjects": SUBJECTS,
                                  "classes": CLASSES, "sources": dict(zip(SUBJECTS, hashes)), "results": result})
    write_json("frozen_recipe.json", freeze)
    for name, a in result.items():
        print(name, ", ".join(f"{u}={100*a[u]['balanced_accuracy']:.2f}" for u in ARMS), flush=True)
    print("Frozen IV-2a T choice:", chosen, flush=True)


def external_record(path):
    """Read only the labels embedded for calibration. Competition test cues are unknown."""
    raw = mne.io.read_raw_gdf(path, verbose="ERROR")
    assert raw.info["sfreq"] == 250 and len(raw.ch_names) == 60
    events, ids = mne.events_from_annotations(raw, verbose="ERROR")
    starts = events[events[:, 2] == ids["768"], 0]
    cue_codes = {ids[str(code)]: c for c, code in enumerate((769, 770, 771, 772, 783))}
    cues = events[np.isin(events[:, 2], list(cue_codes))]
    np.testing.assert_array_equal(cues[:, 0] - starts, np.full(len(starts), 750))
    labels = np.array([cue_codes[code] for code in cues[:, 2]])
    # Training and official test indicators come from the event list, independent of signal values.
    is_test = labels == 4
    assert is_test.sum() == (~is_test).sum() and (np.bincount(labels[~is_test], minlength=4) > 0).all()
    marked = events[events[:, 2] == ids.get("1023", -1), 0]
    np.testing.assert_array_equal(starts[np.isin(starts, marked)], marked)
    keep = ~np.isin(starts, marked)
    offsets = np.arange(125, 875)
    task = raw.get_data()[:, cues[:, 0, None] + offsets].transpose(1, 0, 2)
    assert np.isfinite(task).all()
    return task, labels, is_test, keep


def external_predict(folder):
    assert not (OUT / "IIIa_predictions.npz").exists()
    freeze_path = OUT / "frozen_recipe.json"
    frozen = json.loads(freeze_path.read_text())
    assert frozen["source_hashes"] == source_hashes()
    train, labels, held, eligible, files = [], [], [], [], {}
    for s in EXTERNAL_SUBJECTS:
        path = folder / (s + ".gdf")
        task, y, test, clean = external_record(path)
        x = covariance_view(task, list(range(60)), frozen["view"])
        train.append(x[~test & clean])
        labels.append(y[~test & clean])
        held.append(x[test])
        eligible.append(clean[test])
        files[s] = source_hash(path)
    scores = predict(train, labels, held, frozen["noise"])
    write_trial_scores("IIIa_predictions.npz", {"frozen": scores}, clean=np.concatenate(eligible),
                       subject=np.repeat(np.arange(len(held)), [len(x) for x in held]))
    write_json("IIIa_prediction_manifest.json", {"freeze_sha256": source_hash(freeze_path), "gdf_sha256": files,
                                                 "train": [len(y) for y in labels],
                                                 "test": [len(m) for m in eligible],
                                                 "prediction_sha256": source_hash(OUT / "IIIa_predictions.npz")})


def external_evaluate(folder):
    manifest = json.loads((OUT / "IIIa_prediction_manifest.json").read_text())
    assert manifest["prediction_sha256"] == source_hash(OUT / "IIIa_predictions.npz")
    assert manifest["freeze_sha256"] == source_hash(OUT / "frozen_recipe.json")
    with np.load(OUT / "IIIa_predictions.npz") as saved:
        # The organiser's files list all trials in recording order, not only the withheld trials.
        labels = []
        for s in EXTERNAL_SUBJECTS:
            gdf = folder.parent / (s + ".gdf")
            assert source_hash(gdf) == manifest["gdf_sha256"][s]
            _, calibration, test, _ = external_record(gdf)
            truth = np.loadtxt(folder / (s + ".txt"), dtype=int).reshape(-1) - 1
            assert truth.shape == calibration.shape
            np.testing.assert_array_equal(truth[~test], calibration[~test])
            labels.append(truth[test])
        assert [len(y) for y in labels] == manifest["test"]
        assert all(np.array_equal(np.unique(y), np.arange(4)) for y in labels)
        tables = {}
        for condition, mask in (("clean", saved["clean"]), ("all", np.ones_like(saved["clean"]))):
            groups = [(saved["subject"] == i) for i in range(len(labels))]
            d = {name: [saved["frozen__" + name][g & mask] for g in groups] for name in (*ARMS, "background")}
            actual = [y[mask[g]] for g, y in zip(groups, labels)]
            tables[condition] = {"results": summarize(d, actual, EXTERNAL_SUBJECTS), "n": [len(y) for y in actual]}
    write_json("IIIa_results.json", {"prediction_sha256": manifest["prediction_sha256"], "classes": CLASSES,
                                    "label_sha256": {s: source_hash(folder / (s + ".txt")) for s in EXTERNAL_SUBJECTS},
                                    "evaluation": tables})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=("develop", "external-predict", "external-evaluate"))
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--seed", required=True, type=int, choices=[42])
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    {"develop": develop, "external-predict": external_predict,
     "external-evaluate": external_evaluate}[args.stage](args.data_dir)


if __name__ == "__main__":
    main()
