"""Use labelled IV-2a sessions to diagnose the task information in measured features."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import mne
import numpy as np

from audit_erd_template_decoder import cross_validate, estimate_person, summarize
from audit_mounting_sites import (
    BANDS, BASELINE, BCI2A_CHANNELS, CLASSES, MONTAGES, SUBJECTS, TASK,
    load_record, two_window_log_covariance, window_band_power,
)


HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "results" / "erd_same_session_fit"
ARMS = ("shared9", "own", "donor", "own_equal_weight")
PERMUTATIONS = 9999
WEIGHTS = (0.0, 0.025, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0)


def measure(folder, number, day, official):
    record, digest = load_record(folder, number, day, official)
    if day == "E":
        # The original mounting audit retained only beta on E. Extract both bands
        # with the same code and check the common array against that audit path.
        raw = mne.io.read_raw_gdf(folder / f"A{number:02d}E.gdf", verbose="ERROR")
        events, ids = mne.events_from_annotations(raw, verbose="ERROR")
        starts = events[events[:, 2] == ids["768"], 0]
        baseline, power, task = window_band_power(raw.get_data(picks=np.arange(22)), starts)
        erd = 10 * np.log10(power / baseline)
        np.testing.assert_array_equal(erd[:, 1], record["beta"])
        pre_cue, task_power = 10 * np.log10(baseline), 10 * np.log10(power)
    else:
        pre_cue, task_power, erd, task = (record[key] for key in ("baseline_db", "task_db", "erd_db", "task"))

    c3, c4 = (BCI2A_CHANNELS.index(name) for name in ("C3", "C4"))
    beta = erd[:, 1]
    views = {
        "pre_cue": pre_cue.reshape(len(erd), -1),
        "task_power": task_power.reshape(len(erd), -1),
        "erd_mu": erd[:, 0],
        "erd_beta": beta,
        "erd_beta_topography": beta - beta.mean(axis=-1, keepdims=True),
        "erd_beta_c4_minus_c3": beta[:, [c4]] - beta[:, [c3]],
        "log_covariance": two_window_log_covariance(task, MONTAGES["original_22"]),
    }
    return record["labels"], record["runs"], record["clean"], views, digest


def score_from(fit_values, labels, use, queries):
    b, own, variance = map(np.stack, zip(*[
        estimate_person(x[keep], y[keep]) for x, y, keep in zip(fit_values, labels, use)
    ]))
    centered = queries - b[:, None, :]
    templates = {"own": own, "shared9": np.broadcast_to(own.mean(axis=0), own.shape),
                 "donor": np.roll(own, -1, axis=0), "own_equal_weight": own}
    distances = {}
    for name, template in templates.items():
        scale = variance.mean(axis=-1, keepdims=True) if name == "own_equal_weight" else variance
        residual = centered[:, :, None, :] - template[:, None, :, :]
        distances[name] = np.mean(residual ** 2 / scale[:, None, None, :], axis=-1)
    return distances, np.mean(centered ** 2 / variance[:, None, :], axis=-1)


def combine(first, second):
    # Reuse each block's exact scores. Adding a block doesn't refit the others.
    a, base_a = first
    b, base_b = second
    return {arm: (a[arm] + b[arm]) / 2 for arm in ARMS}, (base_a + base_b) / 2


def balanced_accuracy(correct, labels):
    return float(np.mean([correct[labels == c].mean() for c in range(4)]))


def paired_increment(previous, next_score, labels, clean, resamples):
    before = previous.argmin(axis=-1) == labels
    after = next_score.argmin(axis=-1) == labels
    delta = after.astype(int) - before.astype(int)
    individual = np.array([balanced_accuracy(d[mask], y[mask])
                           for d, y, mask in zip(delta, labels, clean)])
    return {
        "before": balanced_accuracy(before[clean], labels[clean]),
        "after": balanced_accuracy(after[clean], labels[clean]),
        "corrected": int((delta[clean] > 0).sum()),
        "new_errors": int((delta[clean] < 0).sum()),
        "balanced_accuracy_change_by_subject": individual.tolist(),
        "mean_subject_change": float(individual.mean()),
        "subject_bootstrap_interval": np.quantile(individual[resamples].mean(axis=1), [0.025, 0.975]).tolist(),
    }


def erd_increment(views_t, scored, labels_t, runs_t, clean_t, labels, clean, seed):
    # Select one addition weight per measurement on T only. The baseline
    # scores and the multiplier used on E stay fixed during each comparison.
    candidates = ("pre_cue", "task_power", "erd_mu", "erd_beta", "erd_beta_topography",
                  "erd_beta_c4_minus_c3", "erd_mu_beta")
    train = {name: cross_validate(views_t[name], labels_t, runs_t, clean_t)[0]["own"]
             for name in (*candidates[:-1], "log_covariance")}
    train["erd_mu_beta"] = (train["erd_mu"] + train["erd_beta"]) / 2
    base_t = train["log_covariance"][clean_t]
    y_t = labels_t[clean_t]
    rng = np.random.default_rng(seed)
    resamples = rng.integers(0, len(SUBJECTS), size=(10000, len(SUBJECTS)))
    report = {}
    for name in candidates:
        measured_t = train[name][clean_t]
        scores_t = [balanced_accuracy(((1 - w) * base_t + w * measured_t).argmin(axis=-1) == y_t, y_t)
                    for w in WEIGHTS]
        weight = WEIGHTS[int(np.argmax(scores_t))]
        arm = {"T_validation_grid_accuracy": scores_t, "weight_selected_on_T": weight}
        for mode in ("E_held_run", "T_to_E"):
            base = scored[mode]["log_covariance"][0]["own"]
            measured = scored[mode][name][0]["own"]
            arm[mode] = paired_increment(base, (1 - weight) * base + weight * measured, labels, clean, resamples)
            grid = [
                balanced_accuracy(((1 - w) * base[clean] + w * measured[clean]).argmin(axis=-1) == labels[clean],
                                  labels[clean]) for w in WEIGHTS
            ]
            arm[mode]["E_grid_diagnostic_accuracy"] = grid
            best = WEIGHTS[int(np.argmax(grid))]
            arm[mode]["E_grid_diagnostic_best_weight"] = best
            arm[mode]["E_grid_diagnostic_best_increment"] = paired_increment(
                base, (1 - best) * base + best * measured, labels, clean, resamples
            )
        report[name] = arm
    own = scored["E_held_run"]["log_covariance"][0]
    report["personal_covariance_template"] = paired_increment(
        own["shared9"], own["own"], labels, clean, resamples
    )
    return report


def summarize_scores(scored, labels, clean):
    distances, base = scored
    report = summarize(distances, base, labels, clean)
    y = labels[clean]
    hand = y < 2
    for name, all_distances in distances.items():
        d = all_distances[clean]
        pred_hand = d[hand, :2].argmin(axis=-1)
        report[name]["left_right_balanced_accuracy"] = float(np.mean([
            (pred_hand[y[hand] == c] == c).mean() for c in range(2)
        ]))
        d_true = d[np.arange(len(y)), y]
        alternatives = np.arange(4) != y[:, None]
        report[name]["true_class_beats_wrong_class_fraction"] = float(
            ((d_true[:, None] < d) & alternatives).sum() / alternatives.sum()
        )
    return report


def run_permutation_check(erd_mu, erd_beta, labels, runs, clean, seed):
    # Only odd numbered runs estimate the templates. Each shuffled label is in
    # a previously unscored even run and leaves the subject/run counts fixed.
    fit = clean & (runs % 2 == 0)
    held = clean & (runs % 2 == 1)
    mu = score_from(erd_mu, labels, fit, erd_mu)
    beta = score_from(erd_beta, labels, fit, erd_beta)
    prediction = combine(mu, beta)[0]["own"].argmin(axis=-1)
    rng = np.random.default_rng(seed)
    weights = 1 / (4 * np.bincount(labels[held], minlength=4))
    observed = np.sum((prediction[held] == labels[held]) * weights[labels[held]])
    randomized = np.zeros(PERMUTATIONS)
    for y, pred, mask, run in zip(labels, prediction, held, runs):
        for run_number in (1, 3, 5):
            select = mask & (run == run_number)
            actual = y[select]
            shuffled = rng.permuted(np.broadcast_to(actual, (PERMUTATIONS, len(actual))), axis=1)
            randomized += ((pred[select] == shuffled) * weights[shuffled]).sum(axis=1)
    return {
        "held_count": int(held.sum()), "permutations": PERMUTATIONS,
        "actual_balanced_accuracy": float(observed), "mean_randomized_accuracy": float(randomized.mean()),
        "one_sided_p": float((1 + (randomized >= observed - 1e-12).sum()) / (1 + PERMUTATIONS)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", required=True, type=int, choices=[42])
    parser.add_argument("--gdf-dir", required=True, type=Path)
    parser.add_argument("--labels-zip", required=True, type=Path)
    args = parser.parse_args()
    for name in ("results.json", "distances.npz"):
        if (OUT / name).exists():
            raise FileExistsError(OUT / name)

    cohort, hashes = {}, {}
    with ZipFile(args.labels_zip) as official:
        for day in ("T", "E"):
            labels, runs, clean, views, digests = zip(*[
                measure(args.gdf_dir, number, day, official) for number in range(1, 10)
            ])
            cohort[day] = (*map(np.stack, (labels, runs, clean)),
                           {name: np.stack([person[name] for person in views]) for name in views[0]})
            hashes[day] = dict(zip(SUBJECTS, digests))
            print(f"Read {day} day, {np.sum(clean)} included trials", flush=True)

    y_t, runs_t, clean_t, views_t = cohort["T"]
    y, runs, clean, views = cohort["E"]
    scored = {"E_held_run": {}, "E_in_sample": {}, "T_to_E": {}}
    for name, values in views.items():
        by_arm, base = cross_validate(values, y, runs, clean)
        scored["E_held_run"][name] = ({arm: by_arm[arm] for arm in ARMS}, base)
        scored["E_in_sample"][name] = score_from(values, y, clean, values)
        scored["T_to_E"][name] = score_from(views_t[name], y_t, clean_t, values)
    for measures in scored.values():
        measures["erd_mu_beta"] = combine(measures["erd_mu"], measures["erd_beta"])
        measures["log_covariance_and_erd"] = combine(measures["log_covariance"], measures["erd_mu_beta"])

    permutation = run_permutation_check(views["erd_mu"], views["erd_beta"], y, runs, clean, args.seed)
    changes = erd_increment(views_t, scored, y_t, runs_t, clean_t, y, clean, args.seed)
    report = {
        "config": {
            "seed": args.seed, "subjects": SUBJECTS, "class_order": CLASSES,
            "gdf_sha256": hashes, "label_archive_sha256": hashlib.sha256(args.labels_zip.read_bytes()).hexdigest(),
            "source_sha256": {source.name: hashlib.sha256(source.read_bytes()).hexdigest() for source in (
                Path(__file__), HERE / "audit_mounting_sites.py", HERE / "audit_erd_template_decoder.py")},
            "inclusion": "organizer-unmarked trials in the raw GDF", "E_count_by_subject": clean.sum(axis=1).tolist(),
            "baseline_seconds": BASELINE, "task_seconds": TASK, "bands_hz": BANDS,
            "E_held_run": "fit on other five runs of labelled E, score omitted run",
            "E_in_sample": "fit and score all included E trials, descriptive only",
            "T_to_E": "fit on all included T trials, score previously inspected E, diagnostic only",
            "addition_weights": WEIGHTS, "increment_uncertainty": "percentile bootstrap over nine paired subjects",
        },
        "E_odd_to_even_erd_permutation": permutation,
        "paired_accuracy_changes": changes,
        "scores": {condition: {name: summarize_scores(row, y, clean) for name, row in measures.items()}
                   for condition, measures in scored.items()},
    }
    OUT.mkdir(parents=True, exist_ok=True)
    arrays = {f"{condition}__{name}__{arm}": value
              for condition, measures in scored.items() for name, (d, b) in measures.items()
              for arm, value in {**d, "background": b}.items()}
    with (OUT / "distances.npz").open("xb") as stream:
        np.savez_compressed(stream, labels=y, clean=clean, runs=runs, **arrays)
    with (OUT / "results.json").open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    for name, arms in report["scores"]["E_held_run"].items():
        own = arms["own"]
        print(f"{name:24s} four-class {own['balanced_accuracy']:.2%} "
              f"left/right {own['left_right_balanced_accuracy']:.2%} "
              f"fit reduction {own['held_run_fit_reduction_vs_background']:.2%}")
    print(f"E split-run label permutation: {permutation}", flush=True)
    for name, row in changes.items():
        if "weight_selected_on_T" in row:
            result = row["E_held_run"]
            print(f"{name:24s} weight {row['weight_selected_on_T']:.3f}, "
                  f"baseline {result['before']:.2%} to {result['after']:.2%}, "
                  f"diagnostic grid max {max(result['E_grid_diagnostic_accuracy']):.2%}")


if __name__ == "__main__":
    main()
