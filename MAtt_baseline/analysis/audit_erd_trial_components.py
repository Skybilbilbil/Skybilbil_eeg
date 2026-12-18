"""Quantify personal background, task contrasts and within-task trial scatter."""

import argparse
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from exp_erd_measurement_contribution import OUT, estimate_baseline, measured_iv2a, power_views, write_json
from audit_mounting_sites import BCI2A_CHANNELS, CLASSES, SUBJECTS


def features(record, mask):
    pre, power, labels = (record[k][mask] for k in ("pre", "power", "labels"))
    baseline, slope = estimate_baseline(pre, power, labels)
    values = power_views(pre, power, baseline, slope)
    beta = (power - pre[:, None])[:, :, 1].mean(axis=1)
    c3, c4 = (BCI2A_CHANNELS.index(c) for c in ("C3", "C4"))
    values["beta_lateralization"] = beta[:, [c4]] - beta[:, [c3]]
    values["beta_topography"] = beta - beta.mean(axis=-1, keepdims=True)
    values["correlation"] = record["correlation"][mask]
    return values, labels


def measure_day(records, half=None):
    by_measure = {}
    for row in records:
        mask = row["clean"]
        if half is not None:
            mask = mask & (row["runs"] % 2 == half)
        measured, labels = features(row, mask)
        for name, values in measured.items():
            groups = [values[labels == c] for c in range(4)]
            centroids = np.stack([x.mean(axis=0) for x in groups])
            repeat = np.stack([((x - m) ** 2).mean(axis=0) for x, m in zip(groups, centroids)])
            background = centroids.mean(axis=0)
            by_measure.setdefault(name, []).append((background, centroids - background, repeat))
    summary = {}
    for name, subjects in by_measure.items():
        b, delta, residual = map(np.stack, zip(*subjects))
        common = delta.mean(axis=0)
        summary[name] = {
            "background": b - b.mean(axis=0),
            "common_task": common,
            "personal_task": delta - common,
            "within": residual,
        }
    return summary


def energies(stats):
    # Same weights for subjects and classes; within-class energy first
    # averages all repeated trials of that class. Orthogonality then holds.
    return {name: (np.mean(x, axis=(0, 1)) if name == "within" else
                   np.mean(x ** 2, axis=tuple(range(x.ndim - 1))))
            for name, x in stats.items()}


def matched_energy(left, right, scale):
    return {name: float(np.mean(left[name] * right[name] / scale))
            for name in ("background", "common_task", "personal_task")}


def audit(registry):
    full = {d: measure_day(records) for d, records in registry.items()}
    halves = {d: [measure_day(records, split) for split in (0, 1)] for d, records in registry.items()}
    summary = {}
    for name, stats in full["T"].items():
        result = {}
        total = {}
        for d in ("T", "E"):
            components = energies(full[d][name])
            total[d] = sum(components.values())
            assert np.min(total[d]) > 0
            shares = {part: float(np.mean(value / total[d])) for part, value in components.items()}
            np.testing.assert_allclose(sum(shares.values()), 1)
            result[d] = {
                "energy_fraction": shares,
                "odd_even_matched_covariance_over_total": matched_energy(
                    halves[d][0][name], halves[d][1][name], total[d]),
            }
        result["across_day_matched_covariance_over_total"] = matched_energy(
            stats, full["E"][name], (total["T"] + total["E"]) / 2)
        if name == "beta_lateralization":
            result["right_minus_left_contrast_db"] = {
                d: ((full[d][name]["common_task"] + full[d][name]["personal_task"])[:, 1]
                    - (full[d][name]["common_task"] + full[d][name]["personal_task"])[:, 0]).ravel().tolist()
                for d in ("T", "E")
            }
        summary[name] = result
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gdf-dir", type=Path, required=True)
    parser.add_argument("--labels-zip", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True, choices=[42])
    args = parser.parse_args()
    with ZipFile(args.labels_zip) as official:
        days = {day: [measured_iv2a(args.gdf_dir, official, i, day) for i in range(1, 10)]
                for day in ("T", "E")}
    out = audit(days)
    write_json(OUT / "components.json",
               {"subjects": SUBJECTS, "classes": CLASSES, "seed": args.seed, "measurements": out})
    for name, results in out.items():
        result = results["E"]
        print(name, {k: round(v * 100, 2) for k, v in result["energy_fraction"].items()},
              "cross-day matched",
              {k: round(v * 100, 2) for k, v in results["across_day_matched_covariance_over_total"].items()},
              flush=True)
