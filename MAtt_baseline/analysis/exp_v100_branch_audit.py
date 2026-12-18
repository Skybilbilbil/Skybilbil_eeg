"""Summarize existing frequency-branch and single-band evidence for the v100 branch audit."""

import argparse
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "MAtt_baseline/results/v100_branch_improvements"
BAND = ROOT / "MAtt_baseline/results/band_readout"
CACHE = ROOT / "MAtt_baseline/results/v100_shared_features"


def nll(y, probability):
    return float(-np.log(probability[np.arange(len(y)), y].clip(1e-15)).mean())


def summarize(y, probability, people):
    hit = probability.argmax(axis=1) == y
    return {
        "correct": int(hit.sum()),
        "accuracy": float(hit.mean()),
        "nll": nll(y, probability),
        "by_subject_accuracy": [float(hit[people == s].mean()) for s in range(9)],
        "by_class_accuracy": [float(hit[y == c].mean()) for c in range(4)],
    }


def main(seed):
    assert seed == 42
    t = np.load(CACHE / "features_T.npz")
    e = np.load(CACHE / "features_E.npz")
    validation = t["validation"].astype(int)
    y_t = t["labels"].astype(int)
    y_e = e["labels"].astype(int)
    y_val = y_t[validation]
    people_val = validation // 288
    people_e = np.arange(2592) // 288
    band_t = np.load(BAND / "T.npz")
    band_e = np.load(BAND / "E.npz")
    selection = json.loads((BAND / "selection.json").read_text())
    frequencies = [f"{int(low)}-{int(high)} Hz" for low, high in t["band_frequencies"]]

    kernel_views = {}
    for key in (
        "kernel_broad_whole", "kernel_broad_two",
        "kernel_rhythm_whole", "kernel_rhythm_two",
        "kernel_bank_whole", "kernel_bank_two",
    ):
        kernel_views[key] = {
            "T_validation": summarize(y_val, band_t[key], people_val),
            "E": summarize(y_e, band_e[key], people_e),
            "selection": selection["shared"].get(key.replace("kernel_", "")),
        }

    per_band = {}
    for index, name in enumerate(frequencies):
        own_t = band_t[f"own_{index}"]
        own_e = band_e[f"own_{index}"]
        other_t = band_t[f"others_{index}"]
        other_e = band_e[f"others_{index}"]
        per_band[name] = {
            "own_template": {
                "T_validation": summarize(y_val, own_t, people_val),
                "E": summarize(y_e, own_e, people_e),
                "T_fit_scale": selection["personal"][str(index)],
            },
            "other8_template": {
                "T_validation": summarize(y_val, other_t, people_val),
                "E": summarize(y_e, other_e, people_e),
            },
        }

    bank_whole = kernel_views["kernel_bank_whole"]
    bank_two = kernel_views["kernel_bank_two"]
    results = {
        "seed": seed,
        "scope": "Audit of frozen band_readout outputs; these are existing development results, not a new "
                 "hyperparameter search. Whole and two-window kernels use the same seven bands and Gaussian "
                 "kernel ridge rule.",
        "kernel_views": kernel_views,
        "per_band": per_band,
        "comparisons": {
            "bank_whole_minus_bank_two_E": {
                "accuracy_difference_pp": 100 * (bank_whole["E"]["accuracy"] - bank_two["E"]["accuracy"]),
                "correct_difference": bank_whole["E"]["correct"] - bank_two["E"]["correct"],
                "nll_difference": bank_whole["E"]["nll"] - bank_two["E"]["nll"],
            },
            "bank_whole_minus_rhythm_whole_E": {
                "accuracy_difference_pp": 100 * (
                    bank_whole["E"]["accuracy"] - kernel_views["kernel_rhythm_whole"]["E"]["accuracy"]
                ),
                "correct_difference": bank_whole["E"]["correct"]
                - kernel_views["kernel_rhythm_whole"]["E"]["correct"],
            },
            "per_band_own_E": {
                name: row["own_template"]["E"]["accuracy"] for name, row in per_band.items()
            },
            "per_band_other8_E": {
                name: row["other8_template"]["E"]["accuracy"] for name, row in per_band.items()
            },
        },
    }
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "results.json").open("x", encoding="utf-8") as stream:
        json.dump(results, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    for key, row in kernel_views.items():
        print(key, "T", row["T_validation"]["correct"], "E", row["E"]["correct"],
              round(100 * row["E"]["accuracy"], 2), flush=True)
    for name, row in per_band.items():
        print(name, "own E", round(100 * row["own_template"]["E"]["accuracy"], 2),
              "other8 E", round(100 * row["other8_template"]["E"]["accuracy"], 2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", required=True, type=int, choices=[42])
    main(parser.parse_args().seed)
