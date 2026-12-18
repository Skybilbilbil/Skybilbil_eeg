"""Ablate the three branches of the frozen v93 shared decoder on T and historical E."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
import torch

from exp_direct_stage_fusion import labels
from exp_matched_adaptation import OUT as MATCHED, deep12
from finalize_measurement_decoder import OUT as FROZEN


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "MAtt_baseline/results/v100_branch_ablation"
STAGE = FROZEN.parent / "stage_transfer"
MOTOR = FROZEN.parent / "motor_training_day"
VALIDATION = FROZEN.parent / "shared_training_day/T_validation.npz"
ORIGINAL_WEIGHTS = np.array([0.15, 0.60, 0.25])
GRID = np.arange(21) / 20.0


def nll(y, probability):
    return float(-np.log(probability[np.arange(len(y)), y].clip(1e-15)).mean())


def summarize(y, probability, people):
    prediction = probability.argmax(axis=1)
    match = prediction == y
    by_subject = [float(match[people == i].mean()) for i in range(9)]
    by_class = [float(match[y == c].mean()) for c in range(4)]
    return {
        "correct": int(match.sum()),
        "accuracy": float(match.mean()),
        "nll": nll(y, probability),
        "by_subject_accuracy": by_subject,
        "by_class_accuracy": by_class,
    }


def delta(y, people, reference, candidate):
    old = reference.argmax(axis=1) == y
    new = candidate.argmax(axis=1) == y
    return {
        "corrected": int((new & ~old).sum()),
        "new_errors": int((~new & old).sum()),
        "net": int((new & ~old).sum() - (~new & old).sum()),
        "net_by_subject": [int((new & ~old)[people == i].sum() - (~new & old)[people == i].sum())
                           for i in range(9)],
        "net_by_class": [int((new & ~old)[y == c].sum() - (~new & old)[y == c].sum())
                         for c in range(4)],
    }


def key(y, probability):
    match = probability.argmax(axis=1) == y
    return (-int(match.sum()), nll(y, probability))


def choose_weights(probabilities, y):
    """Exact grid search on the T-validation fold with 0.05 steps."""
    count = len(probabilities)
    if count == 1:
        return (1.0,), key(y, probabilities[0]), {"grid_size": 1}
    if count == 2:
        candidates = [(float(w), float(1 - w)) for w in GRID]
    else:
        candidates = [
            (float(a), float(b), float(round(1 - a - b, 2)))
            for a, b in product(GRID, GRID) if a + b <= 1.0001
        ]
    best_weights, best_key, all_rows = None, None, []
    for weights in candidates:
        p = sum(w * q for w, q in zip(weights, probabilities))
        row_key = key(y, p)
        all_rows.append((weights, row_key))
        if best_key is None or row_key < best_key:
            best_weights, best_key = weights, row_key
    return best_weights, best_key, {"grid_size": len(candidates)}


def combine(probabilities, weights):
    return sum(w * q for w, q in zip(weights, probabilities))


def main(seed):
    assert seed == 42
    torch.set_num_threads(3)
    split = np.load(VALIDATION)
    y_t = split["labels"].astype(int)
    people_t = split["subject"].astype(int)
    y_e = labels("E")
    people_e = np.arange(len(y_e)) // 288
    assert len(y_t) == 388 and len(y_e) == 2592

    branch_prob = {}
    for day, expected_rows in (("T", split["validation"]), ("E", np.arange(2592))):
        stage = np.load(STAGE / f"{day}.npz")
        motor = np.load(MOTOR / f"{day}.npz")
        matched = np.load(MATCHED / f"{day}.npz")
        band = np.load(FROZEN.parent / "band_readout" / f"{day}.npz")
        if day == "T":
            archive = np.load(VALIDATION)
            d12 = archive["deep12"].astype(float)
        else:
            d12 = deep12("E")
        if day == "T":
            np.testing.assert_array_equal(stage["index"], expected_rows)
            np.testing.assert_array_equal(motor["index"], expected_rows)
            np.testing.assert_array_equal(matched["index"], expected_rows)
        else:
            np.testing.assert_array_equal(stage["index"], expected_rows)
            np.testing.assert_array_equal(motor["index"], expected_rows)
            np.testing.assert_array_equal(matched["index"], expected_rows)
            np.testing.assert_array_equal(band["index"], expected_rows)
        whole = stage["classic"].astype(float)
        window = 0.5 * (d12 + motor["d18"].astype(float))
        freq = matched["kernel"].astype(float)
        # Verify the branch decomposition implied by the frozen matched-adaptation files.
        np.testing.assert_allclose(
            matched["motor"], 0.2 * whole + 0.8 * window, atol=1e-10, rtol=1e-10)
        np.testing.assert_allclose(
            0.15 * whole + 0.60 * window + 0.25 * freq,
            matched["shared"], atol=1e-10, rtol=1e-10)
        branch_prob[day] = {"whole": whole, "window": window, "frequency": freq}

    branch_names = ("whole", "window", "frequency")
    subsets = [
        ("whole",),
        ("window",),
        ("frequency",),
        ("whole", "window"),
        ("whole", "frequency"),
        ("window", "frequency"),
        ("whole", "window", "frequency"),
    ]
    results = {
        "seed": seed,
        "scope": "Ablation of the frozen v93 three-branch decoder. T validation selects subset weights; "
                 "E is the historical development day and is not an independent test.",
        "branches": {
            "whole": "22-channel LE covariance + shrinkage LDA",
            "window": "equal average of the frozen 12- and 18-dimensional window networks",
            "frequency": "seven-band whole-epoch Gaussian-kernel ridge",
        },
        "original_weights": dict(zip(branch_names, ORIGINAL_WEIGHTS.tolist())),
        "settings": {},
    }
    arrays = {}
    for day, y, people in (("T", y_t, people_t), ("E", y_e, people_e)):
        branch_prob[day]["full_original"] = combine(
            [branch_prob[day][name] for name in branch_names], ORIGINAL_WEIGHTS)
        arrays[f"{day}_label"] = y
        arrays[f"{day}_subject"] = people
        for name in branch_names:
            arrays[f"{day}_branch_{name}"] = branch_prob[day][name]
        arrays[f"{day}_full_original"] = branch_prob[day]["full_original"]

    for subset in subsets:
        name = "+".join(subset)
        fixed = np.array([ORIGINAL_WEIGHTS[branch_names.index(b)] for b in subset])
        fixed = fixed / fixed.sum()
        t_probs = [branch_prob["T"][b] for b in subset]
        e_probs = [branch_prob["E"][b] for b in subset]
        p_t_fixed = combine(t_probs, fixed)
        p_e_fixed = combine(e_probs, fixed)
        selected, selection_key, search = choose_weights(t_probs, y_t)
        p_t_refit = combine(t_probs, selected)
        p_e_refit = combine(e_probs, selected)
        results["settings"][name] = {
            "subset": list(subset),
            "fixed_normalized_weights": [float(x) for x in fixed],
            "selection": search,
            "T_fixed": summarize(y_t, p_t_fixed, people_t),
            "E_fixed": summarize(y_e, p_e_fixed, people_e),
            "refit_weights": [float(x) for x in selected],
            "T_refit": summarize(y_t, p_t_refit, people_t),
            "E_refit": summarize(y_e, p_e_refit, people_e),
            "E_fixed_vs_full": delta(y_e, people_e, branch_prob["E"]["full_original"], p_e_fixed),
            "E_refit_vs_full": delta(y_e, people_e, branch_prob["E"]["full_original"], p_e_refit),
            "T_fixed_vs_full": delta(y_t, people_t, branch_prob["T"]["full_original"], p_t_fixed),
            "T_refit_vs_full": delta(y_t, people_t, branch_prob["T"]["full_original"], p_t_refit),
        }
        arrays[f"T_{name}_fixed"] = p_t_fixed
        arrays[f"E_{name}_fixed"] = p_e_fixed
        arrays[f"T_{name}_refit"] = p_t_refit
        arrays[f"E_{name}_refit"] = p_e_refit
        print(
            f"{name:25s} T fixed {100 * results['settings'][name]['T_fixed']['accuracy']:.2f} "
            f"E fixed {100 * results['settings'][name]['E_fixed']['accuracy']:.2f} "
            f"E refit {100 * results['settings'][name]['E_refit']['accuracy']:.2f}",
            flush=True,
        )

    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "results.json").open("x", encoding="utf-8") as stream:
        json.dump(results, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    np.savez_compressed(OUT / "predictions.npz", **arrays)
    full_name = "whole+window+frequency"
    full = results["settings"][full_name]
    assert full["E_fixed"]["correct"] == 1759
    assert full["T_fixed"]["correct"] == 305
    print("full three-branch T", full["T_fixed"]["correct"], "E", full["E_fixed"]["correct"],
          "refit weights", full["refit_weights"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", required=True, type=int, choices=[42])
    args = parser.parse_args()
    main(args.seed)
