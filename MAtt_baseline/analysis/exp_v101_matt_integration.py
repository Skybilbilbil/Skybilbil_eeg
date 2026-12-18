"""v101: compare MAtt and branch bases with the same external personal adaptation."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import softmax
from scipy.stats import spearmanr

from exp_direct_stage_fusion import labels
from exp_matched_adaptation import logfit
from exp_v100_same_feature_head import (
    centered_lda,
    fit_shared_head,
    nll,
    summarize,
)


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "MAtt_baseline/results"
OUT = RESULTS / "v101_matt_integration"
CACHE = RESULTS / "v100_shared_features"
STAGE = RESULTS / "stage_transfer"
BAND = RESULTS / "band_readout"
MATCHED = RESULTS / "matched_adaptation"
BRANCH = RESULTS / "v100_branch_ablation"
VALIDATION = RESULTS / "shared_training_day/T_validation.npz"


def main(seed):
    assert seed == 42
    split = np.load(VALIDATION)
    train = split["train"].astype(int)
    validation = split["validation"].astype(int)
    y_t = labels("T")
    y_e = labels("E")
    y_val = y_t[validation]
    people_val = validation // 288
    people_e = np.arange(2592) // 288
    t = np.load(CACHE / "features_T.npz")
    e = np.load(CACHE / "features_E.npz")
    stage_t = np.load(STAGE / "T.npz")
    stage_e = np.load(STAGE / "E.npz")
    band_t = np.load(BAND / "T.npz")
    band_e = np.load(BAND / "E.npz")
    branch = np.load(BRANCH / "predictions.npz")
    matched_t = np.load(MATCHED / "T.npz")
    matched_e = np.load(MATCHED / "E.npz")
    np.testing.assert_array_equal(stage_t["index"], validation)
    np.testing.assert_array_equal(band_t["index"], validation)
    np.testing.assert_array_equal(matched_t["index"], validation)

    q_val = stage_t["e2r_own"].astype(float)
    q_e = stage_e["e2r_own"].astype(float)
    bank_val = np.stack(
        [np.log(band_t[f"own_{i}"].clip(1e-12)) for i in range(7)], axis=-1
    ).astype(float)
    bank_e = np.stack(
        [np.log(band_e[f"own_{i}"].clip(1e-12)) for i in range(7)], axis=-1
    ).astype(float)

    # Reconstruct the unified 996-dimensional shared head exactly as in v100 E7.
    x_t = np.concatenate(
        [t["d12_tangent"], t["d18_tangent"]], axis=1
    ).astype(float)
    x_e = np.concatenate(
        [e["d12_tangent"], e["d18_tangent"]], axis=1
    ).astype(float)
    head = fit_shared_head(x_t, x_e, y_t, train, validation)
    p_unified_val = softmax(head["z_t"][validation], axis=1)
    p_unified_e = softmax(head["z_e"], axis=1)
    saved_head_e = np.load(
        RESULTS / "v100_same_feature_head/predictions.npz"
    )["d12+d18 tangent concat (996)__shared"]
    np.testing.assert_allclose(p_unified_e, saved_head_e, atol=2e-5)

    # Frozen base probabilities.
    bases_t = {
        "matt_d12": t["d12_prob"][validation].astype(float),
        "matt_d18": t["d18_prob"][validation].astype(float),
        "matt_avg": 0.5 * (
            t["d12_prob"][validation] + t["d18_prob"][validation]
        ).astype(float),
        "whole": branch["T_branch_whole"].astype(float),
        "window": branch["T_branch_window"].astype(float),
        "frequency": branch["T_branch_frequency"].astype(float),
        "unified_996": p_unified_val,
    }
    bases_e = {
        "matt_d12": e["d12_prob"].astype(float),
        "matt_d18": e["d18_prob"].astype(float),
        "matt_avg": 0.5 * (e["d12_prob"] + e["d18_prob"]).astype(float),
        "whole": branch["E_branch_whole"].astype(float),
        "window": branch["E_branch_window"].astype(float),
        "frequency": branch["E_branch_frequency"].astype(float),
        "unified_996": p_unified_e,
    }
    np.testing.assert_allclose(bases_e["matt_avg"], bases_e["window"], atol=2e-5)
    bases_t["whole+window"] = 0.2 * bases_t["whole"] + 0.8 * bases_t["window"]
    bases_e["whole+window"] = 0.2 * bases_e["whole"] + 0.8 * bases_e["window"]
    bases_t["whole+frequency"] = (
        0.15 * bases_t["whole"] + 0.25 * bases_t["frequency"]
    ) / 0.40
    bases_e["whole+frequency"] = (
        0.15 * bases_e["whole"] + 0.25 * bases_e["frequency"]
    ) / 0.40
    bases_t["window+frequency"] = (
        0.60 * bases_t["window"] + 0.25 * bases_t["frequency"]
    ) / 0.85
    bases_e["window+frequency"] = (
        0.60 * bases_e["window"] + 0.25 * bases_e["frequency"]
    ) / 0.85
    bases_t["three_branch"] = branch["T_full_original"].astype(float)
    bases_e["three_branch"] = branch["E_full_original"].astype(float)

    # Check current full adaptation reproduction.
    cols_t = np.concatenate(
        [
            np.log(bases_t["three_branch"].clip(1e-12))[..., None],
            q_val[..., None],
            bank_val,
        ],
        axis=-1,
    )
    cols_e = np.concatenate(
        [
            np.log(bases_e["three_branch"].clip(1e-12))[..., None],
            q_e[..., None],
            bank_e,
        ],
        axis=-1,
    )
    current_weights = logfit(cols_t, y_val)
    current_adapted_e = softmax(cols_e @ current_weights, axis=1)
    np.testing.assert_allclose(
        current_adapted_e, matched_e["personal"], atol=2e-5, rtol=2e-4
    )

    results = {
        "seed": seed,
        "scope": (
            "Frozen T/E predictions; all nine external-adaptation weights are fitted only on "
            "the 388 T-validation rows. E is historical development, not independent."
        ),
        "verification": {
            "unified_996_E_max_diff": float(
                np.max(np.abs(p_unified_e - saved_head_e))
            ),
            "current_three_branch_adaptation_max_diff": float(
                np.max(np.abs(current_adapted_e - matched_e["personal"]))
            ),
            "matt_avg_equals_window_within_float32_cache": float(
                np.max(np.abs(bases_e["matt_avg"] - bases_e["window"]))
            ),
        },
        "bases": {},
        "adaptation_gain_summary": {},
        "unified_head": {
            "selected_shrinkage": head["selected_shrinkage"],
            "temperature": head["temperature"],
            "grid": head["grid"],
        },
    }
    predictions = {}

    for name in list(bases_t):
        p_t = bases_t[name]
        p_e = bases_e[name]
        base_t_metrics = summarize(y_val, p_t, people_val)
        base_e_metrics = summarize(y_e, p_e, people_e)
        base_e_metrics["vs_original_shared"] = summarize(
            y_e, p_e, people_e, bases_e["three_branch"]
        )
        cols_t = np.concatenate(
            [
                np.log(p_t.clip(1e-12))[..., None],
                q_val[..., None],
                bank_val,
            ],
            axis=-1,
        )
        cols_e = np.concatenate(
            [
                np.log(p_e.clip(1e-12))[..., None],
                q_e[..., None],
                bank_e,
            ],
            axis=-1,
        )
        weights = logfit(cols_t, y_val)
        adapted_t = softmax(cols_t @ weights, axis=1)
        adapted_e = softmax(cols_e @ weights, axis=1)
        adapted_t_metrics = summarize(y_val, adapted_t, people_val, p_t)
        adapted_e_metrics = summarize(y_e, adapted_e, people_e, p_e)
        adapted_e_metrics["vs_original_shared"] = summarize(
            y_e, adapted_e, people_e, bases_e["three_branch"]
        )
        results["bases"][name] = {
            "weights": [float(x) for x in weights],
            "T_validation_base": base_t_metrics,
            "E_base": base_e_metrics,
            "T_validation_adapted": adapted_t_metrics,
            "E_adapted": adapted_e_metrics,
        }
        predictions[f"T_base__{name}"] = p_t
        predictions[f"E_base__{name}"] = p_e
        predictions[f"T_adapted__{name}"] = adapted_t
        predictions[f"E_adapted__{name}"] = adapted_e
        results["adaptation_gain_summary"][name] = {
            "base_E_correct": base_e_metrics["correct"],
            "adapted_E_correct": adapted_e_metrics["correct"],
            "gain_E": adapted_e_metrics["correct"] - base_e_metrics["correct"],
            "base_E_error_rate": 1 - base_e_metrics["accuracy"],
            "gain_over_base_errors": (
                (adapted_e_metrics["correct"] - base_e_metrics["correct"])
                / max(2592 - base_e_metrics["correct"], 1)
            ),
            "gain_T": adapted_t_metrics["correct"] - base_t_metrics["correct"],
        }
        print(
            f"{name:18s} base T/E {base_t_metrics['correct']:3d}/{base_e_metrics['correct']:4d} "
            f"adapted T/E {adapted_t_metrics['correct']:3d}/{adapted_e_metrics['correct']:4d} "
            f"gain T/E {adapted_t_metrics['correct']-base_t_metrics['correct']:+3d}/"
            f"{adapted_e_metrics['correct']-base_e_metrics['correct']:+4d}",
            flush=True,
        )

    # Descriptive rank association between base strength and adaptation gain.
    names = list(results["adaptation_gain_summary"])
    base_e = [results["adaptation_gain_summary"][n]["base_E_correct"] for n in names]
    gain_e = [results["adaptation_gain_summary"][n]["gain_E"] for n in names]
    rho_e, p_e = spearmanr(base_e, gain_e)
    base_t = [results["bases"][n]["T_validation_base"]["correct"] for n in names]
    gain_t = [results["adaptation_gain_summary"][n]["gain_T"] for n in names]
    rho_t, p_t = spearmanr(base_t, gain_t)
    results["gain_association"] = {
        "E_base_vs_E_gain_spearman": float(rho_e),
        "E_base_vs_E_gain_p": float(p_e),
        "T_base_vs_T_gain_spearman": float(rho_t),
        "T_base_vs_T_gain_p": float(p_t),
        "note": (
            "Descriptive across different frozen bases; bases differ in architecture and "
            "probability calibration, so this is not a causal test of shared-model strength."
        ),
    }
    predictions["T_label"] = y_val
    predictions["E_label"] = y_e
    predictions["T_subject"] = people_val
    predictions["E_subject"] = people_e
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "results.json").open("x", encoding="utf-8") as stream:
        json.dump(results, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    np.savez_compressed(OUT / "predictions.npz", **predictions)
    print("gain association", results["gain_association"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", required=True, type=int, choices=[42])
    main(parser.parse_args().seed)
