"""Compare group templates, personal offsets, shrunk templates and score differences."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import softmax

from audit_common_personal_closure import normalize
from audit_v24_same_feature_calibration import fit_feature
from exp_band_readout import OUT as BAND
from exp_direct_stage_fusion import loss
from exp_matched_adaptation import logfit, OUT as MATCHED
from finalize_measurement_decoder import fit, measure_distance


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "MAtt_baseline/results/v100_group_personal_terms"
CACHE = ROOT / "MAtt_baseline/results/v100_shared_features"
PEOPLE = np.repeat(np.arange(9), 288)
LAMBDAS = (0.25, 0.50, 0.75, 1.00)


def nll(y, probability):
    return float(-np.log(probability[np.arange(len(y)), y].clip(1e-15)).mean())


def fit_temperature(score, y):
    def objective(a):
        return nll(y, softmax(np.exp(a) * score, axis=1))
    result = minimize_scalar(objective, bounds=(-7, 5), method="bounded")
    assert result.success
    return float(np.exp(result.x))


def band_scores(x, rows, b, template, v, factor):
    """Negative one-half Mahalanobis squared distance, matching band_readout."""
    out = np.empty((len(rows), 4))
    people = PEOPLE[rows]
    for s in range(9):
        mask = people == s
        if mask.any():
            distances, _, _ = measure_distance(x[rows[mask]], b[s], template[s], v[s], factor)
            out[mask] = -0.5 * x.shape[1] * distances
    return out


def window_scores(x, rows, centers, directions, scales):
    people = PEOPLE[rows]
    return (np.einsum("nd,ncd->nc", x[rows] - centers[people], directions[people])
            / scales[people, None])


def evaluate_probability(y, probability, base, people):
    pred = probability.argmax(axis=1)
    old = base.argmax(axis=1) == y
    new = pred == y
    by_subject = [float(new[people == s].mean()) for s in range(9)]
    by_class = [float(new[y == c].mean()) for c in range(4)]
    return {
        "correct": int(new.sum()),
        "accuracy": float(new.mean()),
        "nll": nll(y, probability),
        "by_subject_accuracy": by_subject,
        "by_class_accuracy": by_class,
        "corrected": int((new & ~old).sum()),
        "new_errors": int((~new & old).sum()),
        "net": int((new & ~old).sum() - (~new & old).sum()),
        "net_by_subject": [
            int((new & ~old)[people == s].sum() - (~new & old)[people == s].sum())
            for s in range(9)
        ],
        "net_by_class": [
            int((new & ~old)[y == c].sum() - (~new & old)[y == c].sum())
            for c in range(4)
        ],
    }


def fit_and_evaluate(columns_t, columns_e, y_t, y_e, base_t, base_e, people_t, people_e):
    weights = logfit(columns_t, y_t)
    p_t = softmax(columns_t @ weights, axis=1)
    p_e = softmax(columns_e @ weights, axis=1)
    return {
        "weights": [float(x) for x in weights],
        "T_validation": evaluate_probability(y_t, p_t, base_t, people_t),
        "E": evaluate_probability(y_e, p_e, base_e, people_e),
    }, p_e


def main(seed):
    assert seed == 42
    t = np.load(CACHE / "features_T.npz")
    e = np.load(CACHE / "features_E.npz")
    train_rows = t["train"].astype(int)
    validation = t["validation"].astype(int)
    y_t, y_e = t["labels"].astype(int), e["labels"].astype(int)
    y_val = y_t[validation]
    shared_t = np.load(MATCHED / "T.npz")["shared"]
    shared_e = np.load(MATCHED / "E.npz")["shared"]
    np.testing.assert_array_equal(np.load(MATCHED / "T.npz")["index"], validation)
    log_shared_t = np.log(shared_t.clip(1e-12))
    log_shared_e = np.log(shared_e.clip(1e-12))

    # Window features and existing own/other8 scores.
    window_x_t = t["d12_e2r"].astype(float)
    window_x_e = e["d12_e2r"].astype(float)
    own_window, centers, directions, scales = fit_feature(window_x_t, y_t, train_rows)
    other8_window = (own_window.sum(axis=0)[None] - own_window) / 8
    incl_window = np.broadcast_to(own_window.mean(axis=0)[None], own_window.shape)
    offset_window = own_window - other8_window
    stage_t = np.load(ROOT / "MAtt_baseline/results/stage_transfer/T.npz")
    stage_e = np.load(ROOT / "MAtt_baseline/results/stage_transfer/E.npz")
    q_own_t = window_scores(window_x_t, validation, centers, normalize(own_window), scales)
    q_own_e = window_scores(window_x_e, np.arange(2592), centers,
                            normalize(own_window), scales)
    np.testing.assert_allclose(q_own_t, stage_t["e2r_own"], atol=3e-5, rtol=2e-4)
    q_other_t = window_scores(window_x_t, validation, centers,
                              normalize(other8_window), scales)
    q_other_e = window_scores(window_x_e, np.arange(2592), centers,
                              normalize(other8_window), scales)
    np.testing.assert_allclose(q_other_t, stage_t["e2r_other8"], atol=3e-5, rtol=2e-4)

    window_directions = {
        "personal_delta": normalize(own_window),
        "group_exclude": normalize(other8_window),
        "group_include": normalize(incl_window),
        "personal_offset_u": normalize(offset_window),
        "score_difference": None,
    }
    for lam in LAMBDAS:
        window_directions[f"g_plus_{lam:.2f}u"] = normalize(other8_window + lam * offset_window)

    q_t = {
        name: window_scores(window_x_t, validation, centers, direction, scales)
        for name, direction in window_directions.items() if direction is not None
    }
    q_e = {
        name: window_scores(window_x_e, np.arange(2592), centers, direction, scales)
        for name, direction in window_directions.items() if direction is not None
    }
    q_t["score_difference"] = q_t["personal_delta"] - q_t["group_exclude"]
    q_e["score_difference"] = q_e["personal_delta"] - q_e["group_exclude"]

    # Band models fitted only on T training rows.
    bands_t = t["bands"].astype(float)
    bands_e = e["bands"].astype(float)
    band_names = [f"{int(low)}-{int(high)} Hz" for low, high in t["band_frequencies"]]
    band_z_t = {}
    band_z_e = {}
    band_logp_t = {}
    band_logp_e = {}
    for band_index, band_name in enumerate(band_names):
        x_t = bands_t[band_index]
        x_e = bands_e[band_index]
        train_people = PEOPLE[train_rows]
        train = [x_t[train_rows[train_people == s]] for s in range(9)]
        train_labels = [y_t[train_rows[train_people == s]] for s in range(9)]
        background, own, variance, factor = fit(train, train_labels, "shrink_half")
        group = (own.sum(axis=0)[None] - own) / 8
        incl = np.broadcast_to(own.mean(axis=0)[None], own.shape)
        u = own - group
        templates = {
            "personal_delta": own,
            "group_exclude": group,
            "group_include": incl,
            "g_plus_0.25u": group + 0.25 * u,
            "g_plus_0.50u": group + 0.50 * u,
            "g_plus_0.75u": group + 0.75 * u,
            "g_plus_1.00u": own,
        }
        for name, template in templates.items():
            z_val = band_scores(x_t, validation, background, template, variance, factor)
            z_e = band_scores(x_e, np.arange(2592), background, template, variance, factor)
            band_z_t.setdefault(name, {})[band_name] = z_val
            band_z_e.setdefault(name, {})[band_name] = z_e
            scale = fit_temperature(z_val, y_val)
            band_logp_t.setdefault(name, {})[band_name] = softmax(scale * z_val, axis=1)
            band_logp_e.setdefault(name, {})[band_name] = softmax(scale * z_e, axis=1)
        z_diff_val = band_z_t["personal_delta"][band_name] - band_z_t["group_exclude"][band_name]
        z_diff_e = band_z_e["personal_delta"][band_name] - band_z_e["group_exclude"][band_name]
        scale = fit_temperature(z_diff_val, y_val)
        band_logp_t.setdefault("score_difference", {})[band_name] = softmax(scale * z_diff_val, axis=1)
        band_logp_e.setdefault("score_difference", {})[band_name] = softmax(scale * z_diff_e, axis=1)
        if band_index == 0:
            # Verify exact agreement with the frozen own-band probabilities.
            saved_t = np.load(BAND / "T.npz")["own_0"]
            saved_e = np.load(BAND / "E.npz")["own_0"]
            np.testing.assert_allclose(
                band_logp_t["personal_delta"][band_name], saved_t, atol=3e-5, rtol=2e-4)
            np.testing.assert_allclose(
                band_logp_e["personal_delta"][band_name], saved_e, atol=3e-5, rtol=2e-4)
        print("band", band_name, "ready", flush=True)

    # Existing personal joint reproduction check.
    existing_weights = np.array(
        json.loads((MATCHED / "selection.json").read_text())["shared_calibration"]["bank"]
    )
    x_own_t = np.concatenate(
        [log_shared_t[..., None], q_t["personal_delta"][..., None],
         np.stack([np.log(band_logp_t["personal_delta"][b].clip(1e-12)) for b in band_names], axis=-1)],
        axis=-1,
    )
    x_own_e = np.concatenate(
        [log_shared_e[..., None], q_e["personal_delta"][..., None],
         np.stack([np.log(band_logp_e["personal_delta"][b].clip(1e-12)) for b in band_names], axis=-1)],
        axis=-1,
    )
    np.testing.assert_allclose(
        softmax(x_own_t @ existing_weights, axis=1), np.load(MATCHED / "T.npz")["personal"],
        atol=2e-5, rtol=2e-4)
    np.testing.assert_allclose(
        softmax(x_own_e @ existing_weights, axis=1), np.load(MATCHED / "E.npz")["personal"],
        atol=2e-5, rtol=2e-4)
    print("verified existing joint personal calibration", flush=True)

    base_t = shared_t
    base_e = shared_e
    people_val = validation // 288
    people_e = np.arange(2592) // 288
    results = {
        "seed": seed,
        "scope": "All scales and weights are fitted on the 388 T-validation trials only; E is the historical "
                 "development day. Group templates exclude the target in the primary group arms; group_include "
                 "is recorded as a reference.",
        "group_definition": "g_exclude = equal-weight mean of the other eight subjects' T-fit task templates; "
                            "u = personal template minus g_exclude.",
        "existing_joint_weights": existing_weights.tolist(),
        "window_only": {},
        "band_only": {},
        "joint": {},
    }
    predictions = {}

    def add_result(section, name, cols_t, cols_e):
        result, p_e = fit_and_evaluate(
            cols_t, cols_e, y_val, y_e, base_t, base_e, people_val, people_e)
        results[section][name] = result
        predictions[f"{section}__{name}"] = p_e
        print(section, name, "T", result["T_validation"]["correct"],
              "E", result["E"]["correct"], "net", result["E"]["net"], flush=True)
        return result

    # Window-only comparisons (shared + one direction score).
    for name in ("group_exclude", "group_include", "personal_delta", "personal_offset_u",
                 "score_difference", "g_plus_0.25u", "g_plus_0.50u", "g_plus_0.75u",
                 "g_plus_1.00u"):
        cols_t = np.concatenate([log_shared_t[..., None], q_t[name][..., None]], axis=-1)
        cols_e = np.concatenate([log_shared_e[..., None], q_e[name][..., None]], axis=-1)
        add_result("window_only", name, cols_t, cols_e)

    # Band-only comparisons (shared + seven band log-probabilities).
    for name in ("group_exclude", "group_include", "personal_delta", "score_difference",
                 "g_plus_0.25u", "g_plus_0.50u", "g_plus_0.75u", "g_plus_1.00u"):
        cols_t = np.concatenate(
            [log_shared_t[..., None],
             np.stack([np.log(band_logp_t[name][b].clip(1e-12)) for b in band_names], axis=-1)],
            axis=-1)
        cols_e = np.concatenate(
            [log_shared_e[..., None],
             np.stack([np.log(band_logp_e[name][b].clip(1e-12)) for b in band_names], axis=-1)],
            axis=-1)
        add_result("band_only", name, cols_t, cols_e)

    # Joint comparisons: shared + window direction + seven band log-probabilities.
    joint_names = (
        "group_exclude", "group_include", "personal_delta", "score_difference",
        "g_plus_0.25u", "g_plus_0.50u", "g_plus_0.75u", "g_plus_1.00u",
    )
    for name in joint_names:
        window_name = name if name in q_t else "personal_delta"
        cols_t = np.concatenate(
            [log_shared_t[..., None], q_t[window_name][..., None],
             np.stack([np.log(band_logp_t[name][b].clip(1e-12)) for b in band_names], axis=-1)],
            axis=-1)
        cols_e = np.concatenate(
            [log_shared_e[..., None], q_e[window_name][..., None],
             np.stack([np.log(band_logp_e[name][b].clip(1e-12)) for b in band_names], axis=-1)],
            axis=-1)
        add_result("joint", name, cols_t, cols_e)

    # Replace only the window direction with u, keeping personal band templates.
    cols_t = np.concatenate(
        [log_shared_t[..., None], q_t["personal_offset_u"][..., None],
         np.stack([np.log(band_logp_t["personal_delta"][b].clip(1e-12)) for b in band_names], axis=-1)],
        axis=-1)
    cols_e = np.concatenate(
        [log_shared_e[..., None], q_e["personal_offset_u"][..., None],
         np.stack([np.log(band_logp_e["personal_delta"][b].clip(1e-12)) for b in band_names], axis=-1)],
        axis=-1)
    add_result("joint", "window_u_band_personal", cols_t, cols_e)

    # Summary choice by T-validation NLL among the shrunk joint models.
    shrunk = ["g_plus_0.25u", "g_plus_0.50u", "g_plus_0.75u", "g_plus_1.00u"]
    selected = min(shrunk, key=lambda name: results["joint"][name]["T_validation"]["nll"])
    results["joint"]["selected_shrunk_by_T_nll"] = {
        "name": selected,
        "lambda": 1.0 if selected.endswith("1.00u") else float(selected[len("g_plus_"):-1]),
        "result": results["joint"][selected],
    }

    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "results.json").open("x", encoding="utf-8") as stream:
        json.dump(results, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    np.savez_compressed(OUT / "predictions.npz", **predictions)
    print("selected shrunk joint by T NLL:", selected, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", required=True, type=int, choices=[42])
    main(parser.parse_args().seed)
