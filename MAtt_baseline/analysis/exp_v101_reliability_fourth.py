"""v101: add the T-validation personal-supplement indicator and test weight compensation."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import softmax
from scipy.stats import spearmanr

from audit_common_personal_closure import normalize
from audit_erd_template_decoder import estimate_person
from audit_v24_same_feature_calibration import fit_feature
from exp_matched_adaptation import logfit, OUT as MATCHED
from exp_v100_reliability_adaptation import (
    PEOPLE,
    band_scores,
    block_reliability,
    evaluate,
    fit_temperature,
    fixed_weight_predictions,
    minmax,
    window_scores,
)
from finalize_measurement_decoder import fit, measure_distance


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "MAtt_baseline/results/v101_reliability_fourth"
CACHE = ROOT / "MAtt_baseline/results/v100_shared_features"


def nll(y, p):
    return float(-np.log(p[np.arange(len(y)), y].clip(1e-15)).mean())


def cross_fitted_personal_supplement(x_own, y, people, shared, parity):
    """Two-fold run-parity cross-fit of the nine global calibration weights within T validation."""
    net = np.zeros((2, 9), dtype=float)
    nll_gain = np.zeros((2, 9), dtype=float)
    counts = np.zeros((2, 9), dtype=float)
    fold_details = []
    for fold in range(2):
        fit_rows = np.flatnonzero(parity != fold)
        held_rows = np.flatnonzero(parity == fold)
        weights = logfit(x_own[fit_rows], y[fit_rows])
        probability = softmax(x_own[held_rows] @ weights, axis=1)
        base = shared[held_rows]
        held_y = y[held_rows]
        held_people = people[held_rows]
        old = base.argmax(1) == held_y
        new = probability.argmax(1) == held_y
        for s in range(9):
            rows = held_people == s
            net[fold, s] = int((new & ~old)[rows].sum() - (~new & old)[rows].sum())
            counts[fold, s] = int(rows.sum())
            nll_gain[fold, s] = (
                -np.log(base[rows][np.arange(rows.sum()), held_y[rows]].clip(1e-15)).mean()
                + np.log(probability[rows][np.arange(rows.sum()), held_y[rows]].clip(1e-15)).mean()
            )
        fold_details.append(
            {
                "fold": fold,
                "fit_rows": len(fit_rows),
                "held_rows": len(held_rows),
                "weights": [float(x) for x in weights],
                "T_validation_correct": int((probability.argmax(1) == held_y).sum()),
            }
        )
    return {
        "net_by_subject": net.sum(0).tolist(),
        "nll_gain_by_subject": np.average(nll_gain, axis=0, weights=counts).tolist(),
        "fold_net": net.tolist(),
        "fold_nll_gain": nll_gain.tolist(),
        "held_counts": counts.sum(0).astype(int).tolist(),
        "folds": fold_details,
    }


def main(seed):
    assert seed == 42
    t = np.load(CACHE / "features_T.npz")
    e = np.load(CACHE / "features_E.npz")
    train_rows = t["train"].astype(int)
    validation = t["validation"].astype(int)
    y_t = t["labels"].astype(int)
    y_e = e["labels"].astype(int)
    y_val = y_t[validation]
    people_val = validation // 288
    people_e = np.arange(2592) // 288
    shared_t = np.load(MATCHED / "T.npz")["shared"]
    shared_e = np.load(MATCHED / "E.npz")["shared"]
    log_shared_t = np.log(shared_t.clip(1e-12))
    log_shared_e = np.log(shared_e.clip(1e-12))
    np.testing.assert_array_equal(np.load(MATCHED / "T.npz")["index"], validation)

    window_t = t["d12_e2r"].astype(float)
    window_e = e["d12_e2r"].astype(float)
    own_window, centers, directions, scales = fit_feature(window_t, y_t, train_rows)
    q_val = window_scores(window_t, validation, centers, directions["own"], scales)
    q_e = window_scores(window_e, np.arange(2592), centers, directions["own"], scales)

    bands_t = t["bands"].astype(float)
    bands_e = e["bands"].astype(float)
    band_names = [f"{int(low)}-{int(high)} Hz" for low, high in t["band_frequencies"]]
    band_logp_val, band_logp_e, band_models = [], [], []
    for index, _ in enumerate(band_names):
        train_people = PEOPLE[train_rows]
        train = [bands_t[index][train_rows[train_people == s]] for s in range(9)]
        train_labels = [y_t[train_rows[train_people == s]] for s in range(9)]
        background, own, variance, factor = fit(train, train_labels, "shrink_half")
        band_models.append((background, own, variance, factor))
        z_val = band_scores(bands_t[index], validation, background, own, variance, factor)
        z_e = band_scores(
            bands_e[index], np.arange(2592), background, own, variance, factor
        )
        temperature = fit_temperature(z_val, y_val)
        band_logp_val.append(softmax(temperature * z_val, axis=1))
        band_logp_e.append(softmax(temperature * z_e, axis=1))
    band_logp_val = np.log(np.stack(band_logp_val, axis=-1).clip(1e-12))
    band_logp_e = np.log(np.stack(band_logp_e, axis=-1).clip(1e-12))

    # T-training reliability (the three v100 indicators).
    window_rel = block_reliability(window_t, train_rows, y_t)
    band_rel = [block_reliability(bands_t[i], train_rows, y_t) for i in range(7)]
    dir_raw = 0.5 * (
        window_rel["direction_consistency"]
        + np.mean([r["direction_consistency"] for r in band_rel], axis=0)
    )
    snr_raw = 0.5 * (
        window_rel["snr_raw"] + np.mean([r["snr_raw"] for r in band_rel], axis=0)
    )
    offset_raw = 0.5 * (
        window_rel["offset_reliability"]
        + np.mean([r["offset_reliability"] for r in band_rel], axis=0)
    )
    composite3 = np.mean(
        [minmax(dir_raw), minmax(snr_raw), minmax(offset_raw)], axis=0
    )

    existing_weights = np.array(
        json.loads((MATCHED / "selection.json").read_text())["shared_calibration"]["bank"]
    )
    personal_val = np.concatenate([q_val[..., None], band_logp_val], axis=-1)
    personal_e = np.concatenate([q_e[..., None], band_logp_e], axis=-1)
    x_own_val = np.concatenate([log_shared_t[..., None], personal_val], axis=-1)
    x_own_e = np.concatenate([log_shared_e[..., None], personal_e], axis=-1)
    p_existing_val = softmax(x_own_val @ existing_weights, axis=1)
    p_existing_e = softmax(x_own_e @ existing_weights, axis=1)
    np.testing.assert_allclose(
        p_existing_val, np.load(MATCHED / "T.npz")["personal"], atol=2e-5, rtol=2e-4
    )
    np.testing.assert_allclose(
        p_existing_e, np.load(MATCHED / "E.npz")["personal"], atol=2e-5, rtol=2e-4
    )

    parity = ((validation % 288) // 48) % 2
    supplement = cross_fitted_personal_supplement(
        x_own_val, y_val, people_val, shared_t, parity
    )
    val_net = np.asarray(supplement["net_by_subject"], dtype=float)
    val_nll = np.asarray(supplement["nll_gain_by_subject"], dtype=float)
    supp_net_alpha = minmax(val_net)
    supp_nll_alpha = minmax(val_nll)
    comp4_net = np.mean(
        [minmax(dir_raw), minmax(snr_raw), minmax(offset_raw), supp_net_alpha],
        axis=0,
    )
    comp4_nll = np.mean(
        [minmax(dir_raw), minmax(snr_raw), minmax(offset_raw), supp_nll_alpha],
        axis=0,
    )
    alphas = {
        "uniform_full": np.ones(9),
        "uniform_half": np.full(9, 0.5),
        "composite3": composite3,
        "supp_net": supp_net_alpha,
        "supp_nll": supp_nll_alpha,
        "composite4_net": comp4_net,
        "composite4_nll": comp4_nll,
    }
    results = {
        "seed": seed,
        "scope": "T-training indicators plus T-validation cross-fit supplement; E is historical development",
        "supplement": supplement,
        "supplement_note": (
            "The fourth indicator uses two-fold run-parity cross-fitting inside the 388 T-validation "
            "rows: nine weights are fitted on one fold and per-subject net correction/NLL gain is "
            "measured on the other fold, then averaged over folds. T-validation metrics after inserting "
            "this indicator are not independent of the indicator's construction."
        ),
        "indicator_raw": {
            "direction_consistency_raw": dir_raw.tolist(),
            "snr_raw": snr_raw.tolist(),
            "offset_reliability_raw": offset_raw.tolist(),
            "supplement_net": val_net.tolist(),
            "supplement_nll_gain": val_nll.tolist(),
        },
        "alphas": {name: value.tolist() for name, value in alphas.items()},
        "fixed_weights": {},
        "refit_weights": {},
        "template_shrinkage": {},
        "uniform_half_equivalence": {},
    }
    prediction_store = {}

    for name, alpha in alphas.items():
        p_val = fixed_weight_predictions(
            log_shared_t, personal_val, existing_weights, alpha, people_val
        )
        p_e = fixed_weight_predictions(
            log_shared_e, personal_e, existing_weights, alpha, people_e
        )
        results["fixed_weights"][name] = {
            "alpha": alpha.tolist(),
            "T_validation": evaluate(y_val, p_val, shared_t, people_val),
            "E": evaluate(y_e, p_e, shared_e, people_e),
        }
        prediction_store[f"fixed_{name}_T"] = p_val
        prediction_store[f"fixed_{name}_E"] = p_e
        scaled_val = personal_val * alpha[people_val][:, None, None]
        scaled_e = personal_e * alpha[people_e][:, None, None]
        cols_val = np.concatenate([log_shared_t[..., None], scaled_val], axis=-1)
        cols_e = np.concatenate([log_shared_e[..., None], scaled_e], axis=-1)
        weights = logfit(cols_val, y_val)
        p_refit_val = softmax(cols_val @ weights, axis=1)
        p_refit_e = softmax(cols_e @ weights, axis=1)
        results["refit_weights"][name] = {
            "alpha": alpha.tolist(),
            "weights": [float(x) for x in weights],
            "T_validation": evaluate(y_val, p_refit_val, shared_t, people_val),
            "E": evaluate(y_e, p_refit_e, shared_e, people_e),
        }
        prediction_store[f"refit_{name}_T"] = p_refit_val
        prediction_store[f"refit_{name}_E"] = p_refit_e

    # Check algebraically whether uniform half + refit weights compensate personal scaling.
    w_full = np.asarray(results["refit_weights"]["uniform_full"]["weights"])
    w_half = np.asarray(results["refit_weights"]["uniform_half"]["weights"])
    cols_full_val = np.concatenate(
        [log_shared_t[..., None], personal_val], axis=-1
    )
    cols_half_val = np.concatenate(
        [log_shared_t[..., None], personal_val * 0.5], axis=-1
    )
    cols_full_e = np.concatenate([log_shared_e[..., None], personal_e], axis=-1)
    cols_half_e = np.concatenate(
        [log_shared_e[..., None], personal_e * 0.5], axis=-1
    )
    p_full_val = softmax(cols_full_val @ w_full, axis=1)
    p_half_val = softmax(cols_half_val @ w_half, axis=1)
    p_full_e = softmax(cols_full_e @ w_full, axis=1)
    p_half_e = softmax(cols_half_e @ w_half, axis=1)
    results["uniform_half_equivalence"] = {
        "full_weights": w_full.tolist(),
        "half_weights": w_half.tolist(),
        "half_personal_weights_div_full": (
            w_half[1:] / np.maximum(w_full[1:], 1e-12)
        ).tolist(),
        "T_validation_max_probability_diff": float(
            np.max(np.abs(p_full_val - p_half_val))
        ),
        "E_max_probability_diff": float(np.max(np.abs(p_full_e - p_half_e))),
        "E_argmax_diff_count": int(
            (p_full_e.argmax(1) != p_half_e.argmax(1)).sum()
        ),
        "note": (
            "Scaling personal columns by 0.5 and doubling all personal weights leaves the "
            "logits unchanged when no nonnegativity/upper bound binds. The T-validation "
            "optimizer does this up to numerical tolerance; the one E decision flip is a "
            "boundary rounding effect, not a separate adaptation mechanism."
        ),
    }

    # Template shrinkage in the same form as v100 E6.
    g_window = (own_window.sum(axis=0)[None] - own_window) / 8
    u_window = own_window - g_window
    band_groups = []
    for background, own, variance, factor in band_models:
        group = (own.sum(axis=0)[None] - own) / 8
        band_groups.append((background, group, own - group, variance, factor))
    for name in ("uniform_full", "uniform_half", "composite3", "supp_net",
                 "supp_nll", "composite4_net", "composite4_nll"):
        lam = alphas[name]
        window_template = g_window + lam[:, None, None] * u_window
        q_val_s = window_scores(
            window_t, validation, centers, normalize(window_template), scales
        )
        q_e_s = window_scores(
            window_e, np.arange(2592), centers, normalize(window_template), scales
        )
        band_val_s, band_e_s = [], []
        for index, (background, group, offset, variance, factor) in enumerate(band_groups):
            template = group + lam[:, None, None] * offset
            z_val = band_scores(
                bands_t[index], validation, background, template, variance, factor
            )
            z_e = band_scores(
                bands_e[index], np.arange(2592), background, template, variance, factor
            )
            temperature = fit_temperature(z_val, y_val)
            band_val_s.append(softmax(temperature * z_val, axis=1))
            band_e_s.append(softmax(temperature * z_e, axis=1))
        band_val_s = np.log(np.stack(band_val_s, axis=-1).clip(1e-12))
        band_e_s = np.log(np.stack(band_e_s, axis=-1).clip(1e-12))
        cols_val = np.concatenate(
            [log_shared_t[..., None], q_val_s[..., None], band_val_s], axis=-1
        )
        cols_e = np.concatenate(
            [log_shared_e[..., None], q_e_s[..., None], band_e_s], axis=-1
        )
        weights = logfit(cols_val, y_val)
        p_val = softmax(cols_val @ weights, axis=1)
        p_e = softmax(cols_e @ weights, axis=1)
        results["template_shrinkage"][name] = {
            "lambda_by_subject": lam.tolist(),
            "weights": [float(x) for x in weights],
            "T_validation": evaluate(y_val, p_val, shared_t, people_val),
            "E": evaluate(y_e, p_e, shared_e, people_e),
        }
        prediction_store[f"shrink_{name}_T"] = p_val
        prediction_store[f"shrink_{name}_E"] = p_e

    # Association of the fourth indicator with the three training metrics.
    associations = {}
    for key, values in (
        ("direction_consistency", dir_raw),
        ("snr", snr_raw),
        ("offset_reliability", offset_raw),
        ("composite3", composite3),
    ):
        rho, p_value = spearmanr(values, val_net)
        rho_nll, p_value_nll = spearmanr(values, val_nll)
        associations[key] = {
            "with_net_rho": float(rho),
            "with_net_p": float(p_value),
            "with_nll_gain_rho": float(rho_nll),
            "with_nll_gain_p": float(p_value_nll),
        }
    results["associations"] = associations
    results["shared"] = {
        "T_validation": evaluate(y_val, shared_t, shared_t, people_val),
        "E": evaluate(y_e, shared_e, shared_e, people_e),
    }

    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "results.json").open("x", encoding="utf-8") as stream:
        json.dump(results, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    np.savez_compressed(
        OUT / "predictions.npz",
        **prediction_store,
        T_full=p_full_val,
        T_half=p_half_val,
        E_full=p_full_e,
        E_half=p_half_e,
    )
    for section in ("fixed_weights", "refit_weights", "template_shrinkage"):
        print(section, flush=True)
        for name, row in results[section].items():
            print(
                f"  {name:16s} T={row['T_validation']['correct']:3d} "
                f"E={row['E']['correct']:4d} net={row['E']['net']:+4d} "
                f"T_nll={row['T_validation']['nll']:.4f}",
                flush=True,
            )
    print("supp_net", results["supplement"]["net_by_subject"], flush=True)
    print("supp_nll", np.round(val_nll, 3).tolist(), flush=True)
    print("half/full max E prob diff", results["uniform_half_equivalence"]["E_max_probability_diff"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", required=True, type=int, choices=[42])
    main(parser.parse_args().seed)
