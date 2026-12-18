"""Use T-training reliability to shrink personal templates and adaptation strength."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from scipy.stats import spearmanr

from audit_common_personal_closure import normalize
from audit_erd_template_decoder import estimate_person
from audit_v24_same_feature_calibration import fit_feature
from exp_matched_adaptation import logfit, OUT as MATCHED
from finalize_measurement_decoder import fit, measure_distance


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "MAtt_baseline/results/v100_reliability_adaptation"
CACHE = ROOT / "MAtt_baseline/results/v100_shared_features"
PEOPLE = np.repeat(np.arange(9), 288)


def nll(y, probability):
    return float(-np.log(probability[np.arange(len(y)), y].clip(1e-15)).mean())


def fit_temperature(score, y):
    def objective(a):
        return nll(y, softmax(np.exp(a) * score, axis=1))
    result = minimize_scalar(objective, bounds=(-7, 5), method="bounded")
    assert result.success
    return float(np.exp(result.x))


def cosine(a, b):
    denom = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)
    return float(np.mean(np.sum(a * b, axis=-1) / np.maximum(denom, 1e-30)))


def subject_blocks(x, rows, y):
    stats = []
    for s in range(9):
        idx = rows[PEOPLE[rows] == s]
        background, delta, variance = estimate_person(x[idx], y[idx])
        stats.append((background, delta, variance, np.bincount(y[idx], minlength=4)))
    return stats


def template_noise(variance, counts):
    coef = np.array([
        9 / (16 * counts[c]) + sum(1 / (16 * counts[k]) for k in range(4) if k != c)
        for c in range(4)
    ])
    return float(np.mean(variance[None, :] * coef[:, None]))


def block_reliability(x, rows, y):
    stats = subject_blocks(x, rows, y)
    eta = np.array([template_noise(v, n) for _, _, v, n in stats])
    deltas = np.stack([d for _, d, _, _ in stats])
    group = (deltas.sum(axis=0)[None] - deltas) / 8
    offset = deltas - group
    consistency, snr, offset_rel = [], [], []
    for s in range(9):
        idx = rows[PEOPLE[rows] == s]
        local_runs = (idx % 288) // 48
        halves = []
        for parity in (0, 1):
            use = idx[local_runs % 2 == parity]
            _, d_half, _ = estimate_person(x[use], y[use])
            halves.append(d_half)
        consistency.append(np.mean([cosine(halves[0][c], halves[1][c]) for c in range(4)]))
        delta, variance = deltas[s], stats[s][2]
        snr.append(float(np.mean((delta ** 2) / variance[None, :])))
        noise = eta[s] + float(np.mean(np.delete(eta, s))) / 8
        energy = float(np.mean(offset[s] ** 2))
        offset_rel.append(float(np.clip(1 - noise / energy, 0, 1)))
    return {
        "direction_consistency": np.asarray(consistency),
        "snr_raw": np.asarray(snr),
        "offset_reliability": np.asarray(offset_rel),
        "template_noise": eta,
        "offset_energy": np.asarray([np.mean(offset[s] ** 2) for s in range(9)]),
        "deltas": deltas,
        "variance": np.stack([v for _, _, v, _ in stats]),
        "group": group,
        "offset": offset,
    }


def minmax(values):
    low, high = float(np.min(values)), float(np.max(values))
    if high <= low:
        return np.full(len(values), 0.5)
    return (values - low) / (high - low)


def band_scores(x, rows, background, template, variance, factor):
    out = np.empty((len(rows), 4))
    people = PEOPLE[rows]
    for s in range(9):
        mask = people == s
        if mask.any():
            distances, _, _ = measure_distance(
                x[rows[mask]], background[s], template[s], variance[s], factor
            )
            out[mask] = -0.5 * x.shape[1] * distances
    return out


def window_scores(x, rows, centers, directions, scales):
    people = PEOPLE[rows]
    return (np.einsum("nd,ncd->nc", x[rows] - centers[people], directions[people])
            / scales[people, None])


def evaluate(y, probability, base, people):
    pred = probability.argmax(axis=1)
    old = base.argmax(axis=1) == y
    new = pred == y
    return {
        "correct": int(new.sum()),
        "accuracy": float(new.mean()),
        "nll": nll(y, probability),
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


def fixed_weight_predictions(log_shared, personal_columns, weights, alpha, people):
    """Apply existing global weights while scaling the personal evidence per subject."""
    centered = personal_columns - personal_columns.mean(axis=1, keepdims=True)
    contribution = centered @ np.asarray(weights[1:])
    logits = weights[0] * log_shared + alpha[people][:, None] * contribution
    return softmax(logits, axis=1)


def main(seed):
    assert seed == 42
    t = np.load(CACHE / "features_T.npz")
    e = np.load(CACHE / "features_E.npz")
    train_rows = t["train"].astype(int)
    validation = t["validation"].astype(int)
    y_t, y_e = t["labels"].astype(int), e["labels"].astype(int)
    y_val = y_t[validation]
    people_val = validation // 288
    people_e = np.arange(2592) // 288
    shared_t = np.load(MATCHED / "T.npz")["shared"]
    shared_e = np.load(MATCHED / "E.npz")["shared"]
    log_shared_t = np.log(shared_t.clip(1e-12))
    log_shared_e = np.log(shared_e.clip(1e-12))
    np.testing.assert_array_equal(np.load(MATCHED / "T.npz")["index"], validation)

    # Personal window direction and band distances fitted on T training only.
    window_t = t["d12_e2r"].astype(float)
    window_e = e["d12_e2r"].astype(float)
    own_window, centers, directions, scales = fit_feature(window_t, y_t, train_rows)
    q_val = window_scores(window_t, validation, centers, directions["own"], scales)
    q_e = window_scores(window_e, np.arange(2592), centers, directions["own"], scales)

    bands_t = t["bands"].astype(float)
    bands_e = e["bands"].astype(float)
    band_names = [f"{int(low)}-{int(high)} Hz" for low, high in t["band_frequencies"]]
    band_logp_val, band_logp_e = [], []
    band_models = []
    for index, name in enumerate(band_names):
        train_people = PEOPLE[train_rows]
        train = [bands_t[index][train_rows[train_people == s]] for s in range(9)]
        train_labels = [y_t[train_rows[train_people == s]] for s in range(9)]
        background, own, variance, factor = fit(train, train_labels, "shrink_half")
        band_models.append((background, own, variance, factor))
        z_val = band_scores(bands_t[index], validation, background, own, variance, factor)
        z_e = band_scores(bands_e[index], np.arange(2592), background, own, variance, factor)
        temperature = fit_temperature(z_val, y_val)
        band_logp_val.append(softmax(temperature * z_val, axis=1))
        band_logp_e.append(softmax(temperature * z_e, axis=1))
    band_logp_val = np.log(np.stack(band_logp_val, axis=-1).clip(1e-12))
    band_logp_e = np.log(np.stack(band_logp_e, axis=-1).clip(1e-12))

    # Reliability metrics from T training records only.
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
    composite = np.mean([minmax(dir_raw), minmax(snr_raw), minmax(offset_raw)], axis=0)
    alphas = {
        "composite": composite,
        "offset": offset_raw,
        "direction_consistency": minmax(dir_raw),
        "snr": minmax(snr_raw),
        "uniform_half": np.full(9, 0.5),
        "uniform_full": np.ones(9),
    }
    reliability = {
        "definition": "All quantities use T training rows only. Direction consistency is split-half cosine over "
                      "even/odd runs; SNR is mean standardized class-contrast energy; offset reliability is "
                      "1 - estimated offset noise / offset energy. The composite averages min-max normalized "
                      "direction, SNR, and offset reliability across the nine participants.",
        "subjects": [f"S{i + 1:02d}" for i in range(9)],
        "direction_consistency_raw": dir_raw.tolist(),
        "snr_raw": snr_raw.tolist(),
        "offset_reliability_raw": offset_raw.tolist(),
        "composite": composite.tolist(),
        "alphas": {name: value.tolist() for name, value in alphas.items()},
        "window_components": {
            "direction_consistency": window_rel["direction_consistency"].tolist(),
            "snr_raw": window_rel["snr_raw"].tolist(),
            "offset_reliability": window_rel["offset_reliability"].tolist(),
            "template_noise": window_rel["template_noise"].tolist(),
            "offset_energy": window_rel["offset_energy"].tolist(),
        },
        "band_mean_components": {
            "direction_consistency": np.mean([r["direction_consistency"] for r in band_rel], axis=0).tolist(),
            "snr_raw": np.mean([r["snr_raw"] for r in band_rel], axis=0).tolist(),
            "offset_reliability": np.mean([r["offset_reliability"] for r in band_rel], axis=0).tolist(),
            "template_noise": np.mean([r["template_noise"] for r in band_rel], axis=0).tolist(),
            "offset_energy": np.mean([r["offset_energy"] for r in band_rel], axis=0).tolist(),
        },
    }

    existing_weights = np.array(
        json.loads((MATCHED / "selection.json").read_text())["shared_calibration"]["bank"]
    )
    personal_val = np.concatenate([q_val[..., None], band_logp_val], axis=-1)
    personal_e = np.concatenate([q_e[..., None], band_logp_e], axis=-1)
    assert personal_val.shape == (388, 4, 8) and personal_e.shape == (2592, 4, 8)

    results = {"seed": seed, "reliability": reliability, "fixed_weights": {}, "refit_weights": {},
               "template_shrinkage": {}, "additional_diagnostics": {}}
    predictions = {}

    # Reference personal calibration with existing global weights.
    x_own_val = np.concatenate([log_shared_t[..., None], personal_val], axis=-1)
    x_own_e = np.concatenate([log_shared_e[..., None], personal_e], axis=-1)
    p_existing_val = softmax(x_own_val @ existing_weights, axis=1)
    p_existing_e = softmax(x_own_e @ existing_weights, axis=1)
    np.testing.assert_allclose(p_existing_val, np.load(MATCHED / "T.npz")["personal"],
                               atol=2e-5, rtol=2e-4)
    np.testing.assert_allclose(p_existing_e, np.load(MATCHED / "E.npz")["personal"],
                               atol=2e-5, rtol=2e-4)
    results["existing_weights"] = existing_weights.tolist()
    results["shared"] = {
        "T_validation": evaluate(y_val, shared_t, shared_t, people_val),
        "E": evaluate(y_e, shared_e, shared_e, people_e),
    }
    results["fixed_weights"]["uniform_full"] = {
        "T_validation": evaluate(y_val, p_existing_val, shared_t, people_val),
        "E": evaluate(y_e, p_existing_e, shared_e, people_e),
    }

    for name, alpha in alphas.items():
        if name == "uniform_full":
            continue
        p_val = fixed_weight_predictions(log_shared_t, personal_val, existing_weights, alpha, people_val)
        p_e = fixed_weight_predictions(log_shared_e, personal_e, existing_weights, alpha, people_e)
        results["fixed_weights"][name] = {
            "T_validation": evaluate(y_val, p_val, shared_t, people_val),
            "E": evaluate(y_e, p_e, shared_e, people_e),
        }
        predictions[f"fixed_{name}_E"] = p_e

    # Re-select the nine global weights after subject-specific personal scaling.
    for name, alpha in alphas.items():
        alpha_val = alpha[people_val]
        alpha_e = alpha[people_e]
        scaled_val = personal_val * alpha_val[:, None, None]
        scaled_e = personal_e * alpha_e[:, None, None]
        cols_val = np.concatenate([log_shared_t[..., None], scaled_val], axis=-1)
        cols_e = np.concatenate([log_shared_e[..., None], scaled_e], axis=-1)
        weights = logfit(cols_val, y_val)
        p_val = softmax(cols_val @ weights, axis=1)
        p_e = softmax(cols_e @ weights, axis=1)
        results["refit_weights"][name] = {
            "alpha": alpha.tolist(),
            "weights": [float(x) for x in weights],
            "T_validation": evaluate(y_val, p_val, shared_t, people_val),
            "E": evaluate(y_e, p_e, shared_e, people_e),
        }
        predictions[f"refit_{name}_E"] = p_e

    # Reliability-driven template shrinkage: t = g + lambda_s * u.
    g_window = (own_window.sum(axis=0)[None] - own_window) / 8
    u_window = own_window - g_window
    band_groups = []
    for background, own, variance, factor in band_models:
        group = (own.sum(axis=0)[None] - own) / 8
        band_groups.append((background, group, own - group, variance, factor))

    for name in ("uniform_full", "uniform_half", "composite", "offset"):
        lam = alphas[name]
        window_template = g_window + lam[:, None, None] * u_window
        q_val_s = window_scores(window_t, validation, centers, normalize(window_template), scales)
        q_e_s = window_scores(window_e, np.arange(2592), centers,
                              normalize(window_template), scales)
        band_val_s, band_e_s = [], []
        for index, (background, group, offset, variance, factor) in enumerate(band_groups):
            template = group + lam[:, None, None] * offset
            z_val = band_scores(bands_t[index], validation, background, template, variance, factor)
            z_e = band_scores(bands_e[index], np.arange(2592), background, template, variance, factor)
            temperature = fit_temperature(z_val, y_val)
            band_val_s.append(softmax(temperature * z_val, axis=1))
            band_e_s.append(softmax(temperature * z_e, axis=1))
        band_val_s = np.log(np.stack(band_val_s, axis=-1).clip(1e-12))
        band_e_s = np.log(np.stack(band_e_s, axis=-1).clip(1e-12))
        cols_val = np.concatenate([
            log_shared_t[..., None], q_val_s[..., None], band_val_s
        ], axis=-1)
        cols_e = np.concatenate([
            log_shared_e[..., None], q_e_s[..., None], band_e_s
        ], axis=-1)
        weights = logfit(cols_val, y_val)
        p_val = softmax(cols_val @ weights, axis=1)
        p_e = softmax(cols_e @ weights, axis=1)
        results["template_shrinkage"][name] = {
            "lambda_by_subject": lam.tolist(),
            "weights": [float(x) for x in weights],
            "T_validation": evaluate(y_val, p_val, shared_t, people_val),
            "E": evaluate(y_e, p_e, shared_e, people_e),
        }
        predictions[f"shrink_{name}_E"] = p_e

    # T-validation complement diagnostic (not used to set alpha).
    # Per-subject net gain of existing personal calibration on T validation.
    old = shared_t.argmax(axis=1) == y_val
    new = p_existing_val.argmax(axis=1) == y_val
    val_net = np.array([
        (new & ~old)[people_val == s].sum() - (~new & old)[people_val == s].sum()
        for s in range(9)
    ])
    # T-training-only rank association between reliability and internal T-validation gain.
    diagnostics = {}
    for key, values in (
        ("direction_consistency", dir_raw),
        ("snr", snr_raw),
        ("offset_reliability", offset_raw),
        ("composite", composite),
    ):
        rho, p_value = spearmanr(values, val_net)
        diagnostics[key] = {"spearman_rho": float(rho), "p_value": float(p_value)}
    results["additional_diagnostics"] = {
        "T_validation_personal_net_by_subject": val_net.tolist(),
        "T_validation_net_reliability_association": diagnostics,
        "note": "T-validation gains are diagnostic only and are not used to set alpha or select a method.",
    }

    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "results.json").open("x", encoding="utf-8") as stream:
        json.dump(results, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    np.savez_compressed(OUT / "predictions.npz", **predictions)

    print("composite alpha", np.round(composite, 3), flush=True)
    print("offset alpha", np.round(offset_raw, 3), flush=True)
    for section in ("fixed_weights", "refit_weights", "template_shrinkage"):
        print(section, flush=True)
        for name, row in results[section].items():
            if "E" not in row:
                continue
            print(f"  {name:22s} T={row['T_validation']['correct']:3d} "
                  f"E={row['E']['correct']:4d} net={row['E']['net']:+4d} "
                  f"nll={row['T_validation']['nll']:.4f}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", required=True, type=int, choices=[42])
    main(parser.parse_args().seed)
