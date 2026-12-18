"""Compare personal direction projection and template distances in four feature spaces."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import softmax

from audit_v24_same_feature_calibration import fit_feature
from exp_matched_adaptation import OUT as MATCHED
from finalize_measurement_decoder import fit, measure_distance


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "MAtt_baseline/results/v100_direction_distance"
CACHE = ROOT / "MAtt_baseline/results/v100_shared_features"
GAINS = np.linspace(0, 3, 61)
PEOPLE_ALL = np.repeat(np.arange(9), 288)


def nll(y, probability):
    return float(-np.log(probability[np.arange(len(y)), y].clip(1e-15)).mean())


def base_accuracy(labels, probability, people):
    pred = probability.argmax(axis=1)
    match = pred == labels
    by_subject = [float(match[people == s].mean()) for s in range(9)]
    by_class = [float(match[labels == c].mean()) for c in range(4)]
    return {
        "correct": int(match.sum()),
        "accuracy": float(match.mean()),
        "macro_recall": float(np.mean(by_class)),
        "by_subject_accuracy": by_subject,
        "by_class_recall": by_class,
    }


def normalize_over_classes(raw, train_rows):
    centered = raw - raw.mean(axis=1, keepdims=True)
    scale = np.ones(9)
    for s in range(9):
        rows = train_rows[PEOPLE_ALL[train_rows] == s]
        value = float(np.sqrt(np.mean(centered[rows] ** 2)))
        if np.isfinite(value) and value > 0:
            scale[s] = value
    return centered / scale[PEOPLE_ALL, None], scale


def direction_scorer(x_train, y_train, train_rows):
    _, centers, directions, scales = fit_feature(x_train, y_train, train_rows)

    def score(x):
        people = PEOPLE_ALL[:len(x)]
        return (np.einsum("nd,ncd->nc", x - centers[people], directions["own"][people])
                / scales[people, None])

    return score, scales


def euclidean_scorer(x_train, y_train, train_rows):
    people_train = PEOPLE_ALL[train_rows]
    centers = np.empty((9, 4, x_train.shape[1]))
    for s in range(9):
        rows = train_rows[people_train == s]
        for c in range(4):
            centers[s, c] = x_train[rows[y_train[rows] == c]].mean(axis=0)

    def raw_score(x):
        people = PEOPLE_ALL[:len(x)]
        out = np.empty((len(x), 4))
        for s in range(9):
            mask = people == s
            out[mask] = -0.5 * ((x[mask, None, :] - centers[s][None]) ** 2).mean(axis=-1)
        return out

    raw_train = raw_score(x_train)
    _, scale = normalize_over_classes(raw_train, train_rows)

    def score(x):
        raw = raw_score(x)
        return (raw - raw.mean(axis=1, keepdims=True)) / scale[PEOPLE_ALL[:len(x)], None]

    return score, scale


def weighted_scorer(x_train, y_train, train_rows):
    people_train = PEOPLE_ALL[train_rows]
    train_views = [x_train[train_rows[people_train == s]] for s in range(9)]
    train_labels = [y_train[train_rows[people_train == s]] for s in range(9)]
    background, patterns, variance, factor = fit(train_views, train_labels, "shrink_half")

    def raw_score(x):
        people = PEOPLE_ALL[:len(x)]
        out = np.empty((len(x), 4))
        for s in range(9):
            mask = people == s
            distances, _, _ = measure_distance(
                x[mask], background[s], patterns[s], variance[s], factor
            )
            out[mask] = -distances
        return out

    raw_train = raw_score(x_train)
    _, scale = normalize_over_classes(raw_train, train_rows)

    def score(x):
        raw = raw_score(x)
        return (raw - raw.mean(axis=1, keepdims=True)) / scale[PEOPLE_ALL[:len(x)], None]

    return score, scale


def all_probe_scores(x_train, y_train, x_eval, train_rows, kind):
    if kind == "direction":
        scorer, scale = direction_scorer(x_train, y_train, train_rows)
        return scorer(x_train), scorer(x_eval), scale
    if kind == "euclidean":
        scorer, scale = euclidean_scorer(x_train, y_train, train_rows)
        return scorer(x_train), scorer(x_eval), scale
    if kind == "weighted":
        scorer, scale = weighted_scorer(x_train, y_train, train_rows)
        return scorer(x_train), scorer(x_eval), scale
    raise ValueError(kind)


def calibrate(shared, probe, y, people):
    logp = np.log(shared.clip(1e-12))

    def objective(gain):
        return nll(y, softmax(logp + gain * probe, axis=1))

    grid = [objective(g) for g in GAINS]
    best = float(GAINS[int(np.argmin(grid))])
    lo, hi = max(0.0, best - 0.1), min(3.0, best + 0.1)
    result = minimize_scalar(objective, bounds=(lo, hi), method="bounded")
    if result.success and result.fun < min(grid):
        best = float(result.x)
    return best, objective(0.0), objective(best)


def calibrated_summary(y, people, shared, probe, gain):
    old = shared.argmax(axis=1) == y
    probability = softmax(np.log(shared.clip(1e-12)) + gain * probe, axis=1)
    new = probability.argmax(axis=1) == y
    return {
        **base_accuracy(y, probability, people),
        "nll": nll(y, probability),
        "gain": gain,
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


def evaluate_probe(x_train, y_train, x_eval, y_eval, train_rows, validation, shared_t, shared_e, kind):
    q_train, q_eval, scale = all_probe_scores(x_train, y_train, x_eval, train_rows, kind)
    q_val = q_train[validation]
    y_val = y_train[validation]
    people_val = validation // 288
    people_e = np.arange(len(y_eval)) // 288
    gain, nll_before, nll_after = calibrate(shared_t, q_val, y_val, people_val)
    return {
        "probe_T_validation": base_accuracy(y_val, q_val, people_val),
        "probe_E": base_accuracy(y_eval, q_eval, people_e),
        "shared_plus_probe_T_validation": calibrated_summary(
            y_val, people_val, shared_t, q_val, gain),
        "shared_plus_probe_E": calibrated_summary(
            y_eval, people_e, shared_e, q_eval, gain),
        "gain": gain,
        "nll_before_after_T_validation": [nll_before, nll_after],
        "scale_range": [float(np.min(scale)), float(np.max(scale))],
    }, q_val, q_eval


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

    # Verify the existing d12 stage direction scores before extending the comparison.
    stage_t = np.load(ROOT / "MAtt_baseline/results/stage_transfer/T.npz")
    for name in ("input", "e2r", "tangent"):
        q_t, _, _ = all_probe_scores(
            t[f"d12_{name}"].astype(float), y_t, e[f"d12_{name}"].astype(float),
            train_rows, "direction",
        )
        np.testing.assert_allclose(q_t[validation], stage_t[f"{name}_own"], atol=3e-5, rtol=2e-4)

    spaces = {
        "EA input covariance (253)": (t["d12_input"].astype(float), e["d12_input"].astype(float)),
        "pre-attention convolution covariance (840)": (t["d12_e2r"].astype(float), e["d12_e2r"].astype(float)),
        "post-attention feature (312)": (t["d12_tangent"].astype(float), e["d12_tangent"].astype(float)),
    }
    results = {
        "seed": seed,
        "scope": "T validation selects one nonnegative calibration gain; E is the historical development day. "
                 "Direction projection uses T-fit RMS scaling; template distances use the same personal class "
                 "templates, with 5% class-variance shrinkage and 50% residual shrinkage for weighted distance.",
        "feature_spaces": {},
        "bands": {},
    }
    probes = {}
    for name, (x_t, x_e) in spaces.items():
        row = {}
        for kind in ("direction", "euclidean", "weighted"):
            result, q_val, q_e = evaluate_probe(
                x_t, y_t, x_e, y_e, train_rows, validation, shared_t, shared_e, kind)
            row[kind] = result
            probes[f"{name}__{kind}"] = (q_val, q_e)
            print(name, kind,
                  "probeE", round(100 * result["probe_E"]["accuracy"], 2),
                  "calE", round(100 * result["shared_plus_probe_E"]["accuracy"], 2),
                  "gain", round(result["gain"], 3), flush=True)
        results["feature_spaces"][name] = row

    band_t = t["bands"].astype(float)
    band_e = e["bands"].astype(float)
    band_names = [f"{int(low)}-{int(high)} Hz" for low, high in t["band_frequencies"]]
    band_rows = {}
    for index, name in enumerate(band_names):
        band_rows[name] = {}
        for kind in ("direction", "euclidean", "weighted"):
            result, _, _ = evaluate_probe(
                band_t[index], y_t, band_e[index], y_e, train_rows, validation,
                shared_t, shared_e, kind)
            band_rows[name][kind] = result
    results["bands"] = band_rows

    band_summary = {}
    for kind in ("direction", "euclidean", "weighted"):
        q_t = np.zeros((2592, 4))
        q_e = np.zeros((2592, 4))
        for index in range(len(band_names)):
            q_t_part, q_e_part, _ = all_probe_scores(
                band_t[index], y_t, band_e[index], train_rows, kind)
            q_t += q_t_part / len(band_names)
            q_e += q_e_part / len(band_names)
        q_val = q_t[validation]
        people_val = validation // 288
        people_e = np.arange(len(y_e)) // 288
        gain, nll_before, nll_after = calibrate(shared_t, q_val, y_val, people_val)
        band_summary[kind] = {
            "probe_T_validation": base_accuracy(y_val, q_val, people_val),
            "probe_E": base_accuracy(y_e, q_e, people_e),
            "shared_plus_probe_T_validation": calibrated_summary(
                y_val, people_val, shared_t, q_val, gain),
            "shared_plus_probe_E": calibrated_summary(
                y_e, people_e, shared_e, q_e, gain),
            "gain": gain,
            "nll_before_after_T_validation": [nll_before, nll_after],
        }
        probes[f"raw_seven_band_covariance__{kind}"] = (q_val, q_e)
        print("seven-band average", kind,
              "probeE", round(100 * band_summary[kind]["probe_E"]["accuracy"], 2),
              "calE", round(100 * band_summary[kind]["shared_plus_probe_E"]["accuracy"], 2),
              "gain", round(gain, 3), flush=True)
    results["feature_spaces"]["raw seven-band covariance (equal band average)"] = band_summary

    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "results.json").open("x", encoding="utf-8") as stream:
        json.dump(results, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    np.savez_compressed(
        OUT / "probes.npz",
        validation=validation,
        y_validation=y_val,
        y_E=y_e,
        shared_T=shared_t,
        shared_E=shared_e,
        **{f"{name.replace(' ', '_').replace('(', '').replace(')', '')}__T": value[0]
           for name, value in probes.items()},
        **{f"{name.replace(' ', '_').replace('(', '').replace(')', '')}__E": value[1]
           for name, value in probes.items()},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", required=True, type=int, choices=[42])
    main(parser.parse_args().seed)
