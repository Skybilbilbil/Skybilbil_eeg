"""v101: alignment, scale, overlap and multi-kernel comparisons for the frequency branch."""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from scipy.io import loadmat
from scipy.linalg import solve
from scipy.optimize import minimize
from scipy.special import softmax

from exp_band_readout import BANDS, features, loss, scale, shared_fit, signals, sqdist
from exp_direct_stage_fusion import labels
from exp_mixopt_d12 import DATA, SUBJ, apply_ea_to_numpy
from exp_v100_branch_ablation import choose_weights, combine, delta, summarize


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "MAtt_baseline/results"
OUT = RESULTS / "v101_frequency_branch"
OLD = RESULTS / "shared_training_day"
BRANCH = RESULTS / "v100_branch_ablation"
VALIDATION = OLD / "T_validation.npz"
ORIGINAL_WEIGHTS = np.array([0.15, 0.60, 0.25])
DISJOINT = [(4, 8), (8, 13), (13, 20), (20, 30), (30, 40)]


def aligned_signals(day, references):
    key = "x_train" if day == "T" else "x_test"
    out = []
    for s, person in enumerate(SUBJ):
        path = DATA / f"BCIC_{person}_{day}.mat"
        raw = loadmat(path, variable_names=[key])[key].astype(np.float64)
        aligned = apply_ea_to_numpy(raw, references[s])
        out.append(aligned[:, :, 124:562].astype(np.float32))
    return out


def extract(blocks, bands):
    return np.stack([features(blocks, band) for band in bands]).astype(np.float64)


def concat_whole(features_4d):
    count = features_4d.shape[1]
    return np.concatenate(
        [features_4d[i, :, 0, :].reshape(count, -1) for i in range(len(features_4d))],
        axis=1,
    )


def fit_concat_kernel(name, x_t, x_e, train, validation, y_t, y_e):
    params, alpha, p_val = shared_fit(x_t, train, validation, y_t)
    choice = params["choice"]
    kernel = np.exp(
        -choice["g"] * sqdist(x_e, x_t[train]) / params["median"]
    )
    p_e = softmax(choice["s"] * (kernel @ alpha), axis=1)
    return {
        "name": name,
        "T_validation": p_val,
        "E": p_e,
        "choice": {
            "median": float(params["median"]),
            "gamma": float(choice["g"]),
            "reg": float(choice["reg"]),
            "temperature": float(choice["s"]),
            "T_validation_nll": float(choice["nll"]),
            "T_validation_correct": int(choice["correct"]),
        },
        "grid": params["grid"],
    }


def kernel_matrices(x_bands_t, x_bands_e, train, validation, gamma):
    dtr, dva, de, medians = [], [], [], []
    for b in range(len(x_bands_t)):
        d_train = sqdist(x_bands_t[b][train], x_bands_t[b][train])
        d_val = sqdist(x_bands_t[b][validation], x_bands_t[b][train])
        d_e = sqdist(x_bands_e[b], x_bands_t[b][train])
        median = float(np.median(d_train[np.triu_indices(len(train), 1)]))
        dtr.append(d_train)
        dva.append(d_val)
        de.append(d_e)
        medians.append(median)
    ktr = np.stack([np.exp(-gamma * dtr[b] / medians[b]) for b in range(len(dtr))])
    kva = np.stack([np.exp(-gamma * dva[b] / medians[b]) for b in range(len(dva))])
    ke = np.stack([np.exp(-gamma * de[b] / medians[b]) for b in range(len(de))])
    return ktr, kva, ke, medians


def fit_multikernel(name, x_bands_t, x_bands_e, train, validation, y_t, y_e):
    best = None
    grid = {}
    target = np.eye(4)[y_t[train]] - 0.25
    for gamma in (0.3, 1.0, 3.0):
        ktr, kva, ke, medians = kernel_matrices(
            x_bands_t, x_bands_e, train, validation, gamma
        )
        for reg in (0.01, 0.1, 1.0):
            kt = ktr.mean(0)
            kv = kva.mean(0)
            ke_mean = ke.mean(0)
            alpha = solve(kt + reg * np.eye(len(train)), target, assume_a="pos")
            scores = kv @ alpha
            temperature = scale(scores, y_t[validation])
            p_val = softmax(temperature * scores, axis=1)
            p_e = softmax(temperature * (ke_mean @ alpha), axis=1)
            nll = loss(y_t[validation], p_val)
            row = {
                "gamma": gamma,
                "reg": reg,
                "temperature": float(temperature),
                "T_validation_nll": float(nll),
                "T_validation_correct": int((p_val.argmax(1) == y_t[validation]).sum()),
                "medians": medians,
            }
            grid[f"{gamma}/{reg}"] = row
            if best is None or nll < best["T_validation_nll"]:
                best = {
                    **row,
                    "T_validation": p_val,
                    "E": p_e,
                    "equal_weights": [1.0 / len(ktr)] * len(ktr),
                }
    # Restore the selected gamma/reg matrices for weight optimization.
    gamma = best["gamma"]
    reg = best["reg"]
    ktr, kva, ke, medians = kernel_matrices(
        x_bands_t, x_bands_e, train, validation, gamma
    )

    def evaluate(weights):
        kt = np.tensordot(weights, ktr, axes=1)
        kv = np.tensordot(weights, kva, axes=1)
        ke_weighted = np.tensordot(weights, ke, axes=1)
        alpha = solve(kt + reg * np.eye(len(train)), target, assume_a="pos")
        scores = kv @ alpha
        temperature = scale(scores, y_t[validation])
        p_val = softmax(temperature * scores, axis=1)
        p_e = softmax(temperature * (ke_weighted @ alpha), axis=1)
        return loss(y_t[validation], p_val), p_val, p_e, temperature

    def objective(u):
        shifted = u - u.max()
        weights = np.exp(shifted)
        weights /= weights.sum()
        return evaluate(weights)[0]

    start = time.perf_counter()
    result = minimize(
        objective,
        np.zeros(len(ktr)),
        method="L-BFGS-B",
        bounds=[(-5.0, 5.0)] * len(ktr),
        options={"maxiter": 30, "ftol": 1e-5, "eps": 1e-2},
    )
    weights = np.exp(result.x - result.x.max())
    weights /= weights.sum()
    nll, p_val, p_e, temperature = evaluate(weights)
    return {
        "name": name,
        "T_validation": best["T_validation"],
        "E": best["E"],
        "equal_choice": {k: v for k, v in best.items() if k not in ("T_validation", "E")},
        "selected": {
            "gamma": gamma,
            "reg": reg,
            "weights": weights.tolist(),
            "T_validation_nll": float(nll),
            "T_validation_correct": int((p_val.argmax(1) == y_t[validation]).sum()),
            "temperature": float(temperature),
            "success": bool(result.success),
            "iterations": int(result.nit),
            "function_evaluations": int(result.nfev),
            "elapsed_s": float(time.perf_counter() - start),
        },
        "selected_T_validation": p_val,
        "selected_E": p_e,
        "grid": grid,
        "medians": medians,
        "kernel_matrices": (ktr, kva, ke),
    }


def band_redundancy(bands, ktr, medians=None):
    n = len(bands)
    jaccard = np.ones((n, n))
    for i in range(n):
        for j in range(n):
            lo = max(bands[i][0], bands[j][0])
            hi = min(bands[i][1], bands[j][1])
            overlap = max(0, hi - lo)
            union = max(bands[i][1], bands[j][1]) - min(bands[i][0], bands[j][0])
            jaccard[i, j] = overlap / union if union > 0 else 0.0
    correlations = np.ones((n, n))
    upper = np.triu_indices(ktr.shape[1], 1)
    centered = []
    for b in range(n):
        matrix = ktr[b]
        row = matrix.mean(axis=1, keepdims=True)
        col = matrix.mean(axis=0, keepdims=True)
        centered.append((matrix - row - col + matrix.mean())[upper])
    for i in range(n):
        for j in range(n):
            if i == j:
                correlations[i, j] = 1.0
            else:
                a = centered[i] - centered[i].mean()
                b = centered[j] - centered[j].mean()
                denom = np.linalg.norm(a) * np.linalg.norm(b)
                correlations[i, j] = float(a @ b / denom) if denom > 0 else 0.0
    return {
        "bands": [list(x) for x in bands],
        "jaccard": jaccard.tolist(),
        "kernel_correlation": correlations.tolist(),
        "median_squared_distance": medians,
    }


def main(seed):
    assert seed == 42
    start = time.perf_counter()
    split = np.load(VALIDATION)
    train = split["train"].astype(int)
    validation = split["validation"].astype(int)
    y_t = labels("T")
    y_e = labels("E")
    np.testing.assert_array_equal(y_t[validation], split["labels"])
    checkpoint = torch.load(
        OLD / "T_shared_weights.pt", map_location="cpu", weights_only=False
    )
    references = checkpoint["train_reference"].numpy()

    raw_t_blocks = signals("T")
    raw_e_blocks = signals("E")
    aligned_t_blocks = aligned_signals("T", references)
    aligned_e_blocks = aligned_signals("E", references)
    raw_t = extract(raw_t_blocks, BANDS)
    raw_e = extract(raw_e_blocks, BANDS)
    aligned_t = extract(aligned_t_blocks, BANDS)
    aligned_e = extract(aligned_e_blocks, BANDS)
    disjoint_t = extract(raw_t_blocks, DISJOINT)
    disjoint_e = extract(raw_e_blocks, DISJOINT)

    # Verify exact reproduction of the frozen unaligned seven-band branch.
    saved_t = np.load(RESULTS / "band_readout/T.npz")["kernel_bank_whole"]
    saved_e = np.load(RESULTS / "band_readout/E.npz")["kernel_bank_whole"]

    results = {
        "seed": seed,
        "scope": "T training/validation selection; E is historical development, not independent test",
        "data": {
            "train": len(train),
            "validation": len(validation),
            "T": len(y_t),
            "E": len(y_e),
            "bands": BANDS,
            "disjoint_bands": DISJOINT,
            "segment_points": [124, 562],
        },
        "methods": {},
        "branch_integration": {},
        "band_redundancy": {},
        "verification": {},
    }
    predictions_t = {}
    predictions_e = {}

    def add_concat(name, x_t, x_e):
        out = fit_concat_kernel(name, x_t, x_e, train, validation, y_t, y_e)
        predictions_t[name] = out["T_validation"]
        predictions_e[name] = out["E"]
        results["methods"][name] = {
            "kind": "concatenated Gaussian kernel",
            "choice": out["choice"],
            "grid": out["grid"],
        }

    x_raw_t = concat_whole(raw_t)
    x_raw_e = concat_whole(raw_e)
    add_concat("raw_concat", x_raw_t, x_raw_e)
    np.testing.assert_allclose(predictions_t["raw_concat"], saved_t, atol=2e-5)
    np.testing.assert_allclose(predictions_e["raw_concat"], saved_e, atol=2e-5)
    results["verification"]["raw_concat_T_max_diff"] = float(
        np.max(np.abs(predictions_t["raw_concat"] - saved_t))
    )
    results["verification"]["raw_concat_E_max_diff"] = float(
        np.max(np.abs(predictions_e["raw_concat"] - saved_e))
    )

    add_concat("aligned_concat", concat_whole(aligned_t), concat_whole(aligned_e))
    add_concat("disjoint5_concat", concat_whole(disjoint_t), concat_whole(disjoint_e))

    mu = x_raw_t[train].mean(0)
    sd = x_raw_t[train].std(0) + 1e-6
    add_concat("raw_concat_std", (x_raw_t - mu) / sd, (x_raw_e - mu) / sd)
    blocks_t, blocks_e = [], []
    for b in range(len(BANDS)):
        start_col = b * 253
        block_t = x_raw_t[:, start_col:start_col + 253]
        block_e = x_raw_e[:, start_col:start_col + 253]
        rms = float(np.sqrt(np.mean(block_t[train] ** 2)) + 1e-8)
        blocks_t.append(block_t / rms)
        blocks_e.append(block_e / rms)
    add_concat(
        "raw_concat_blocknorm",
        np.concatenate(blocks_t, axis=1),
        np.concatenate(blocks_e, axis=1),
    )

    # Separate per-band Gaussian kernels: equal weights and T-validation selected weights.
    band_raw_t = [raw_t[b, :, 0, :] for b in range(len(BANDS))]
    band_raw_e = [raw_e[b, :, 0, :] for b in range(len(BANDS))]
    mk = fit_multikernel(
        "multikernel", band_raw_t, band_raw_e, train, validation, y_t, y_e
    )
    predictions_t["multikernel_equal"] = mk["T_validation"]
    predictions_e["multikernel_equal"] = mk["E"]
    predictions_t["multikernel_selected"] = mk["selected_T_validation"]
    predictions_e["multikernel_selected"] = mk["selected_E"]
    results["methods"]["multikernel_equal"] = {
        "kind": "equal-weight seven-band kernel mixture",
        "choice": mk["equal_choice"],
        "grid": mk["grid"],
    }
    results["methods"]["multikernel_selected"] = {
        "kind": "T-validation constrained simplex kernel mixture",
        "choice": mk["selected"],
        "gamma": mk["selected"]["gamma"],
        "reg": mk["selected"]["reg"],
    }
    results["band_redundancy"] = band_redundancy(
        BANDS, mk["kernel_matrices"][0], mk["medians"]
    )

    # Aligned multikernel equal-weight control.
    aligned_bands_t = [aligned_t[b, :, 0, :] for b in range(len(BANDS))]
    aligned_bands_e = [aligned_e[b, :, 0, :] for b in range(len(BANDS))]
    aligned_mk = fit_multikernel(
        "aligned_multikernel", aligned_bands_t, aligned_bands_e,
        train, validation, y_t, y_e,
    )
    predictions_t["aligned_multikernel_equal"] = aligned_mk["T_validation"]
    predictions_e["aligned_multikernel_equal"] = aligned_mk["E"]
    results["methods"]["aligned_multikernel_equal"] = {
        "kind": "EA-aligned seven-band equal-weight kernel mixture",
        "choice": aligned_mk["equal_choice"],
        "grid": aligned_mk["grid"],
    }

    branch = np.load(BRANCH / "predictions.npz")
    whole_t = branch["T_branch_whole"].astype(float)
    whole_e = branch["E_branch_whole"].astype(float)
    window_t = branch["T_branch_window"].astype(float)
    window_e = branch["E_branch_window"].astype(float)
    original_t = branch["T_full_original"].astype(float)
    original_e = branch["E_full_original"].astype(float)
    people_val = validation // 288
    people_e = np.arange(len(y_e)) // 288

    for name in list(predictions_t):
        p_t = predictions_t[name]
        p_e = predictions_e[name]
        t_metrics = summarize(y_t[validation], p_t, people_val)
        e_metrics = summarize(y_e, p_e, people_e)
        t_metrics["vs_raw_branch"] = delta(
            y_t[validation], people_val, predictions_t["raw_concat"], p_t
        )
        e_metrics["vs_raw_branch"] = delta(
            y_e, people_e, predictions_e["raw_concat"], p_e
        )
        whole_correct = whole_e.argmax(1) == y_e
        frequency_correct = p_e.argmax(1) == y_e
        results["methods"][name].update(
            {
                "T_validation": t_metrics,
                "E": e_metrics,
                "overlap_E_with_whole": {
                    "both_correct": int((whole_correct & frequency_correct).sum()),
                    "frequency_only": int((frequency_correct & ~whole_correct).sum()),
                    "whole_only": int((~frequency_correct & whole_correct).sum()),
                    "union_correct": int((whole_correct | frequency_correct).sum()),
                },
            }
        )
        fixed_t = 0.15 * whole_t + 0.60 * window_t + 0.25 * p_t
        fixed_e = 0.15 * whole_e + 0.60 * window_e + 0.25 * p_e
        weights, selection_key, search = choose_weights(
            [whole_t, window_t, p_t], y_t[validation]
        )
        refit_t = combine([whole_t, window_t, p_t], weights)
        refit_e = combine([whole_e, window_e, p_e], weights)
        results["branch_integration"][name] = {
            "fix_weights": [0.15, 0.60, 0.25],
            "T_fixed": summarize(y_t[validation], fixed_t, people_val),
            "E_fixed": summarize(y_e, fixed_e, people_e),
            "T_fixed_vs_original": delta(y_t[validation], people_val, original_t, fixed_t),
            "E_fixed_vs_original": delta(y_e, people_e, original_e, fixed_e),
            "refit_weights": [float(x) for x in weights],
            "T_refit": summarize(y_t[validation], refit_t, people_val),
            "E_refit": summarize(y_e, refit_e, people_e),
            "T_refit_vs_original": delta(y_t[validation], people_val, original_t, refit_t),
            "E_refit_vs_original": delta(y_e, people_e, original_e, refit_e),
            "selection": search,
        }
        predictions_t[f"full_fixed__{name}"] = fixed_t
        predictions_e[f"full_fixed__{name}"] = fixed_e
        predictions_t[f"full_refit__{name}"] = refit_t
        predictions_e[f"full_refit__{name}"] = refit_e
        print(
            f"{name:26s} T {t_metrics['correct']:3d} E {e_metrics['correct']:4d} "
            f"full_fixed {100*results['branch_integration'][name]['E_fixed']['accuracy']:.2f} "
            f"full_refit {100*results['branch_integration'][name]['E_refit']['accuracy']:.2f}",
            flush=True,
        )

    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "results.json").open("x", encoding="utf-8") as stream:
        json.dump(results, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    arrays = {}
    for name, p in predictions_t.items():
        arrays[f"T__{name}"] = p
    for name, p in predictions_e.items():
        arrays[f"E__{name}"] = p
    arrays["T_label"] = y_t[validation]
    arrays["E_label"] = y_e
    arrays["T_subject"] = people_val
    arrays["E_subject"] = people_e
    np.savez_compressed(OUT / "predictions.npz", **arrays)
    print("elapsed", round(time.perf_counter() - start, 2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", required=True, type=int, choices=[42])
    main(parser.parse_args().seed)
