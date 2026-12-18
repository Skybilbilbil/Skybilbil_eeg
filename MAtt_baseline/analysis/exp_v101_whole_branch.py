"""v101: compare whole-epoch shared readouts and their gain in the three-branch model."""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from scipy.io import loadmat
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA

from exp_band_readout import loss, scale, shared_fit, sqdist
from exp_direct_stage_fusion import labels
from exp_mixopt_d12 import DATA, SUBJ, apply_ea_to_numpy
from exp_riemann_distance_comparison import karcher_mean, spd_power, tangent_at, vectorize
from exp_v100_branch_ablation import choose_weights, combine, delta, summarize
from reproduce_shared_fusion import bp, classic_features, cov_tn, logvec


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "MAtt_baseline/results"
OUT = RESULTS / "v101_whole_branch"
OLD = RESULTS / "shared_training_day"
STAGE = RESULTS / "stage_transfer"
BRANCH = RESULTS / "v100_branch_ablation"
VALIDATION = OLD / "T_validation.npz"
ORIGINAL_WEIGHTS = np.array([0.15, 0.60, 0.25])


def load_whole(day, references):
    key = "x_train" if day == "T" else "x_test"
    ykey = "y_train" if day == "T" else "y_test"
    aligned, labels_list = [], []
    for s, person in enumerate(SUBJ):
        path = DATA / f"BCIC_{person}_{day}.mat"
        raw = loadmat(path, variable_names=[key, ykey])
        x = raw[key].astype(np.float64)
        aligned.append(apply_ea_to_numpy(x, references[s]).astype(np.float32))
        labels_list.append(raw[ykey].ravel().astype(np.int64))
    x = np.concatenate(aligned)
    cov = cov_tn(bp(x)[:, :, 124:562]).astype(np.float64)
    return x, cov, np.concatenate(labels_list)


def fit_temperature(scores, y):
    objective = lambda a: -np.log(
        softmax(np.exp(a) * scores, axis=1)[np.arange(len(y)), y].clip(1e-15)
    ).mean()
    result = minimize_scalar(objective, bounds=(-15, 15), method="bounded")
    assert result.success
    return float(np.exp(result.x))


def probability_from_scores(scores, temperature):
    return softmax(temperature * scores, axis=1)


def nearest_center_scores(x_train, y_train, x_held):
    centers = np.stack([x_train[y_train == c].mean(axis=0) for c in range(4)])
    return -((x_held[:, None, :] - centers[None]) ** 2).mean(axis=-1)


def airm_squared_distances(cov, centers):
    inverse_root = spd_power(cov, -0.5)
    distances = np.empty((len(cov), 4))
    for c in range(4):
        whitened = inverse_root @ centers[c][None] @ inverse_root
        values = np.linalg.eigvalsh(whitened)
        distances[:, c] = (np.log(np.clip(values, 1e-12, None)) ** 2).sum(axis=-1)
    return distances


class LearnableSPDProjection(torch.nn.Module):
    """Shared congruence W=L L^T; W and the linear head are trained on T only."""

    def __init__(self, dimension=22):
        super().__init__()
        self.dimension = dimension
        self.raw = torch.nn.Parameter(torch.zeros(dimension, dimension))
        self.diag = torch.nn.Parameter(torch.zeros(dimension))
        self.head = torch.nn.Linear(dimension * (dimension + 1) // 2, 4)
        iu = torch.triu_indices(dimension, dimension)
        weight = torch.where(
            iu[0] == iu[1],
            torch.ones(1),
            torch.full((1,), math.sqrt(2.0)),
        )
        self.register_buffer("iu", iu)
        self.register_buffer("weight", weight)
        self.register_buffer("eye", torch.eye(dimension))

    def matrix(self):
        lower = torch.tril(self.raw, -1) + torch.diag(torch.exp(self.diag))
        return lower @ lower.T + 1e-4 * self.eye

    def features(self, covariance):
        w = self.matrix()
        projected = w @ covariance @ w.T
        projected = 0.5 * (projected + projected.transpose(-1, -2))
        projected = 22 * projected / torch.diagonal(
            projected, dim1=-2, dim2=-1
        ).sum(-1)[:, None, None]
        values, vectors = torch.linalg.eigh(projected)
        values = values.clamp_min(1e-8)
        logged = (vectors * values.log()[:, None, :]) @ vectors.transpose(-1, -2)
        return logged[:, self.iu[0], self.iu[1]] * self.weight

    def forward(self, covariance):
        return self.head(self.features(covariance))


def train_spd_projection(cov_train, y_train, cov_val, y_val, seed=42):
    devices = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(4)
    cov_train_t = torch.as_tensor(cov_train, dtype=torch.float32, device=devices)
    y_train_t = torch.as_tensor(y_train, dtype=torch.long, device=devices)
    cov_val_t = torch.as_tensor(cov_val, dtype=torch.float32, device=devices)
    y_val_t = torch.as_tensor(y_val, dtype=torch.long, device=devices)
    grid = {}
    best = None
    for weight_decay in (1e-4, 1e-3, 1e-2, 1e-1):
        torch.manual_seed(seed)
        model = LearnableSPDProjection().to(devices)
        optimizer = torch.optim.Adam(model.parameters(), lr=5e-3)
        best_row = None
        for epoch in range(1, 81):
            model.train()
            order = torch.randperm(len(cov_train_t), device=devices)
            for start in range(0, len(order), 256):
                rows = order[start:start + 256]
                logits = model(cov_train_t[rows])
                loss_value = torch.nn.functional.cross_entropy(
                    logits, y_train_t[rows]
                )
                penalty = weight_decay * (
                    model.raw.square().sum() + model.diag.square().sum()
                )
                optimizer.zero_grad()
                (loss_value + penalty).backward()
                optimizer.step()
            if epoch % 2 == 0:
                model.eval()
                with torch.inference_mode():
                    val_logits = model(cov_val_t)
                    val_nll = float(
                        torch.nn.functional.cross_entropy(val_logits, y_val_t)
                    )
                    val_correct = int((val_logits.argmax(1) == y_val_t).sum())
                if best_row is None or val_nll < best_row["T_validation_nll"]:
                    best_row = {
                        "weight_decay": weight_decay,
                        "epoch": epoch,
                        "T_validation_nll": val_nll,
                        "T_validation_correct": val_correct,
                        "state": {
                            k: v.detach().cpu().clone()
                            for k, v in model.state_dict().items()
                        },
                    }
        grid[str(weight_decay)] = {
            k: v for k, v in best_row.items() if k != "state"
        }
        if best is None or best_row["T_validation_nll"] < best["T_validation_nll"]:
            best = best_row
    return best, grid


def spd_features(model, covariance):
    with torch.inference_mode():
        tensor = torch.as_tensor(covariance, dtype=torch.float32)
        device = next(model.parameters()).device
        return model.features(tensor.to(device)).cpu().numpy().astype(float)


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
    bundle = checkpoint["bundle"]
    mean = np.asarray(bundle["mean"])
    scale_value = np.asarray(bundle["scale"])
    coef = np.asarray(bundle["coef"])
    intercept = np.asarray(bundle["intercept"])
    x_t, cov_t, y_t_check = load_whole("T", references)
    x_e, cov_e, y_e_check = load_whole("E", references)
    np.testing.assert_array_equal(y_t, y_t_check)
    np.testing.assert_array_equal(y_e, y_e_check)
    log_t = logvec(cov_t)
    log_e = logvec(cov_e)
    np.testing.assert_allclose(
        log_t, classic_features(x_t), atol=1e-8, rtol=1e-8
    )
    p_lda_t = softmax(((log_t - mean) / scale_value) @ coef.T + intercept, axis=1)
    p_lda_e = softmax(((log_e - mean) / scale_value) @ coef.T + intercept, axis=1)
    stage_t = np.load(STAGE / "T.npz")
    stage_e = np.load(STAGE / "E.npz")
    np.testing.assert_allclose(p_lda_t[validation], stage_t["classic"], atol=2e-5)
    np.testing.assert_allclose(p_lda_e, stage_e["classic"], atol=2e-5)

    branch = np.load(BRANCH / "predictions.npz")
    window_t = branch["T_branch_window"].astype(float)
    window_e = branch["E_branch_window"].astype(float)
    frequency_t = branch["T_branch_frequency"].astype(float)
    frequency_e = branch["E_branch_frequency"].astype(float)
    original_t = branch["T_full_original"].astype(float)
    original_e = branch["E_full_original"].astype(float)
    np.testing.assert_allclose(
        0.15 * p_lda_t[validation]
        + 0.60 * window_t
        + 0.25 * frequency_t,
        original_t,
        atol=1e-10,
    )
    np.testing.assert_allclose(
        0.15 * p_lda_e + 0.60 * window_e + 0.25 * frequency_e,
        original_e,
        atol=1e-10,
    )

    predictions_t = {"whole_lda": p_lda_t[validation]}
    predictions_e = {"whole_lda": p_lda_e}
    method_info = {
        "whole_lda": "Existing 22-channel trace-normalized log-covariance shrinkage LDA",
    }

    # 1) LE nearest class center (raw LE coordinates).
    score_val = nearest_center_scores(log_t[train], y_t[train], log_t[validation])
    score_e = nearest_center_scores(log_t[train], y_t[train], log_e)
    temp = fit_temperature(score_val, y_t[validation])
    predictions_t["whole_le_nc"] = probability_from_scores(score_val, temp)
    predictions_e["whole_le_nc"] = probability_from_scores(score_e, temp)
    method_info["whole_le_nc"] = f"LE nearest class center (raw log coordinates), T temperature {temp:.3g}"

    # 1b) Standardized LE nearest class center as a control.
    mu = log_t[train].mean(0)
    sd = log_t[train].std(0) + 1e-6
    z_t = (log_t - mu) / sd
    z_e = (log_e - mu) / sd
    score_val = nearest_center_scores(z_t[train], y_t[train], z_t[validation])
    score_e = nearest_center_scores(z_t[train], y_t[train], z_e)
    temp = fit_temperature(score_val, y_t[validation])
    predictions_t["whole_le_nc_std"] = probability_from_scores(score_val, temp)
    predictions_e["whole_le_nc_std"] = probability_from_scores(score_e, temp)
    method_info["whole_le_nc_std"] = (
        f"Standardized LE nearest class center, T temperature {temp:.3g}"
    )

    # 2) AIRM Karcher nearest class center.
    airm_centers = np.stack(
        [karcher_mean(cov_t[train][y_t[train] == c])[0] for c in range(4)]
    )
    score_val = -0.5 * airm_squared_distances(cov_t[validation], airm_centers)
    score_e = -0.5 * airm_squared_distances(cov_e, airm_centers)
    temp = fit_temperature(score_val, y_t[validation])
    predictions_t["whole_airm_nc"] = probability_from_scores(score_val, temp)
    predictions_e["whole_airm_nc"] = probability_from_scores(score_e, temp)
    method_info["whole_airm_nc"] = (
        f"AIRM Karcher class centers, T temperature {temp:.3g}"
    )

    # 3) AIRM tangent at a T-training Karcher reference: nearest center and LDA.
    reference, iterations = karcher_mean(cov_t[train])
    tangent_t = vectorize(tangent_at(reference, cov_t))
    tangent_e = vectorize(tangent_at(reference, cov_e))
    score_val = nearest_center_scores(
        tangent_t[train], y_t[train], tangent_t[validation]
    )
    score_e = nearest_center_scores(tangent_t[train], y_t[train], tangent_e)
    temp = fit_temperature(score_val, y_t[validation])
    predictions_t["whole_airm_tangent_nc"] = probability_from_scores(score_val, temp)
    predictions_e["whole_airm_tangent_nc"] = probability_from_scores(score_e, temp)
    method_info["whole_airm_tangent_nc"] = (
        f"AIRM tangent nearest class center, reference iterations {iterations}, "
        f"T temperature {temp:.3g}"
    )
    mu = tangent_t[train].mean(0)
    sd = tangent_t[train].std(0) + 1e-6
    z_t = (tangent_t - mu) / sd
    z_e = (tangent_e - mu) / sd
    classifier = LDA(solver="lsqr", shrinkage="auto").fit(z_t[train], y_t[train])
    predictions_t["whole_airm_tangent_lda"] = classifier.predict_proba(z_t[validation])
    predictions_e["whole_airm_tangent_lda"] = classifier.predict_proba(z_e)
    method_info["whole_airm_tangent_lda"] = (
        f"AIRM tangent at common T-training Karcher reference ({iterations} iterations), "
        "standardized shrinkage LDA"
    )

    # 4) Gaussian kernel ridge on raw and standardized LE coordinates.
    kernel_grid = {}
    std_log_t = (log_t - mean) / scale_value
    std_log_e = (log_e - mean) / scale_value
    for name, x_t_features, x_e_features in (
        ("whole_log_kernel", log_t, log_e),
        ("whole_log_kernel_std", std_log_t, std_log_e),
    ):
        params, alpha, p_val = shared_fit(x_t_features, train, validation, y_t)
        choice = params["choice"]
        k = np.exp(
            -choice["g"]
            * sqdist(x_e_features, x_t_features[train])
            / params["median"]
        )
        p_e = softmax(choice["s"] * (k @ alpha), axis=1)
        predictions_t[name] = p_val
        predictions_e[name] = p_e
        kernel_grid[name] = {
            "median": params["median"],
            "choice": choice,
            "grid": params["grid"],
        }
        method_info[name] = (
            f"Gaussian kernel ridge on {name.replace('whole_', '')}; "
            f"T-selected g/reg {choice['g']}/{choice['reg']}"
        )

    # 5) Learnable SPD congruence projection followed by a linear head or LDA.
    spd_best, spd_grid = train_spd_projection(
        cov_t[train], y_t[train], cov_t[validation], y_t[validation], seed=seed
    )
    model = LearnableSPDProjection()
    model.load_state_dict(spd_best["state"])
    model.eval()
    with torch.inference_mode():
        p_val = model(torch.as_tensor(cov_t[validation], dtype=torch.float32)).softmax(1).numpy()
        p_e = model(torch.as_tensor(cov_e, dtype=torch.float32)).softmax(1).numpy()
    predictions_t["whole_spd_proj"] = p_val
    predictions_e["whole_spd_proj"] = p_e
    projected_train = spd_features(model, cov_t[train])
    projected_val = spd_features(model, cov_t[validation])
    projected_e = spd_features(model, cov_e)
    lda = LDA(solver="lsqr", shrinkage="auto").fit(projected_train, y_t[train])
    predictions_t["whole_spd_proj_lda"] = lda.predict_proba(projected_val)
    predictions_e["whole_spd_proj_lda"] = lda.predict_proba(projected_e)
    w_matrix = model.matrix().detach().cpu().numpy()
    method_info["whole_spd_proj"] = (
        f"Learnable SPD congruence W (T-selected weight decay {spd_best['weight_decay']}, "
        f"epoch {spd_best['epoch']}) + linear head"
    )
    method_info["whole_spd_proj_lda"] = (
        "Same learned SPD congruence, then T-fitted shrinkage LDA on projected log coordinates"
    )

    people_val = validation // 288
    people_e = np.arange(len(y_e)) // 288
    results = {
        "seed": seed,
        "scope": "T training/validation selection; E is historical development, not independent test",
        "data": {
            "train": len(train),
            "validation": len(validation),
            "T": len(y_t),
            "E": len(y_e),
            "band_hz": [8, 40],
            "segment_points": [124, 562],
            "channels": 22,
        },
        "verification": {
            "whole_lda_T_stage_max_diff": float(
                np.max(np.abs(p_lda_t[validation] - stage_t["classic"]))
            ),
            "whole_lda_E_stage_max_diff": float(
                np.max(np.abs(p_lda_e - stage_e["classic"]))
            ),
            "original_full_reconstruction_max_diff": float(
                max(
                    np.max(np.abs(0.15 * p_lda_t[validation] + 0.60 * window_t + 0.25 * frequency_t - original_t)),
                    np.max(np.abs(0.15 * p_lda_e + 0.60 * window_e + 0.25 * frequency_e - original_e)),
                )
            ),
            "karcher_tangent_iterations": int(iterations),
        },
        "methods": {},
        "branch_integration": {},
        "spd_grid": spd_grid,
        "kernel_grid": kernel_grid,
        "spd_matrix": {
            "min_eigenvalue": float(np.linalg.eigvalsh(w_matrix).min()),
            "max_eigenvalue": float(np.linalg.eigvalsh(w_matrix).max()),
            "frobenius_distance_to_identity": float(np.linalg.norm(w_matrix - np.eye(22))),
        },
    }

    for name in list(predictions_t):
        p_t = predictions_t[name]
        p_e = predictions_e[name]
        t_metrics = summarize(y_t[validation], p_t, people_val)
        e_metrics = summarize(y_e, p_e, people_e)
        e_metrics["vs_whole_lda"] = delta(y_e, people_e, p_lda_e, p_e)
        t_metrics["vs_whole_lda"] = delta(
            y_t[validation], people_val, p_lda_t[validation], p_t
        )
        correct_whole = p_e.argmax(1) == y_e
        correct_window = window_e.argmax(1) == y_e
        results["methods"][name] = {
            "description": method_info[name],
            "T_validation": t_metrics,
            "E": e_metrics,
            "branch_overlap_E_with_window": {
                "both_correct": int((correct_whole & correct_window).sum()),
                "whole_only_correct": int((correct_whole & ~correct_window).sum()),
                "window_only_correct": int((~correct_whole & correct_window).sum()),
                "union_correct": int((correct_whole | correct_window).sum()),
                "jaccard_correct": float(
                    (correct_whole & correct_window).sum()
                    / max((correct_whole | correct_window).sum(), 1)
                ),
                "whole_errors_corrected_by_window": int(
                    (~correct_whole & correct_window).sum()
                ),
                "window_errors_corrected_by_whole": int(
                    (correct_whole & ~correct_window).sum()
                ),
            },
        }
        fixed_t = 0.15 * p_t + 0.60 * window_t + 0.25 * frequency_t
        fixed_e = 0.15 * p_e + 0.60 * window_e + 0.25 * frequency_e
        weights, selection_key, search = choose_weights(
            [p_t, window_t, frequency_t], y_t[validation]
        )
        refit_t = combine([p_t, window_t, frequency_t], weights)
        refit_e = combine([p_e, window_e, frequency_e], weights)
        results["branch_integration"][name] = {
            "fixed_weights": [0.15, 0.60, 0.25],
            "T_fixed": summarize(y_t[validation], fixed_t, people_val),
            "E_fixed": summarize(y_e, fixed_e, people_e),
            "T_fixed_vs_original": delta(
                y_t[validation], people_val, original_t, fixed_t
            ),
            "E_fixed_vs_original": delta(
                y_e, people_e, original_e, fixed_e
            ),
            "refit_weights": [float(x) for x in weights],
            "T_refit": summarize(y_t[validation], refit_t, people_val),
            "E_refit": summarize(y_e, refit_e, people_e),
            "T_refit_vs_original": delta(
                y_t[validation], people_val, original_t, refit_t
            ),
            "E_refit_vs_original": delta(
                y_e, people_e, original_e, refit_e
            ),
            "selection": search,
        }
        predictions_t[f"full_fixed__{name}"] = fixed_t
        predictions_e[f"full_fixed__{name}"] = fixed_e
        predictions_t[f"full_refit__{name}"] = refit_t
        predictions_e[f"full_refit__{name}"] = refit_e
        print(
            f"{name:28s} T {t_metrics['correct']:3d} E {e_metrics['correct']:4d} "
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
