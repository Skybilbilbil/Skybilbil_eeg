"""Explore a shared head and personal residual heads in one frozen MAtt feature space."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import softmax
import torch
from torch.nn.functional import cross_entropy
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

from exp_band_readout import OUT as BAND
from exp_matched_adaptation import logfit, OUT as MATCHED


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "MAtt_baseline/results/v100_same_feature_head"
CACHE = ROOT / "MAtt_baseline/results/v100_shared_features"
PEOPLE = np.repeat(np.arange(9), 288)
SHRINKAGES = ("auto", 0.1, 0.3, 0.5, 0.8)
TEMPLATE_LAMBDAS = (0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 10.0)
LOWRANK_LAMBDAS = (0.001, 0.003, 0.01, 0.03, 0.1, 1.0)


def nll(y, probability):
    return float(-np.log(probability[np.arange(len(y)), y].clip(1e-15)).mean())


def summarize(y, probability, people, base=None):
    match = probability.argmax(axis=1) == y
    row = {
        "correct": int(match.sum()),
        "accuracy": float(match.mean()),
        "nll": nll(y, probability),
        "by_subject_accuracy": [float(match[people == s].mean()) for s in range(9)],
        "by_class_accuracy": [float(match[y == c].mean()) for c in range(4)],
    }
    if base is not None:
        old = base.argmax(axis=1) == y
        row.update({
            "corrected": int((match & ~old).sum()),
            "new_errors": int((~match & old).sum()),
            "net": int((match & ~old).sum() - (~match & old).sum()),
            "net_by_subject": [
                int((match & ~old)[people == s].sum() - (~match & old)[people == s].sum())
                for s in range(9)
            ],
            "net_by_class": [
                int((match & ~old)[y == c].sum() - (~match & old)[y == c].sum())
                for c in range(4)
            ],
        })
    return row


def centered_lda(clf, x):
    raw = x @ clf.coef_.T + clf.intercept_
    return raw - raw.mean(axis=1, keepdims=True)


def calibrate_temperature(z_val, y_val):
    def objective(a):
        return nll(y_val, softmax(np.exp(a) * z_val, axis=1))
    result = minimize_scalar(objective, bounds=(-5, 5), method="bounded")
    assert result.success
    return float(np.exp(result.x))


def fit_shared_head(x_t, x_e, y_t, train, validation):
    candidates = []
    best = None
    for shrinkage in SHRINKAGES:
        clf = LinearDiscriminantAnalysis(solver="lsqr", shrinkage=shrinkage).fit(
            x_t[train], y_t[train])
        p_val = softmax(centered_lda(clf, x_t[validation]), axis=1)
        row = {
            "shrinkage": shrinkage,
            "T_validation_accuracy": float((p_val.argmax(1) == y_t[validation]).mean()),
            "T_validation_nll": nll(y_t[validation], p_val),
        }
        candidates.append(row)
        key = (-row["T_validation_accuracy"], row["T_validation_nll"])
        if best is None or key < best[0]:
            best = (key, clf, shrinkage)
    clf = best[1]
    z_t_raw = centered_lda(clf, x_t)
    z_e_raw = centered_lda(clf, x_e)
    temperature = calibrate_temperature(z_t_raw[validation], y_t[validation])
    return {
        "selected_shrinkage": best[2],
        "temperature": temperature,
        "grid": candidates,
        "z_t": temperature * z_t_raw,
        "z_e": temperature * z_e_raw,
    }


def personal_projection_sets(x_t, x_e, y, train):
    """Fit template directions on T training rows and project both T and E trials."""
    dim = x_t.shape[1]
    deltas = np.zeros((9, 4, dim))
    for s in range(9):
        rows = train[PEOPLE[train] == s]
        means = np.stack([x_t[rows[y[rows] == c]].mean(axis=0) for c in range(4)])
        deltas[s] = means - means.mean(axis=0)
    group = (deltas.sum(axis=0)[None] - deltas) / 8
    offsets = deltas - group
    output = {}
    for name, templates in (("delta", deltas), ("u", offsets)):
        projections_t = np.zeros((len(x_t), 4))
        projections_e = np.zeros((len(x_e), 4))
        for s in range(9):
            subject_rows = np.flatnonzero(PEOPLE == s)
            train_rows = train[PEOPLE[train] == s]
            template = templates[s]
            directions = template / np.sqrt(np.mean(np.sum(template ** 2, axis=-1)))
            center = x_t[train_rows].mean(axis=0)
            raw_t = (x_t[subject_rows] - center) @ directions.T
            raw_e = (x_e[subject_rows] - center) @ directions.T
            scale = np.sqrt(np.mean(
                ((x_t[train_rows] - center) @ directions.T) ** 2))
            projections_t[subject_rows] = raw_t / scale
            projections_e[subject_rows] = raw_e / scale
        output[name] = (projections_t, projections_e)
    return output


def predict_template_head(z, projections, parameters, rows):
    out = z[rows].copy()
    for s in range(9):
        mask = PEOPLE[rows] == s
        matrix, intercept = parameters[s]
        out[mask] += projections[rows[mask]] @ matrix.T + intercept
    return softmax(out, axis=1)


def fit_template_residual(z, p, y, regularization):
    def objective(theta):
        matrix = theta[:16].reshape(4, 4)
        intercept = theta[16:]
        logits = z + p @ matrix.T + intercept
        shifted = logits - logits.max(axis=1, keepdims=True)
        logp = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
        loss = -logp[np.arange(len(y)), y].mean()
        loss += regularization * (np.sum(matrix ** 2) + np.sum(intercept ** 2))
        residual = softmax(logits, axis=1)
        residual[np.arange(len(y)), y] -= 1.0
        residual /= len(y)
        gradient = residual.T @ p + 2 * regularization * matrix
        return loss, np.r_[gradient.ravel(), residual.sum(axis=0) + 2 * regularization * intercept]

    result = minimize(objective, np.zeros(20), jac=True, method="L-BFGS-B",
                      options={"maxiter": 200})
    assert result.success
    return result.x[:16].reshape(4, 4), result.x[16:]


def fit_template_heads(z_t, p_t, z_e, p_e, y_t, y_e, train, validation):
    grid = {}
    stored = {}
    for regularization in TEMPLATE_LAMBDAS:
        parameters = []
        for s in range(9):
            rows = train[PEOPLE[train] == s]
            parameters.append(fit_template_residual(
                z_t[rows], p_t[rows], y_t[rows], regularization))
        prob_val = predict_template_head(z_t, p_t, parameters, validation)
        prob_e = predict_template_head(z_e, p_e, parameters, np.arange(2592))
        grid[regularization] = {
            "T_validation": summarize(y_t[validation], prob_val, validation // 288),
            "E": summarize(y_e, prob_e, PEOPLE),
        }
        stored[regularization] = (parameters, prob_val, prob_e)
    selected = min(TEMPLATE_LAMBDAS,
                   key=lambda lam: grid[lam]["T_validation"]["nll"])
    _, prob_val, prob_e = stored[selected]
    return grid, selected, prob_val, prob_e


def fit_lowrank(x_t, z_t, y_t, regularization, seed, train, validation):
    states = []
    for s in range(9):
        use = train[PEOPLE[train] == s]
        torch.manual_seed(seed + s)
        factor_x = torch.randn(x_t.shape[1], 4, dtype=torch.float64) * 0.01
        factor_x.requires_grad_(True)
        factor_y = torch.zeros(4, 4, dtype=torch.float64, requires_grad=True)
        intercept = torch.zeros(4, dtype=torch.float64, requires_grad=True)
        x_use = torch.as_tensor(x_t[use], dtype=torch.float64)
        z_use = torch.as_tensor(z_t[use], dtype=torch.float64)
        y_use = torch.as_tensor(y_t[use], dtype=torch.long)
        optimizer = torch.optim.LBFGS(
            [factor_x, factor_y, intercept], lr=0.5, max_iter=60,
            line_search_fn="strong_wolfe",
        )

        def closure():
            optimizer.zero_grad()
            residual = (x_use @ factor_x) @ factor_y.T + intercept
            loss = cross_entropy(z_use + residual, y_use)
            loss += regularization * (
                factor_x.square().sum() + factor_y.square().sum() + intercept.square().sum()
            )
            loss.backward()
            return loss

        optimizer.step(closure)
        states.append((
            factor_x.detach().numpy(),
            factor_y.detach().numpy(),
            intercept.detach().numpy(),
        ))

    def predict(x, z, rows):
        out = z[rows].copy()
        for s in range(9):
            mask = PEOPLE[rows] == s
            factor_x, factor_y, intercept = states[s]
            out[mask] += (x[rows[mask]] @ factor_x) @ factor_y.T + intercept
        return softmax(out, axis=1)

    p_val = predict(x_t, z_t, validation)
    return p_val, predict


def main(seed):
    assert seed == 42
    torch.set_num_threads(4)
    t = np.load(CACHE / "features_T.npz")
    e = np.load(CACHE / "features_E.npz")
    train, validation = t["train"].astype(int), t["validation"].astype(int)
    y_t, y_e = t["labels"].astype(int), e["labels"].astype(int)
    y_val = y_t[validation]
    people_val = validation // 288
    people_e = np.arange(2592) // 288
    np.testing.assert_array_equal(np.load(MATCHED / "T.npz")["index"], validation)

    results = {
        "seed": seed,
        "scope": "Frozen v93 final tangent features. Shrinkage, temperature and personal-head "
                 "regularization are selected on T validation only; E is historical development data.",
        "reference": {},
        "feature_spaces": {},
    }
    for name, prob_val, prob_e in (
        ("MAtt d12 member", t["d12_prob"][validation].astype(float), e["d12_prob"].astype(float)),
        ("MAtt d18 member", t["d18_prob"][validation].astype(float), e["d18_prob"].astype(float)),
        ("three-branch shared", np.load(MATCHED / "T.npz")["shared"],
         np.load(MATCHED / "E.npz")["shared"]),
        ("three-branch plus external", np.load(MATCHED / "T.npz")["personal"],
         np.load(MATCHED / "E.npz")["personal"]),
    ):
        results["reference"][name] = {
            "T_validation": summarize(y_val, prob_val, people_val),
            "E": summarize(y_e, prob_e, people_e),
        }

    # Existing external personal columns (same validation row order).
    stage_t = np.load(ROOT / "MAtt_baseline/results/stage_transfer/T.npz")
    stage_e = np.load(ROOT / "MAtt_baseline/results/stage_transfer/E.npz")
    band_t = np.load(BAND / "T.npz")
    band_e = np.load(BAND / "E.npz")
    q_val_ext = stage_t["e2r_own"]
    q_e_ext = stage_e["e2r_own"]
    bank_val_ext = np.stack([np.log(band_t[f"own_{i}"].clip(1e-12)) for i in range(7)], axis=-1)
    bank_e_ext = np.stack([np.log(band_e[f"own_{i}"].clip(1e-12)) for i in range(7)], axis=-1)

    spaces = {
        "d12 tangent (312)": (
            t["d12_tangent"].astype(float), e["d12_tangent"].astype(float)),
        "d12+d18 tangent concat (996)": (
            np.concatenate([t["d12_tangent"], t["d18_tangent"]], axis=1).astype(float),
            np.concatenate([e["d12_tangent"], e["d18_tangent"]], axis=1).astype(float),
        ),
    }
    predictions = {}
    for space_name, (x_t, x_e) in spaces.items():
        # Use the frozen MAtt geometric features as produced; the existing personal
        # direction calibration likewise uses the feature scale without extra standardization.
        head = fit_shared_head(x_t, x_e, y_t, train, validation)
        z_t, z_e = head["z_t"], head["z_e"]
        p_shared_val = softmax(z_t[validation], axis=1)
        p_shared_e = softmax(z_e, axis=1)
        row = {
            "shared_head": {
                "selected_shrinkage": head["selected_shrinkage"],
                "temperature": head["temperature"],
                "grid": head["grid"],
                "T_validation": summarize(y_val, p_shared_val, people_val),
                "E": summarize(y_e, p_shared_e, people_e),
            },
        }
        predictions[f"{space_name}__shared"] = p_shared_e

        cols_val = np.concatenate([
            np.log(p_shared_val.clip(1e-12))[..., None], q_val_ext[..., None], bank_val_ext
        ], axis=-1)
        cols_e = np.concatenate([
            np.log(p_shared_e.clip(1e-12))[..., None], q_e_ext[..., None], bank_e_ext
        ], axis=-1)
        weights = logfit(cols_val, y_val)
        p_ext_val = softmax(cols_val @ weights, axis=1)
        p_ext_e = softmax(cols_e @ weights, axis=1)
        row["shared_plus_external"] = {
            "weights": [float(x) for x in weights],
            "T_validation": summarize(y_val, p_ext_val, people_val, p_shared_val),
            "E": summarize(y_e, p_ext_e, people_e, p_shared_e),
        }
        predictions[f"{space_name}__external"] = p_ext_e

        projections = personal_projection_sets(x_t, x_e, y_t, train)
        for kind in ("delta", "u"):
            p_t, p_e = projections[kind]
            grid, selected, prob_val, prob_e = fit_template_heads(
                z_t, p_t, z_e, p_e, y_t, y_e, train, validation)
            # Keep selected row (with base comparison) and compact grid (T/E accuracy/NLL).
            compact_grid = {
                str(lam): {
                    "T_validation": {
                        "correct": grid[lam]["T_validation"]["correct"],
                        "nll": grid[lam]["T_validation"]["nll"],
                    },
                    "E": {
                        "correct": grid[lam]["E"]["correct"],
                        "nll": grid[lam]["E"]["nll"],
                    },
                } for lam in TEMPLATE_LAMBDAS
            }
            row[f"template_{kind}_head"] = {
                "selected_lambda": selected,
                "grid": compact_grid,
                "T_validation": summarize(y_val, prob_val, people_val, p_shared_val),
                "E": summarize(y_e, prob_e, people_e, p_shared_e),
            }
            predictions[f"{space_name}__template_{kind}"] = prob_e

        if space_name.startswith("d12+d18"):
            lowrank_grid = {}
            best = None
            for regularization in LOWRANK_LAMBDAS:
                p_val, predict = fit_lowrank(
                    x_t, z_t, y_t, regularization, seed, train, validation)
                p_e = predict(x_e, z_e, np.arange(2592))
                lowrank_grid[regularization] = {
                    "T_validation": summarize(y_val, p_val, people_val, p_shared_val),
                    "E": summarize(y_e, p_e, people_e, p_shared_e),
                }
                if best is None or (
                    lowrank_grid[regularization]["T_validation"]["nll"]
                    < lowrank_grid[best]["T_validation"]["nll"]
                ):
                    best = regularization
                    best_e = p_e
            row["lowrank_r4"] = {
                "selected_lambda": best,
                "grid": {
                    str(lam): {
                        "T_validation": {
                            "correct": lowrank_grid[lam]["T_validation"]["correct"],
                            "nll": lowrank_grid[lam]["T_validation"]["nll"],
                        },
                        "E": {
                            "correct": lowrank_grid[lam]["E"]["correct"],
                            "nll": lowrank_grid[lam]["E"]["nll"],
                        },
                    } for lam in LOWRANK_LAMBDAS
                },
                "T_validation": lowrank_grid[best]["T_validation"],
                "E": lowrank_grid[best]["E"],
            }
            predictions[f"{space_name}__lowrank_r4"] = best_e

        results["feature_spaces"][space_name] = row
        print(
            space_name,
            "shared", row["shared_head"]["E"]["correct"],
            "ext", row["shared_plus_external"]["E"]["correct"],
            "delta", row["template_delta_head"]["E"]["correct"],
            "u", row["template_u_head"]["E"]["correct"],
            "lowrank", row.get("lowrank_r4", {}).get("E", {}).get("correct", "n/a"),
            flush=True,
        )

    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "results.json").open("x", encoding="utf-8") as stream:
        json.dump(results, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    np.savez_compressed(OUT / "predictions.npz", **predictions)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", required=True, type=int, choices=[42])
    main(parser.parse_args().seed)
