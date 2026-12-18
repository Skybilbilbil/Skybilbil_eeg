"""v101: lightweight unified band-window SPD feature fusion and attention controls."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from scipy.io import loadmat
from scipy.linalg import solve
from scipy.special import softmax
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA

from exp_band_readout import BANDS, features, scale, signals, sqdist
from exp_direct_stage_fusion import labels
from exp_matched_adaptation import logfit
from exp_mixopt_d12 import DATA, SUBJ, apply_ea_to_numpy
from exp_v100_branch_ablation import choose_weights, combine, delta, summarize


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "MAtt_baseline/results"
OUT = RESULTS / "v101_unified_tf"
OLD = RESULTS / "shared_training_day"
STAGE = RESULTS / "stage_transfer"
BAND = RESULTS / "band_readout"
BRANCH = RESULTS / "v100_branch_ablation"
VALIDATION = OLD / "T_validation.npz"


def aligned_signals(day, references):
    key = "x_train" if day == "T" else "x_test"
    out = []
    for s, person in enumerate(SUBJ):
        raw = loadmat(
            DATA / f"BCIC_{person}_{day}.mat", variable_names=[key]
        )[key].astype(np.float64)
        aligned = apply_ea_to_numpy(raw, references[s])
        out.append(aligned[:, :, 124:562].astype(np.float32))
    return out


def token_tensor(blocks):
    bands = np.stack([features(blocks, band) for band in BANDS])
    return bands.transpose(1, 0, 2, 3).reshape(bands.shape[1], 21, 253).astype(np.float64)


def fit_kernel(x_train, y_train, x_val, y_val, x_eval, device="cuda"):
    x_tr = torch.as_tensor(x_train, dtype=torch.float32, device=device)
    x_va = torch.as_tensor(x_val, dtype=torch.float32, device=device)
    x_ev = torch.as_tensor(x_eval, dtype=torch.float32, device=device)
    dtr = (torch.cdist(x_tr, x_tr) ** 2).cpu().numpy().astype(np.float64)
    dva = (torch.cdist(x_va, x_tr) ** 2).cpu().numpy().astype(np.float64)
    dev = (torch.cdist(x_ev, x_tr) ** 2).cpu().numpy().astype(np.float64)
    median = float(np.median(dtr[np.triu_indices(len(x_train), 1)]))
    target = np.eye(4)[y_train] - 0.25
    best = None
    records = []
    for gamma in (0.3, 1.0, 3.0):
        ktr = np.exp(-gamma * dtr / median)
        kva = np.exp(-gamma * dva / median)
        ke = np.exp(-gamma * dev / median)
        for regularization in (0.01, 0.1, 1.0):
            alpha = solve(
                ktr + regularization * np.eye(len(x_train)),
                target,
                assume_a="pos",
            )
            score = kva @ alpha
            temperature = scale(score, y_val)
            p_val = softmax(temperature * score, axis=1)
            nll = float(
                -np.log(
                    p_val[np.arange(len(y_val)), y_val].clip(1e-15)
                ).mean()
            )
            row = {
                "gamma": gamma,
                "reg": regularization,
                "temperature": float(temperature),
                "T_validation_nll": nll,
                "T_validation_correct": int((p_val.argmax(1) == y_val).sum()),
            }
            records.append(row)
            if best is None or nll < best["T_validation_nll"]:
                best = {
                    **row,
                    "T_validation": p_val,
                    "E": softmax(temperature * (ke @ alpha), axis=1),
                    "median": median,
                    "alpha": alpha,
                }
    return best, records


class TokenAttention(torch.nn.Module):
    def __init__(self, hidden=16, dropout=0.1):
        super().__init__()
        self.score = torch.nn.Sequential(
            torch.nn.Linear(253, hidden),
            torch.nn.GELU(),
            torch.nn.Linear(hidden, 1),
        )
        self.bias = torch.nn.Parameter(torch.zeros(21))
        self.drop = torch.nn.Dropout(dropout)
        self.head = torch.nn.Linear(253, 4)

    def forward(self, tokens, return_attention=False):
        logits = self.score(tokens).squeeze(-1) + self.bias
        attention = torch.softmax(logits, dim=1)
        summary = (attention[:, :, None] * tokens).sum(dim=1)
        out = self.head(self.drop(summary))
        if return_attention:
            return out, attention
        return out


def fit_attention(tokens_t, y_t, train, validation, tokens_e, seed=42):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(4)
    mu = tokens_t[train].reshape(-1, 253).mean(0)
    sd = tokens_t[train].reshape(-1, 253).std(0) + 1e-6
    x_t = (tokens_t - mu) / sd
    x_e = (tokens_e - mu) / sd
    x_tr = torch.as_tensor(x_t[train], dtype=torch.float32, device=device)
    y_tr = torch.as_tensor(y_t[train], dtype=torch.long, device=device)
    x_va = torch.as_tensor(x_t[validation], dtype=torch.float32, device=device)
    y_va = torch.as_tensor(y_t[validation], dtype=torch.long, device=device)
    x_ev = torch.as_tensor(x_e, dtype=torch.float32, device=device)
    grid = {}
    best = None
    for weight_decay in (1e-4, 1e-3, 1e-2, 1e-1):
        torch.manual_seed(seed)
        model = TokenAttention().to(device)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=1e-3, weight_decay=weight_decay
        )
        best_row = None
        for epoch in range(1, 81):
            model.train()
            order = torch.randperm(len(x_tr), device=device)
            for start in range(0, len(order), 128):
                rows = order[start:start + 128]
                optimizer.zero_grad()
                loss_value = torch.nn.functional.cross_entropy(
                    model(x_tr[rows]), y_tr[rows]
                )
                loss_value.backward()
                optimizer.step()
            if epoch % 2 == 0:
                model.eval()
                with torch.inference_mode():
                    logits = model(x_va)
                    val_nll = float(
                        torch.nn.functional.cross_entropy(logits, y_va)
                    )
                    val_correct = int((logits.argmax(1) == y_va).sum())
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
    model = TokenAttention().to(device)
    model.load_state_dict(best["state"])
    model.eval()
    with torch.inference_mode():
        val_logits, val_attention = model(x_va, True)
        e_logits, e_attention = model(x_ev, True)
    return {
        "grid": grid,
        "best": {k: v for k, v in best.items() if k != "state"},
        "T_validation": val_logits.softmax(1).cpu().numpy(),
        "E": e_logits.softmax(1).cpu().numpy(),
        "T_attention": val_attention.cpu().numpy(),
        "E_attention": e_attention.cpu().numpy(),
        "standardization": {"mean": mu.tolist(), "std": sd.tolist()},
    }


def attention_summary(attention):
    # Tokens are band-major with 3 time positions per band: whole, window1, window2.
    by_token = attention.mean(0).reshape(7, 3)
    return {
        "by_band_time": by_token.tolist(),
        "by_band": by_token.sum(1).tolist(),
        "by_time": by_token.sum(0).tolist(),
    }


def external_adaptation(p_t, p_e, q_t, q_e, bank_t, bank_e, y_val):
    cols_t = np.concatenate(
        [np.log(p_t.clip(1e-12))[..., None], q_t[..., None], bank_t], axis=-1
    )
    cols_e = np.concatenate(
        [np.log(p_e.clip(1e-12))[..., None], q_e[..., None], bank_e], axis=-1
    )
    weights = logfit(cols_t, y_val)
    return (
        softmax(cols_t @ weights, axis=1),
        softmax(cols_e @ weights, axis=1),
        weights,
    )


def main(seed):
    assert seed == 42
    start = time.perf_counter()
    split = np.load(VALIDATION)
    train = split["train"].astype(int)
    validation = split["validation"].astype(int)
    y_t = labels("T")
    y_e = labels("E")
    y_val = y_t[validation]
    people_val = validation // 288
    people_e = np.arange(2592) // 288
    checkpoint = torch.load(
        OLD / "T_shared_weights.pt", map_location="cpu", weights_only=False
    )
    references = checkpoint["train_reference"].numpy()
    raw_t_blocks = signals("T")
    raw_e_blocks = signals("E")
    aligned_t_blocks = aligned_signals("T", references)
    aligned_e_blocks = aligned_signals("E", references)
    raw_t = token_tensor(raw_t_blocks)
    raw_e = token_tensor(raw_e_blocks)
    aligned_t = token_tensor(aligned_t_blocks)
    aligned_e = token_tensor(aligned_e_blocks)
    print("features ready", round(time.perf_counter() - start, 1), flush=True)

    # External personal columns used throughout v100/v101.
    stage_t = np.load(STAGE / "T.npz")
    stage_e = np.load(STAGE / "E.npz")
    band_t = np.load(BAND / "T.npz")
    band_e = np.load(BAND / "E.npz")
    q_t = stage_t["e2r_own"].astype(float)
    q_e = stage_e["e2r_own"].astype(float)
    bank_t = np.stack(
        [np.log(band_t[f"own_{i}"].clip(1e-12)) for i in range(7)], axis=-1
    ).astype(float)
    bank_e = np.stack(
        [np.log(band_e[f"own_{i}"].clip(1e-12)) for i in range(7)], axis=-1
    ).astype(float)
    branch = np.load(BRANCH / "predictions.npz")
    whole_t = branch["T_branch_whole"].astype(float)
    whole_e = branch["E_branch_whole"].astype(float)
    window_t = branch["T_branch_window"].astype(float)
    window_e = branch["E_branch_window"].astype(float)
    original_t = branch["T_full_original"].astype(float)
    original_e = branch["E_full_original"].astype(float)

    predictions_t, predictions_e = {}, {}
    methods = {}

    # 1) Uniform token mean + shrinkage LDA (feature-level fusion baseline).
    for name, tokens_t, tokens_e in (
        ("uniform_tf_aligned", aligned_t, aligned_e),
        ("uniform_tf_raw", raw_t, raw_e),
    ):
        mean_t = tokens_t.mean(1)
        mean_e = tokens_e.mean(1)
        mu = mean_t[train].mean(0)
        sd = mean_t[train].std(0) + 1e-6
        clf = LDA(solver="lsqr", shrinkage="auto").fit(
            (mean_t[train] - mu) / sd, y_t[train]
        )
        p_val = clf.predict_proba((mean_t[validation] - mu) / sd)
        p_e = clf.predict_proba((mean_e - mu) / sd)
        predictions_t[name] = p_val
        predictions_e[name] = p_e
        methods[name] = {
            "kind": "uniform mean of 7-band x 3-time SPD log tokens + shrinkage LDA",
            "T_validation": summarize(y_val, p_val, people_val),
            "E": summarize(y_e, p_e, people_e),
        }

    # 2) Feature-level time-frequency attention.
    attention = fit_attention(aligned_t, y_t, train, validation, aligned_e, seed)
    predictions_t["tf_attention_aligned"] = attention["T_validation"]
    predictions_e["tf_attention_aligned"] = attention["E"]
    methods["tf_attention_aligned"] = {
        "kind": "learned 21-token band-time attention + linear head (EA-aligned features)",
        "T_validation": summarize(
            y_val, attention["T_validation"], people_val
        ),
        "E": summarize(y_e, attention["E"], people_e),
        "selection": attention["best"],
        "grid": attention["grid"],
        "attention_T_validation": attention_summary(attention["T_attention"]),
        "attention_E": attention_summary(attention["E_attention"]),
    }

    # 3) Gaussian kernel on all 21 aligned/raw tokens.
    for name, tokens_t, tokens_e in (
        ("tf_kernel_aligned", aligned_t, aligned_e),
        ("tf_kernel_raw", raw_t, raw_e),
    ):
        flat_t = tokens_t.reshape(len(tokens_t), -1)
        flat_e = tokens_e.reshape(len(tokens_e), -1)
        best, records = fit_kernel(
            flat_t[train], y_t[train],
            flat_t[validation], y_val,
            flat_e,
        )
        predictions_t[name] = best["T_validation"]
        predictions_e[name] = best["E"]
        methods[name] = {
            "kind": "Gaussian kernel ridge on 7-band x 3-time SPD log token concatenation",
            "T_validation": summarize(y_val, best["T_validation"], people_val),
            "E": summarize(y_e, best["E"], people_e),
            "selection": {
                k: v for k, v in best.items() if k not in ("T_validation", "E", "alpha")
            },
            "grid": records,
        }

    # External personal adaptation for all unified models.
    results = {
        "seed": seed,
        "scope": "T training/validation selection; E historical development; lightweight unified TF controls",
        "methods": {},
        "external_adaptation": {},
        "branch_integration": {},
        "reference": {
            "three_branch_shared": summarize(y_e, original_e, people_e),
            "three_branch_plus_external": {
                "correct": 1946,
                "source": "v100_group_personal_terms / matched_adaptation",
            },
        },
    }
    for name in methods:
        p_t = predictions_t[name]
        p_e = predictions_e[name]
        methods[name]["T_validation"] = summarize(y_val, p_t, people_val)
        methods[name]["E"] = summarize(y_e, p_e, people_e)
        results["methods"][name] = methods[name]
        adapted_t, adapted_e, weights = external_adaptation(
            p_t, p_e, q_t, q_e, bank_t, bank_e, y_val
        )
        results["external_adaptation"][name] = {
            "weights": [float(x) for x in weights],
            "T_validation": {
                **summarize(y_val, adapted_t, people_val),
                "vs_base": delta(y_val, people_val, p_t, adapted_t),
            },
            "E": {
                **summarize(y_e, adapted_e, people_e),
                "vs_base": delta(y_e, people_e, p_e, adapted_e),
            },
            "E_net_vs_base": int(
                (adapted_e.argmax(1) == y_e).sum()
                - (p_e.argmax(1) == y_e).sum()
            ),
        }
        predictions_t[f"adapted__{name}"] = adapted_t
        predictions_e[f"adapted__{name}"] = adapted_e
        fixed_t = 0.15 * whole_t + 0.60 * window_t + 0.25 * p_t
        fixed_e = 0.15 * whole_e + 0.60 * window_e + 0.25 * p_e
        weights_refit, selection_key, search = choose_weights(
            [whole_t, window_t, p_t], y_val
        )
        refit_t = combine([whole_t, window_t, p_t], weights_refit)
        refit_e = combine([whole_e, window_e, p_e], weights_refit)
        results["branch_integration"][name] = {
            "T_fixed": summarize(y_val, fixed_t, people_val),
            "E_fixed": summarize(y_e, fixed_e, people_e),
            "T_fixed_vs_original": delta(y_val, people_val, original_t, fixed_t),
            "E_fixed_vs_original": delta(y_e, people_e, original_e, fixed_e),
            "refit_weights": [float(x) for x in weights_refit],
            "T_refit": summarize(y_val, refit_t, people_val),
            "E_refit": summarize(y_e, refit_e, people_e),
            "T_refit_vs_original": delta(y_val, people_val, original_t, refit_t),
            "E_refit_vs_original": delta(y_e, people_e, original_e, refit_e),
            "selection": search,
        }
        predictions_t[f"full_refit__{name}"] = refit_t
        predictions_e[f"full_refit__{name}"] = refit_e
        print(
            f"{name:24s} T {methods[name]['T_validation']['correct']:3d} "
            f"E {methods[name]['E']['correct']:4d} "
            f"adapt E {results['external_adaptation'][name]['E']['correct']:4d} "
            f"full T/E {results['branch_integration'][name]['T_refit']['correct']:3d}/"
            f"{results['branch_integration'][name]['E_refit']['correct']:4d}",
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
    arrays["T_label"] = y_val
    arrays["E_label"] = y_e
    arrays["T_subject"] = people_val
    arrays["E_subject"] = people_e
    np.savez_compressed(OUT / "predictions.npz", **arrays)
    print("elapsed", round(time.perf_counter() - start, 2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", required=True, type=int, choices=[42])
    main(parser.parse_args().seed)
