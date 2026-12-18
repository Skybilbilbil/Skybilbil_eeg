"""Decompose the fixed 75.08% personal calibration into covariance coordinates."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.linalg import solve_triangular
from scipy.special import softmax

from exp_band_readout import BANDS, OUT as BAND, features, signals
from exp_direct_stage_fusion import OLD, STAGE, SUBJECTS, labels, read, source_hash
from finalize_measurement_decoder import fit


HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"
PERSONAL = RESULTS / "personal_terms"
OUT = RESULTS / "calibration_coordinates"
CHANNELS = (
    "Fz", "FC3", "FC1", "FCz", "FC2", "FC4", "C5", "C3", "C1", "Cz", "C2",
    "C4", "C6", "CP3", "CP1", "CPz", "CP2", "CP4", "P1", "Pz", "P2", "POz",
)
EXAMPLES = (
    ("S02", 160, 447, 2, 3),
    ("S07", 62, 1789, 2, 3),
    ("S05", 92, 1243, 2, 0),
)


def write_json(path, payload):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def emit(message, log):
    print(message, flush=True)
    log.write(message + "\n")
    log.flush()


def electrode_parts(parts):
    """Split upper-triangular covariance coordinates equally across their two leads."""
    count = len(parts)
    row, col = np.triu_indices(22)
    triangle = parts.transpose(0, 2, 1).reshape(count, 2, len(row), 4).astype(np.float32)
    allocation = (np.eye(22)[row] + np.eye(22)[col]) / 2
    full = np.einsum("nwjc,jk->nwkc", triangle, allocation)
    diagonal = triangle[:, :, row == col]
    return full, diagonal


def contribution(values, background, templates, variance, factor):
    """Return coordinate contributions to x_j (M d)_j - d_j (M d)_j / 2."""
    x = (values - background) / np.sqrt(variance)
    d = templates / np.sqrt(variance)
    lower_solve = solve_triangular(factor, d.T, lower=True)
    md = solve_triangular(factor.T, lower_solve, lower=False).T
    return x[:, None, :] * md[None] - 0.5 * d[None] * md[None]


def build_day(day, measured, groups, train_labels, validation, temperature, weights):
    rows = validation if day == "T" else np.arange(9 * 288)
    readout = np.load(BAND / f"{day}.npz")
    np.testing.assert_array_equal(rows, readout["index"])

    parts = np.full((len(rows), 7, 2, 22, 4), np.nan, dtype=np.float32)
    diagonal_parts = np.full_like(parts, np.nan)
    background_out = np.empty((9, 7, 506), dtype=np.float32)
    templates_out = np.empty((9, 7, 4, 506), dtype=np.float32)
    variances_out = np.empty((9, 7, 506), dtype=np.float32)
    factors_out = np.empty((7, 506, 506), dtype=np.float32)

    for band_index in range(7):
        train_values = measured["T"][band_index][:, 1:, :].reshape(9 * 288, -1)
        held_values = measured[day][band_index][:, 1:, :].reshape(9 * 288, -1)
        fitted = fit(
            [train_values[groups[i]] for i in range(9)],
            [train_labels[groups[i]] for i in range(9)],
            "shrink_half",
        )
        background, templates, variance, factor = fitted
        background_out[:, band_index] = background
        templates_out[:, band_index] = templates
        variances_out[:, band_index] = variance
        factors_out[band_index] = factor
        scale = temperature[band_index] * weights[2 + band_index]
        for i in range(9):
            target = np.flatnonzero(rows // 288 == i)
            held = held_values[rows[target]]
            raw = contribution(held, background[i], templates[i], variance[i], factor)
            full, diagonal = electrode_parts(raw)
            parts[target, band_index] = full * scale
            diagonal_parts[target, band_index] = diagonal * scale

    return {
        "rows": rows, "parts": parts, "diagonal_parts": diagonal_parts,
        "background": background_out, "templates": templates_out,
        "variances": variances_out, "factors": factors_out,
    }


def verify_day(day, saved, built, weights, temperature):
    rows = built["rows"]
    parts = built["parts"]
    band_readout = np.load(BAND / f"{day}.npz")
    source = np.load(PERSONAL / f"{day}.npz")
    window_source = np.load(STAGE / f"{day}.npz")
    for block in (band_readout, source, window_source):
        np.testing.assert_array_equal(rows, block["index"])

    raw = parts.sum(axis=(2, 3), dtype=np.float64)
    band_prob = np.stack(
        [softmax(raw[:, i] / weights[2 + i], axis=1) for i in range(7)], axis=1
    )
    band_log_prob = raw - raw.mean(axis=-1, keepdims=True)
    saved_band = np.stack([band_readout[f"own_{i}"] for i in range(7)], axis=1)
    saved_centered = np.log(saved_band) - np.log(saved_band).mean(axis=-1, keepdims=True)

    total_logits = (
        weights[0] * np.log(source["shared"].clip(1e-12))
        + weights[1] * window_source["e2r_own"]
        + band_log_prob.sum(axis=1)
    )
    reconstructed = softmax(total_logits, axis=1)
    fixed = source["own_own"]
    np.testing.assert_allclose(reconstructed, fixed, atol=2e-6, rtol=0)
    np.testing.assert_array_equal(reconstructed.argmax(axis=1), fixed.argmax(axis=1))
    truth = saved["labels"]
    correct = int((fixed.argmax(axis=1) == truth).sum())
    per_band = []
    for i, (low, high) in enumerate(BANDS):
        error = np.abs(band_prob[:, i] - saved_band[:, i])
        logp_error = np.abs(
            band_log_prob[:, i] / weights[2 + i]
            - saved_centered[:, i]
        )
        per_band.append({
            "band_hz": [low, high],
            "temperature": float(temperature[i]),
            "joint_coefficient": float(weights[2 + i]),
            "max_abs_probability_error": float(error.max()),
            "max_abs_centered_log_probability_error": float(logp_error.max()),
        })
    return {
        "n": len(rows), "correct": correct, "accuracy": correct / len(rows),
        "max_abs_total_probability_error": float(np.abs(reconstructed - fixed).max()),
        "total_decision_mismatches": int(
            (reconstructed.argmax(axis=1) != fixed.argmax(axis=1)).sum()
        ),
        "bands": per_band,
    }, {
        "band_prob": band_prob, "band_log_prob": band_log_prob,
        "shared": source["shared"], "window": window_source["e2r_own"],
        "fixed": fixed, "total_logits": total_logits,
    }


def example_rows(built, verified, weights, truth):
    parts = built["parts"]
    diagonal = built["diagonal_parts"]
    fixed = verified["fixed"]
    shared = verified["shared"]
    window = verified["window"]
    output = []
    for subject, trial, index, positive, negative in EXAMPLES:
        margin_parts = parts[index, :, :, :, positive] - parts[index, :, :, :, negative]
        band_margin = margin_parts.sum(axis=(1, 2))
        window_band_margin = margin_parts.sum(axis=2)
        electrode_margin = margin_parts.sum(axis=(0, 1))
        diagonal_margin = (
            diagonal[index, :, :, :, positive]
            - diagonal[index, :, :, :, negative]
        ).sum()
        shared_margin = weights[0] * (
            np.log(shared[index, positive]) - np.log(shared[index, negative])
        )
        window_margin = weights[1] * (window[index, positive] - window[index, negative])
        band_total = float(band_margin.sum())
        total_margin = float(
            np.log(fixed[index, positive]) - np.log(fixed[index, negative])
        )
        residual = total_margin - float(shared_margin + window_margin + band_total)
        positive_order = np.argsort(electrode_margin)[::-1]
        negative_order = np.argsort(electrode_margin)
        output.append({
            "subject": subject,
            "trial": trial,
            "index": index,
            "true_class": int(truth[index]),
            "contrast": [positive, negative],
            "shared_probability": shared[index].tolist(),
            "fixed_probability": fixed[index].tolist(),
            "shared_prediction": int(shared[index].argmax()),
            "fixed_prediction": int(fixed[index].argmax()),
            "margin_shared": float(shared_margin),
            "margin_window": float(window_margin),
            "margin_bands": float(band_total),
            "margin_total": total_margin,
            "margin_reconstruction_residual": residual,
            "band_margins": band_margin.tolist(),
            "window_band_margins": window_band_margin.tolist(),
            "top_positive_electrode_allocations": [
                {"electrode": CHANNELS[i], "value": float(electrode_margin[i])}
                for i in positive_order[:5]
            ],
            "top_negative_electrode_allocations": [
                {"electrode": CHANNELS[i], "value": float(electrode_margin[i])}
                for i in negative_order[:5]
            ],
            "full_coordinate_margin": float(electrode_margin.sum()),
            "diagonal_coordinate_margin": float(diagonal_margin),
            "interpretation": "Coordinate allocation only; cross-covariance entries are "
                              "split half across leads and are not local power.",
        })
    return output


def main(seed):
    started = perf_counter()
    if OUT.exists():
        raise FileExistsError(OUT)
    OUT.mkdir()
    with (OUT / "calibration_coordinates.log").open("x", encoding="utf-8") as log:
        emit(f"output={OUT}", log)
        personal = read(PERSONAL / "results.json")
        for relative, digest in personal["inputs"].items():
            assert source_hash(RESULTS / relative) == digest
        weights = np.asarray(personal["original"], dtype=float)
        calibration = read(RESULTS / "matched_adaptation" / "selection.json")
        np.testing.assert_allclose(weights, calibration["shared_calibration"]["bank"])
        band_selection = read(BAND / "selection.json")
        temperature = np.asarray(
            [band_selection["personal"][str(i)] for i in range(7)], dtype=float
        )
        split = np.load(OLD / "T_validation.npz")
        np.testing.assert_array_equal(
            np.r_[split["validation"], split["train"]],
            np.random.default_rng(seed).permutation(9 * 288),
        )
        truth_t = labels("T")
        np.testing.assert_array_equal(truth_t[split["validation"]], split["labels"])
        truth_e = labels("E")
        saved = {
            "T": {"index": split["validation"], "labels": split["labels"]},
            "E": {
                "index": np.arange(9 * 288),
                "labels": truth_e,
            },
        }

        emit("loading fixed IV-2a signals and recomputing seven-band features", log)
        raw = {"T": signals("T"), "E": signals("E")}
        measured = {
            day: [features(raw[day], band) for band in BANDS]
            for day in ("T", "E")
        }
        groups = [
            split["train"][split["train"] // 288 == i]
            for i in range(9)
        ]
        built = {}
        summaries = {}
        compat = {}
        for day in ("T", "E"):
            validation = split["validation"] if day == "T" else np.arange(9 * 288)
            built[day] = build_day(
                day, measured, groups, truth_t,
                validation, temperature, weights,
            )
            summaries[day], compat[day] = verify_day(
                day, saved[day], built[day], weights, temperature
            )
            row, col = np.triu_indices(22)
            payload = {
                "index": built[day]["rows"],
                "labels": saved[day]["labels"],
                "subject": built[day]["rows"] // 288,
                "parts": built[day]["parts"],
                "diagonal_coordinate_parts": built[day]["diagonal_parts"],
                "band_probability": compat[day]["band_prob"].astype(np.float32),
                "band_log_probability": compat[day]["band_log_prob"].astype(np.float32),
                "shared_probability": compat[day]["shared"].astype(np.float32),
                "window_score": compat[day]["window"].astype(np.float32),
                "fixed_probability": compat[day]["fixed"].astype(np.float32),
                "total_logits": compat[day]["total_logits"].astype(np.float32),
                "background": built[day]["background"],
                "templates": built[day]["templates"],
                "variances": built[day]["variances"],
                "factor": built[day]["factors"],
                "joint_coefficients": weights.astype(np.float32),
                "temperature": temperature.astype(np.float32),
                "bands_hz": np.asarray(BANDS, dtype=np.int16),
                "triangular_row": row.astype(np.int16),
                "triangular_col": col.astype(np.int16),
                "window_count": np.int16(2),
                "feature_count": np.int16(506),
                "variance_shrinkage": np.float32(0.05),
                "covariance_shrinkage": np.float32(0.05),
            }
            with (OUT / f"{day}.npz").open("xb") as stream:
                np.savez_compressed(stream, **payload)
            emit(
                f"{day} n={summaries[day]['n']} correct={summaries[day]['correct']} "
                f"decision_mismatches={summaries[day]['total_decision_mismatches']}",
                log,
            )

        examples = example_rows(built["E"], compat["E"], weights, truth_e)
        results = {
            "question": "Explain the original fixed personal calibration and allocate "
                        "its seven-band evidence to original covariance coordinates.",
            "seed": seed,
            "scope": "Post hoc IV-2a development. Fixed T-fold templates and predictions; "
                     "no neural training, no LOSO, no E selection.",
            "class_order": ["left_hand", "right_hand", "feet", "tongue"],
            "joint_coefficients": weights.tolist(),
            "temperature": temperature.tolist(),
            "days": summaries,
            "examples": examples,
            "allocation_note": "parts are exact additive shares in the original 506 "
                               "log-covariance coordinates after variance scaling and "
                               "two-sided triangular solves. Crossing coordinates are split "
                               "half across their two leads. These shares are not local power.",
        }
        write_json(OUT / "results.json", results)

        sources = {
            "command": "source ~/miniconda3/etc/profile.d/conda.sh && "
                       "conda activate eeg_analysis && cd MAtt_baseline && "
                       "python analysis/audit_calibration_coordinates.py --seed 42",
            "seed": seed,
            "inputs": personal["inputs"],
            "selection": {
                "band_readout": source_hash(BAND / "selection.json"),
                "matched_adaptation": source_hash(
                    RESULTS / "matched_adaptation" / "selection.json"
                ),
                "personal_terms": source_hash(PERSONAL / "results.json"),
            },
            "code": {
                str(path.relative_to(HERE)): source_hash(path)
                for path in (
                    Path(__file__),
                    HERE / "exp_band_readout.py",
                    HERE / "finalize_measurement_decoder.py",
                    HERE / "audit_erd_template_decoder.py",
                    HERE / "audit_personal_terms.py",
                    HERE / "exp_direct_stage_fusion.py",
                    HERE / "audit_mounting_sites.py",
                )
            },
            "outputs": {
                name: source_hash(OUT / name)
                for name in ("T.npz", "E.npz", "results.json")
            },
        }
        write_json(OUT / "sources.json", sources)
        emit(f"elapsed_seconds={perf_counter() - started:.2f}", log)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=[42], required=True)
    main(parser.parse_args().seed)
