"""Repeat the four-class representation and personal-material checks using only T."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.special import softmax
import torch

from analyze_four_class_feature_geometry import CLASSES, extract
from audit_sensor_band_contrasts import FOLD_EVIDENCE, sha256
from audit_v24_same_feature_calibration import ARMS, PEOPLE, fit_feature
from exp_mixopt_d12 import DATA, SUBJ, apply_ea_to_numpy, compute_ea_matrix_from_numpy
from reproduce_shared_fusion import model_for, predict_fusion, train_t


OUT = Path(__file__).resolve().parents[1] / "results" / "shared_training_day"
GAINS = (0.25, 0.5, 1.0)


def class_means(values, labels, people):
    means = np.array([[values[(people == i) & (labels == c)].mean(axis=0) for c in range(4)]
                      for i in range(9)])
    assert np.isfinite(means).all()
    return means


def stage_check(features, labels, train, validation):
    _, center, directions, scale = fit_feature(features, labels, train)
    people = PEOPLE[validation]
    y = labels[validation]
    scores = {}
    summary = {}
    values = features[validation] - center[people]
    for arm in ARMS:
        score = np.einsum("nd,ncd->nc", values, directions[arm][people]) / scale[people, None]
        target = score[np.arange(len(y)), y]
        margin = target - (score.sum(axis=1) - target) / 3
        stats = class_means(margin, y, people)
        summary[arm] = {
            "margin_by_subject_class": stats.tolist(),
            "margin_by_class": stats.mean(axis=0).tolist(),
            "margin_mean": float(stats.mean()),
        }
        scores[arm] = score
    return summary, scores


def compare_probability(base, scores, labels, people):
    report, probabilities = {}, {"shared": base}
    base_log = np.log(base.clip(1e-12, 1.0))
    for gain in GAINS:
        for arm in ARMS:
            key = f"{arm}_{gain:g}"
            probabilities[key] = softmax(base_log + gain * scores[arm], axis=-1)
    for arm, p in probabilities.items():
        true_probability = p[np.arange(len(labels)), labels]
        delta = np.log(true_probability) - base_log[np.arange(len(labels)), labels]
        matched = p.argmax(axis=1) == labels
        reference = base.argmax(axis=1) == labels
        report[arm] = {
            "nll": float(-np.log(true_probability).mean()),
            "nll_delta_by_subject_class": (-class_means(delta, labels, people)).tolist(),
            "correct_by_subject_class": [
                [int(matched[(people == i) & (labels == c)].sum()) for c in range(4)] for i in range(9)
            ],
            "fixed_errors_by_class": [int((matched & ~reference & (labels == c)).sum()) for c in range(4)],
            "new_errors_by_class": [int((~matched & reference & (labels == c)).sum()) for c in range(4)],
        }
    return report, probabilities


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", required=True, type=int, choices=[42])
    seed = parser.parse_args().seed
    if not torch.cuda.is_available():
        raise RuntimeError("This replay requires the CUDA training device.")
    torch.set_num_threads(4)
    OUT.mkdir(parents=True, exist_ok=True)
    checkpoint = OUT / "T_shared_weights.pt"
    if checkpoint.exists() or (OUT / "results.json").exists():
        raise FileExistsError("T-only training artifact already exists.")
    order = np.random.default_rng(seed).permutation(2592)
    validation, train = order[:388], order[388:]
    blocks, labels, sources, alignments = [], [], {}, []
    for i, person in enumerate(SUBJ):
        source = DATA / f"BCIC_{person}_T.mat"
        day = loadmat(source, variable_names=("x_train", "y_train"))
        raw = day["x_train"].astype(np.float64)
        use = train[PEOPLE[train] == i] - 288 * i
        assert raw.shape == (288, 22, 562)
        alignment = compute_ea_matrix_from_numpy(raw[use])
        blocks.append(apply_ea_to_numpy(raw, alignment).astype(np.float32))
        alignments.append(alignment)
        labels.append(day["y_train"].ravel().astype(np.int64))
        sources[source.name] = sha256(source)
    x, y = np.concatenate(blocks), np.concatenate(labels)
    with np.load(FOLD_EVIDENCE) as previous:
        np.testing.assert_array_equal(y[validation], previous["yva"])
    assert (len(train), len(validation)) == (2204, 388) and not np.intersect1d(train, validation).size

    print("Fit d12, d18 and shrinkage LDA using only the 2204 T training trials.", flush=True)
    bundle, selection = train_t(seed, x, y, "cuda")
    with checkpoint.open("xb") as file:
        torch.save({"bundle": bundle, "train_reference": torch.from_numpy(np.stack(alignments))}, file)

    model = model_for(12, "cpu").eval()
    model.load_state_dict(bundle["deep"][12])
    stages, d12 = extract(model, blocks)
    fused = predict_fusion(bundle, x[validation], "cuda")
    assert d12.shape == (len(y), 4)
    stage_results = {}
    calibration_scores = {}
    archive = dict(train=train, validation=validation, labels=y[validation], subject=PEOPLE[validation],
                   deep12=d12[validation], **fused)
    for stage, features in stages.items():
        summary, scores = stage_check(features, y, train, validation)
        stage_results[stage] = summary
        archive.update({f"{stage}_{arm}_score": score for arm, score in scores.items()})
        if stage == "e2r":
            calibration_scores = scores
    calibration, probabilities = compare_probability(fused["fusion"], calibration_scores, y[validation],
                                                      PEOPLE[validation])
    archive.update({f"calibrated_{key}": p for key, p in probabilities.items()})
    np.testing.assert_allclose(archive["calibrated_shared"], fused["fusion"])
    np.savez_compressed(OUT / "T_validation.npz", **archive)
    result = {
        "seed": seed, "subjects": SUBJ, "classes": CLASSES, "source_sha256": sources,
        "checkpoint_sha256": sha256(checkpoint), "weight": bundle["weight"], "training_selection": selection,
        "stages": stage_results, "calibration": calibration,
        "method": {
            "model": "v25 d12/d18 with shrinkage LDA; both raw coordinate EA references estimated only on T training",
            "stage_readout": "d12 input, E2R window covariances and terminal tangent vectors; same T-fit centering and RMS scale",
            "correction": "same E2R direction used in fixed full fusion; gains kept equal across sources",
            "scope": "T validation was used for model and fusion selection. This diagnostic uses no E signals or labels and is not an independent classification evaluation.",
        },
    }
    with (OUT / "results.json").open("x", encoding="utf-8") as file:
        json.dump(result, file, ensure_ascii=False, allow_nan=False, indent=2)
        file.write("\n")
    print("T-only stage margins", {s: {a: round(v["margin_mean"], 4) for a, v in d.items()}
                                   for s, d in stage_results.items()}, flush=True)
    print("T-only calibration NLL", {a: round(d["nll"], 4) for a, d in calibration.items()}, flush=True)


if __name__ == "__main__":
    main()
