"""Re-estimate v25's personal calibration for the corrected shared model."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat
import torch

from audit_common_personal_closure import SUBJECTS, changes, predictions_metrics
from audit_matched_personal_calibration import MEASURE, SPECTRA, class_bias
from audit_sensor_band_contrasts import BANDS, WINDOW, band_log_power, relative, spectra
from audit_v24_same_feature_calibration import PEOPLE, choose, fit_feature, make_scores
from consistent_shared_model import corrected_model_for
from exp_consistent_shared_fusion import (
    OUT as SHARED, VALIDATION_COUNT, digest, evaluation_labels, load_inputs,
    predict, source_hashes, subject_paths, write_json,
)
from exp_individual_ratio_spectrum import covariance, revised_probability, spectral_score
from exp_mixopt_d12 import logvec


OUT = SHARED.parent / "consistent_personal_calibration"


def raw_task_trials(day):
    index, variable = {"T": (0, "x_train"), "E": (1, "x_test")}[day]
    first, last = WINDOW
    return np.concatenate([
        loadmat(subject_paths(i)[index], variable_names=(variable,))[variable][..., first:last]
        for i in range(1, 10)
    ])


@torch.inference_mode()
def features(raw_task, aligned, model, device):
    frequency, power = spectra(raw_task)
    result = {name: relative(band_log_power(frequency, power, lo, hi))
              for name, lo, hi in BANDS}
    windows = []
    for block in aligned.split(128):
        x = block.to(device).unsqueeze(1)
        features = model.In2(model.conv2(model.In1(model.conv1(x))))
        c = model.ract1(features).cpu().numpy()
        n, m, d, _ = c.shape
        windows.append(logvec(c.reshape(n*m, d, d)).reshape(n, -1))
    result["e2r"] = np.concatenate(windows)
    return result


def spectrum_scores(raw_task, train, validation):
    result = {f"spectrum_{key}": [] for key in SPECTRA}
    for i, name in enumerate(SUBJECTS):
        with np.load(MEASURE / f"{name}_measurement.npz") as m:
            np.testing.assert_array_equal(np.sort(train[PEOPLE[train] == i] % 288), m["training"])
            np.testing.assert_array_equal(validation[PEOPLE[validation] == i] % 288, m["validation"])
            observed = covariance(raw_task[PEOPLE == i])
            for arm in SPECTRA:
                result[f"spectrum_{arm}"].append(spectral_score(observed, m["basis"], m[arm]) / m["scale"])
    return {key: np.concatenate(rows) for key, rows in result.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=[42], required=True)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / "freeze.json").exists():
        raise FileExistsError("Calibration already exists")
    torch.set_num_threads(2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    checkpoint = SHARED / "bundle_s42.pt"
    base_hash = digest(checkpoint)
    selection = json.loads((SHARED / "T_selection.json").read_text())
    assert base_hash == selection["bundle_sha256"]
    assert source_hashes() == selection["source_sha256"]
    measurements = {name: digest(MEASURE / f"{name}_measurement.npz") for name in SUBJECTS}
    bundle = torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert bundle["seed"] == args.seed
    model = corrected_model_for(12, device).eval()
    model.load_state_dict(bundle["deep"][12])
    xt, pct, yt, xe, pce = load_inputs(bundle)
    order = np.random.default_rng(args.seed).permutation(len(xt))
    va, tr = order[:VALIDATION_COUNT], order[VALIDATION_COUNT:]
    raw_t = raw_task_trials("T")
    ft = features(raw_t, xt, model, device)
    parameters = {key: fit_feature(x, yt, tr) for key, x in ft.items()}
    scores_t = make_scores(ft, parameters, va)
    scores_t.update({name: v[va] for name, v in spectrum_scores(raw_t, tr, va).items()})
    base_val = predict(bundle, xt[va], pct[va], device)["fusion"]
    assert int((base_val.argmax(1) == yt[va]).sum()) == selection["T_validation_correct"][f"{bundle['weight']:.2f}"]
    prior_biases = []
    scores_t["ordinary"] = np.empty_like(base_val)
    rng = np.random.default_rng(args.seed)
    for i in range(9):
        rows = np.flatnonzero(PEOPLE[va] == i)
        split = rng.permutation(len(rows)) % 2
        for half in (0, 1):
            fit, test = rows[split != half], rows[split == half]
            scores_t["ordinary"][test] = class_bias(base_val[fit], yt[va[fit]])
        prior_biases.append(class_bias(base_val[rows], yt[va[rows]]))
    logits = np.log(np.maximum(base_val, 1e-15))
    validation_masks = [PEOPLE[va] == i for i in range(9)]
    gains = {name: [
        choose(logits[mask], rows[mask], yt[va[mask]]) for mask in validation_masks
    ] for name, rows in scores_t.items()}
    write_json(OUT / "freeze.json", {
        "seed": args.seed, "shared_bundle_sha256": base_hash, "gains": gains,
        "ordinary_class_bias": np.stack(prior_biases).tolist(),
        "calibration_source_sha256": digest(Path(__file__)),
        "spectrum_measurement_sha256": measurements,
        "T_training_count": len(tr), "T_validation_count": len(va),
    })
    templates = {}
    for name, (_, center, directions, scales) in parameters.items():
        templates.update({f"{name}_center": center, f"{name}_scale": scales})
        templates.update({f"{name}_{key}": values for key, values in directions.items()})
    np.savez_compressed(OUT / "T_templates.npz", **templates)

    raw_e = raw_task_trials("E")
    fe = features(raw_e, xe, model, device)
    scores_e = make_scores(fe, parameters, np.arange(len(xe)))
    scores_e.update(spectrum_scores(raw_e, tr, va))
    scores_e["ordinary"] = np.stack(prior_biases)[PEOPLE]
    base = predict(bundle, xe, pce, device)["fusion"]
    with np.load(SHARED / "E_predictions.npz") as cached:
        np.testing.assert_allclose(base, cached["fusion"], atol=1e-5, rtol=1e-4)
        np.testing.assert_array_equal(base.argmax(1), cached["fusion"].argmax(1))
    labels = evaluation_labels()
    out = {"baseline": base}
    evaluation_masks = [PEOPLE == i for i in range(9)]
    for name, scores in scores_e.items():
        out[name] = np.concatenate([
            revised_probability(base[mask], scores[mask], gains[name][i]["gain"])
            for i, mask in enumerate(evaluation_masks)
        ])
    assert digest(checkpoint) == base_hash
    metrics = predictions_metrics(out, labels)
    write_json(OUT / "results.json", {
        "shared_bundle_sha256": base_hash, "E": metrics,
        "against_corrected_fusion": {key: changes(p, base, labels) for key, p in out.items() if key != "baseline"},
    })
    np.savez_compressed(OUT / "E_predictions.npz", labels=labels, **out)
    print({key: item["correct"] for key, item in metrics.items()})


if __name__ == "__main__":
    main()
