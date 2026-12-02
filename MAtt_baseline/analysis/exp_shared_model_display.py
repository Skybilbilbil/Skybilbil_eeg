"""Freeze, replay and verify the selected two-member BCI-2a model."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.special import softmax
import torch

from audit_common_personal_closure import CLASSES, SUBJECTS, changes, predictions_metrics
from audit_matched_personal_calibration import MEASURE
from audit_sensor_band_contrasts import BANDS, band_log_power, relative, spectra
from audit_v24_same_feature_calibration import ARMS, choose, fit_feature, make_scores
from consistent_shared_model import FullTrialE2R, KEPT, align_motor_channels, corrected_model_for
from exp_consistent_personal_calibration import spectrum_scores
from exp_consistent_shared_attribution import OUT as ATTRIBUTION
from exp_consistent_shared_fusion import (
    CLASSIC_KEYS, OUT as REVISED, VALIDATION_COUNT, digest, evaluation_labels, source_hashes, subject_paths, write_json,
)
from exp_individual_ratio_spectrum import revised_probability
from exp_mixopt_d12 import STEP, WIN, apply_ea_to_numpy, compute_ea_matrix_from_numpy, logvec
from exp_residual_manifold_attention import OUT as RESIDUAL, residual_model
from mAtt.mAtt import BCI2A_CHANNELS, ChannelPriorWeighting, E2R
from reproduce_shared_fusion import OUT as V25, classic_features, model_for, predict_deep


OUT = REVISED.parent / "shared_model_display"
BUNDLE = OUT / "selected_s42.pt"
T_FREEZE = OUT / "T_selection.json"
PROTOCOL = "bci2a-official-128hz-transductive-t-to-e"
W_GRID = tuple(np.linspace(0., 1., 21).round(2))
RAW_CHANNELS = tuple(BCI2A_CHANNELS)
TRIALS = 288


@dataclass(frozen=True)
class Candidate:
    dim: int
    recipe: str
    coordinates: str
    path: Path
    state_key: tuple


CANDIDATES = {
    "v25_d12": Candidate(12, "v25", "full_trace_ea", V25 / "shared_bundle_s42.pt", ("deep", 12)),
    "v25_d18": Candidate(18, "v25", "full_trace_ea", V25 / "shared_bundle_s42.pt", ("deep", 18)),
    "repaired_d12": Candidate(12, "revised", "motor_unit_ea", REVISED / "bundle_s42.pt", ("deep", 12)),
    "repaired_d18": Candidate(18, "revised", "motor_unit_ea", REVISED / "bundle_s42.pt", ("deep", 18)),
    "repaired_back_d12": Candidate(12, "repaired_back", "full_trace_ea", ATTRIBUTION / "new_back.pt", ()),
    "repaired_back_d18": Candidate(18, "repaired_back", "full_trace_ea", OUT / "new_back.pt", ()),
    "repaired_v25_starts_d12": Candidate(12, "v25_starts", "motor_unit_ea",
                                         ATTRIBUTION / "new_full_17_v25_starts.pt", ()),
    "repaired_full_channel_d12": Candidate(12, "revised", "full_unit_ea",
                                            ATTRIBUTION / "new_full_22.pt", ()),
    "residual_d12": Candidate(12, "residual", "full_trace_ea",
                               RESIDUAL / "residual_models_s42.pt", ("states", "adaptive")),
}


class V25StartsE2R(FullTrialE2R):
    def forward(self, x):
        return super().forward(x[..., :WIN + 3*STEP])


def build_member(dim, recipe, device):
    if recipe == "v25":
        return model_for(dim, device)
    if recipe == "residual" and dim == 12:
        return residual_model(device, adaptive=True)
    if recipe not in ("revised", "repaired_back", "v25_starts"):
        raise ValueError(f"Unrecognized model recipe: {recipe}")
    model = corrected_model_for(dim, device)
    if recipe == "repaired_back":
        model.channel_weight = ChannelPriorWeighting().to(device)
        model.ract1 = E2R(WIN, STEP).to(device)
    if recipe == "v25_starts":
        model.ract1 = V25StartsE2R(WIN).to(device)
    return model


def align_subject(raw, coordinate_set, *, channels, units_to_release):
    """Prepare one explicitly ordered, unlabeled T+E reference and its trials."""
    if tuple(channels) != RAW_CHANNELS:
        raise ValueError("Expected the original 22 BCI-2a electrodes in release order")
    if not np.isfinite(units_to_release) or units_to_release <= 0:
        raise ValueError("units_to_release must be finite and positive")
    x = np.asarray(raw, dtype=np.float64) * units_to_release
    if x.shape != (2 * TRIALS, 22, 562) or not np.isfinite(x).all():
        raise ValueError("Expected finite unlabeled T+E input of shape (576, 22, 562)")
    if coordinate_set == "motor_unit_ea":
        return align_motor_channels(x)
    if coordinate_set == "full_unit_ea":
        x = x - x.mean(axis=-1, keepdims=True)
    elif coordinate_set != "full_trace_ea":
        raise ValueError(f"Unrecognized coordinates: {coordinate_set}")
    scale = np.mean(np.square(x).sum(axis=1))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("EA requires nonzero finite signal energy")
    y = apply_ea_to_numpy(x, compute_ea_matrix_from_numpy(x))
    if coordinate_set == "full_unit_ea":
        y = y / np.sqrt(scale)
    return y.astype(np.float32)


def load_cohort(day, coordinate_sets, *, raw_factor=1.0, units_to_release=1.0):
    """Return aligned features and raw task windows in the same subject/trial order."""
    section = {"T": slice(0, TRIALS), "E": slice(TRIALS, 2 * TRIALS)}[day]
    signals = {name: [] for name in sorted(set(coordinate_sets) | {"full_trace_ea"})}
    raw_task, fit_labels, keys = [], [], []
    for i, subject in enumerate(SUBJECTS, start=1):
        path_t, path_e = subject_paths(i)
        train = loadmat(path_t, variable_names=("x_train", "y_train") if day == "T" else ("x_train",))
        evaluation = loadmat(path_e, variable_names=("x_test",))
        if train["x_train"].shape != (TRIALS, 22, 562) or evaluation["x_test"].shape != (TRIALS, 22, 562):
            raise ValueError(f"Unexpected trial layout for {subject}")
        raw = np.concatenate((train["x_train"], evaluation["x_test"])) * raw_factor
        for name in signals:
            signals[name].append(align_subject(
                raw, name, channels=RAW_CHANNELS, units_to_release=units_to_release,
            )[section])
        raw_task.append((raw[section, :, 124:562] * units_to_release).copy())
        keys.extend(f"{subject}/{day}/{trial:03d}" for trial in range(1, TRIALS+1))
        if day == "T":
            fit_labels.append(train["y_train"].ravel().astype(np.int64))
    y = np.concatenate(fit_labels) if day == "T" else None
    if y is not None and not np.all(np.array([np.bincount(v, minlength=4) for v in fit_labels]) == 72):
        raise ValueError("Unexpected four-class trial labels in T")
    assert len(set(keys)) == len(keys) == 2592
    return {key: torch.from_numpy(np.concatenate(value)) for key, value in signals.items()}, np.concatenate(raw_task), y, np.array(keys)


def member_metadata(name, candidate):
    original_windows = candidate.recipe in ("v25", "residual", "repaired_back", "v25_starts")
    return {
        "name": name, "dim": candidate.dim, "recipe": candidate.recipe,
        "coordinates": candidate.coordinates, "source": str(candidate.path.relative_to(OUT.parent)),
        "source_sha256": digest(candidate.path),
        "window_starts": [0, 96, 192, 288] if original_windows else [0, 124, 247, 371],
        "window_length": WIN, "conv_time_length": 563,
        "coordinate_mask_after_ea": candidate.recipe in ("v25", "residual", "repaired_back"),
        "raw_electrodes_used": [name for i, name in enumerate(RAW_CHANNELS)
                               if candidate.coordinates != "motor_unit_ea" or KEPT[i]],
    }


def load_candidate(name):
    cfg = CANDIDATES[name]
    state = torch.load(cfg.path, map_location="cpu", weights_only=True)
    if cfg.path.parent == V25:
        freeze, field = cfg.path.parent / "results.json", "bundle_sha256"
    elif cfg.path.parent == REVISED:
        freeze, field = cfg.path.parent / "T_selection.json", "bundle_sha256"
    elif cfg.path.parent == RESIDUAL:
        freeze, field = cfg.path.parent / "T_selection.json", "candidate_sha256"
    else:
        freeze, field = cfg.path.with_name(cfg.path.stem + "_T.json"), "sha256"
    metadata = member_metadata(name, cfg)
    if json.loads(freeze.read_text())[field] != metadata["source_sha256"]:
        raise ValueError(f"Checkpoint does not match its recorded T selection: {name}")
    for key in cfg.state_key:
        state = state[key]
    metadata["training_record"] = str(freeze.relative_to(OUT.parent))
    metadata["training_record_sha256"] = digest(freeze)
    return metadata, state


def validate_probabilities(probability, count):
    if probability.shape != (count, len(CLASSES)) or not np.isfinite(probability).all():
        raise ValueError("Invalid probability shape or nonfinite prediction")
    if np.any(probability < 0):
        raise ValueError("Negative class probabilities")
    np.testing.assert_allclose(probability.sum(axis=1), 1.0, rtol=0, atol=1e-6)


def infer_member(metadata, state, signals, device, *, capture=False):
    model = build_member(metadata["dim"], metadata["recipe"], device).eval()
    model.load_state_dict(state, strict=True)
    taps = []

    def collect(_, inputs, output):
        if inputs[0].shape[-1] != metadata["conv_time_length"] or output.shape[1:] != (4, 20, 20):
            raise ValueError("E2R did not produce the four registered covariance views")
        if not torch.isfinite(output).all():
            raise ValueError("Nonfinite E2R covariance")
        if capture:
            taps.append(output.cpu().numpy())

    hook = model.ract1.register_forward_hook(collect)
    x = signals[metadata["coordinates"]]
    try:
        probability = predict_deep(model, x, device)
    finally:
        hook.remove()
    validate_probabilities(probability, len(x))
    if capture:
        windows = np.concatenate(taps)
        v = logvec(windows.reshape(-1, 20, 20)).reshape(len(x), -1)
        return probability, v
    return probability


def infer_classic(bundle, aligned):
    mean, scale, coef, intercept = (bundle[key].numpy() for key in CLASSIC_KEYS)
    if mean.shape != (253,) or scale.shape != (253,) or np.any(scale <= 0) or coef.shape != (4, 253):
        raise ValueError("Classical weights and normalization are inconsistent with the 22-channel covariance")
    feature = (classic_features(aligned.numpy()) - mean) / scale
    probability = softmax(feature @ coef.T + intercept, axis=1)
    validate_probabilities(probability, len(aligned))
    return probability


def nll(p, y):
    return float(-np.log(p[np.arange(len(p)), y].clip(1e-15)).mean())


def score(p, y):
    return {"correct": int((p.argmax(1) == y).sum()), "nll": nll(p, y)}


def selection_key(row):
    return (-row["correct"], row["nll"])


def electronic_features(raw_task, e2r):
    freq, power = spectra(raw_task)
    out = {name: relative(band_log_power(freq, power, low, high))
           for name, low, high in BANDS}
    out["e2r"] = e2r
    return out


def adjust(base, scores, gains, subject_ids):
    probability = base.copy()
    for i, gain in enumerate(gains):
        mask = subject_ids == i
        probability[mask] = revised_probability(base[mask], scores[mask], gain)
    validate_probabilities(probability, len(base))
    return probability


def file_fingerprints():
    sources = [Path(__file__), *(Path(__file__).with_name(name) for name in (
        "exp_residual_manifold_attention.py", "exp_consistent_personal_calibration.py",
        "audit_v24_same_feature_calibration.py", "audit_sensor_band_contrasts.py",
        "exp_individual_ratio_spectrum.py", "audit_matched_personal_calibration.py",
        "audit_common_personal_closure.py", "analyze_four_class_feature_geometry.py",
    )), *(MEASURE / f"{subject}_measurement.npz" for subject in SUBJECTS)]
    return {**source_hashes(), **{path.name: digest(path) for path in sources}}


def fit(seed, device):
    if BUNDLE.exists() or T_FREEZE.exists():
        raise FileExistsError("A frozen display model already exists")
    old = torch.load(V25 / "shared_bundle_s42.pt", map_location="cpu", weights_only=True)
    t, raw, y, keys = load_cohort("T", [cfg.coordinates for cfg in CANDIDATES.values()])
    pc = infer_classic(old, t["full_trace_ea"])
    order = np.random.default_rng(seed).permutation(len(y))
    va, tr = order[:VALIDATION_COUNT], order[VALIDATION_COUNT:]
    tval = {key: rows[va] for key, rows in t.items()}
    states, metadata, probabilities = {}, {}, {}
    for name in CANDIDATES:
        metadata[name], states[name] = load_candidate(name)
        probabilities[name] = infer_member(metadata[name], states[name], tval, device)
    versions12 = [key for key, cfg in CANDIDATES.items() if cfg.dim == 12]
    versions18 = [key for key, cfg in CANDIDATES.items() if cfg.dim == 18]
    trials = []
    for a in versions12:
        for b in versions18:
            mean = (probabilities[a] + probabilities[b]) / 2
            for w in W_GRID:
                p = (1-w)*pc[va] + w*mean
                trials.append({"members": [a, b], "weight": float(w), **score(p, y[va])})
    original = next(row for row in trials if row["members"] == ["v25_d12", "v25_d18"] and row["weight"] == .70)
    assert original["correct"] == 278
    selected = min(trials, key=selection_key)
    a, b = selected["members"]
    w = selected["weight"]
    base = (1-w)*pc[va] + w*(probabilities[a] + probabilities[b])/2
    _, e2r = infer_member(metadata[a], states[a], t, device, capture=True)
    features = electronic_features(raw, e2r)
    templates = {key: fit_feature(rows, y, tr) for key, rows in features.items()}
    calibration_scores = make_scores(features, templates, va)
    calibration_scores.update({name: q[va] for name, q in spectrum_scores(raw, tr, va).items()})
    subjects = va // TRIALS
    masks = [subjects == i for i in range(len(SUBJECTS))]
    gains = {name: [
        choose(np.log(np.maximum(base[mask], 1e-15)), q[mask], y[va[mask]])["gain"] for mask in masks
    ] for name, q in calibration_scores.items()}
    personal = [{"name": "none", **score(base, y[va])}] + [
        {"name": name, **score(adjust(base, calibration_scores[name], gains[name], subjects), y[va])}
        for name in ("e2r_own", "sensor_own", "spectrum_personal")
    ]
    chosen_calibration = min(personal, key=selection_key)["name"]
    template_tensors = {
        key: {"center": torch.from_numpy(center), "scale": torch.from_numpy(scale),
              "directions": {arm: torch.from_numpy(directions[arm]) for arm in ARMS}}
        for key, (_, center, directions, scale) in templates.items()
    }
    bundle = {
        "protocol": PROTOCOL, "seed": seed, "class_order": list(CLASSES), "electrode_order": list(RAW_CHANNELS),
        "shared": selected, "member_metadata": {name: metadata[name] for name in (a, b)},
        "states": {name: states[name] for name in (a, b)}, "validation": torch.from_numpy(va),
        "calibration": chosen_calibration, "template_member": a, "templates": template_tensors,
        "gains": gains, **{key: old[key] for key in CLASSIC_KEYS},
    }
    with BUNDLE.open("xb") as stream:
        torch.save(bundle, stream)
    write_json(T_FREEZE, {
        "seed": seed, "protocol": PROTOCOL, "bundle_sha256": digest(BUNDLE),
        "T_validation_keys": keys[va].tolist(), "T_training_count": len(tr),
        "T_shared_candidates": trials, "selected_shared": selected,
        "T_calibration_candidates": personal, "selected_calibration": chosen_calibration,
        "candidate_metadata": metadata, "source_sha256": file_fingerprints(),
    })
    print("T shared", selected, "T personal", personal, "selected", chosen_calibration, flush=True)


def replay(bundle, device, *, raw_factor=1.0, units_to_release=1.0):
    a, b = bundle["shared"]["members"]
    ma, mb = bundle["member_metadata"][a], bundle["member_metadata"][b]
    e, raw, _, keys = load_cohort("E", (ma["coordinates"], mb["coordinates"]),
                                 raw_factor=raw_factor, units_to_release=units_to_release)
    pc = infer_classic(bundle, e["full_trace_ea"])
    pa, e2r = infer_member(ma, bundle["states"][a], e, device, capture=True)
    pb = infer_member(mb, bundle["states"][b], e, device)
    weight = bundle["shared"]["weight"]
    p = {"classic": pc, "d12": pa, "d18": pb, "shared": (1-weight)*pc + weight*(pa+pb)/2}
    va = bundle["validation"].numpy()
    tr = np.setdiff1d(np.arange(len(keys)), va)
    assert bundle["template_member"] == a
    parameters = {
        key: (None, t["center"].numpy(), {arm: values.numpy() for arm, values in t["directions"].items()},
              t["scale"].numpy()) for key, t in bundle["templates"].items()
    }
    e2r_scores = make_scores(electronic_features(raw, e2r), parameters, np.arange(len(keys)))
    e2r_scores.update(spectrum_scores(raw, tr, va))
    subjects = np.arange(len(keys)) // TRIALS
    for name, q in e2r_scores.items():
        p[name] = adjust(p["shared"], q, bundle["gains"][name], subjects)
    method = bundle["calibration"]
    p["selected_personal"] = p["shared"] if method == "none" else p[method]
    return keys, p


def evaluate(device, verify):
    frozen = json.loads(T_FREEZE.read_text())
    assert frozen["protocol"] == PROTOCOL
    assert frozen["bundle_sha256"] == digest(BUNDLE)
    assert frozen["source_sha256"] == file_fingerprints()
    bundle = torch.load(BUNDLE, map_location="cpu", weights_only=True)
    assert bundle["protocol"] == PROTOCOL and bundle["seed"] == 42
    assert bundle["class_order"] == list(CLASSES) and bundle["electrode_order"] == list(RAW_CHANNELS)
    assert bundle["shared"] == frozen["selected_shared"] and bundle["calibration"] == frozen["selected_calibration"]
    keys, predictions = replay(bundle, device)
    labels = evaluation_labels()
    with np.load(V25 / "E_predictions.npz") as old:
        np.testing.assert_array_equal(labels, old["labels"])
        np.testing.assert_allclose(predictions["classic"], old["classic"], atol=1e-10, rtol=1e-10)
        result = {
            "shared_selection": bundle["shared"], "personal_selection": bundle["calibration"],
            "protocol": PROTOCOL, "E": predictions_metrics(predictions, labels),
            "shared_vs_v25": changes(predictions["shared"], old["fusion"], labels),
            "personal_vs_selected_shared": changes(predictions["selected_personal"], predictions["shared"], labels),
        }
    path = OUT / "E_predictions.npz"
    summary = OUT / "results.json"
    if verify:
        assert result == json.loads(summary.read_text())
        with np.load(path) as cache:
            np.testing.assert_array_equal(keys, cache["keys"])
            np.testing.assert_array_equal(labels, cache["labels"])
            for name, p in predictions.items():
                np.testing.assert_allclose(p, cache[name], atol=1e-5, rtol=1e-4)
                np.testing.assert_array_equal(p.argmax(1), cache[name].argmax(1))
        # Exercise the raw-input API under a joint units conversion.
        scaled_keys, scaled = replay(bundle, device, raw_factor=1e-6, units_to_release=1e6)
        np.testing.assert_array_equal(scaled_keys, keys)
        for name in predictions:
            np.testing.assert_allclose(scaled[name], predictions[name], atol=1e-5, rtol=1e-4)
            np.testing.assert_array_equal(scaled[name].argmax(1), predictions[name].argmax(1))
        print("Replayed trial identities, probabilities, classes and alternate units.", flush=True)
    else:
        with path.open("xb") as stream:
            np.savez_compressed(stream, keys=keys, labels=labels, **predictions)
        write_json(summary, result)
    print({k: v["correct"] for k, v in result["E"].items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", choices=[42], type=int, required=True)
    parser.add_argument("--stage", choices=("freeze", "evaluate", "verify"), required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    OUT.mkdir(parents=True, exist_ok=True)
    if args.stage == "freeze":
        fit(args.seed, device)
    else:
        evaluate(device, verify=args.stage == "verify")
