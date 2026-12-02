"""Refine frozen branch weights and protect shared feet evidence in personal calibration."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from audit_common_personal_closure import changes, predictions_metrics
import exp_shared_model_display as display
from exp_display_fusion_refinement import FEET, OTHER, outputs


OUT = display.OUT.parent / "display_probability_calibration"
SELECTION = OUT / "T_selection.json"
DEEP_SHARES = (.50, .20, .30, .40, .45, .55, .60, .70, .80)
PERSONAL_FEET_SHARES = (1., .75, .50, .25, 0.)


def mix_shared(classic, d12, d18, deep_weight, d12_share):
    return (1 - deep_weight) * classic + deep_weight * (d12_share * d12 + (1 - d12_share) * d18)


def protect_feet(shared, corrected, share):
    """Retain the corrected non-feet conditional distribution."""
    if share == 1:
        return corrected
    p = corrected.copy()
    p[:, FEET] = share * corrected[:, FEET] + (1 - share) * shared[:, FEET]
    p[:, OTHER] *= ((1 - p[:, FEET]) / corrected[:, OTHER].sum(axis=1))[:, None]
    return p


def adjust_windows(bundle, base, features, rows, arm):
    template = bundle["templates"]["e2r"]
    people = rows // display.TRIALS
    centered = features[rows] - template["center"].numpy()[people]
    directions = template["directions"][arm].numpy()[people]
    scores = np.einsum("nd,ncd->nc", centered, directions) / template["scale"].numpy()[people, None]
    return display.adjust(base, scores, bundle["gains"]["e2r_own"], people)


def class_correct(p, y):
    ok = p.argmax(1) == y
    return np.bincount(y[ok], minlength=4).tolist()


def freeze(bundle, original, device):
    classic, a, b, features, labels, keys = outputs(bundle, "T", device)
    val = bundle["validation"].numpy()
    np.testing.assert_array_equal(keys[val], original["T_validation_keys"])
    weight = bundle["shared"]["weight"]
    y = labels[val]
    base = mix_shared(classic[val], a[val], b[val], weight, .50)
    own = adjust_windows(bundle, base, features["ordered"], val, "own")
    shared = []
    for share in DEEP_SHARES:
        p = mix_shared(classic[val], a[val], b[val], weight, share)
        shared.append({"d12_share": share, **display.score(p, y), "class_correct": class_correct(p, y)})
    personal = []
    for share in PERSONAL_FEET_SHARES:
        p = protect_feet(base, own, share)
        display.validate_probabilities(p, len(y))
        personal.append({"name": "e2r", "feet_share": share, **display.score(p, y),
                         "class_correct": class_correct(p, y)})
    prior = {r["name"]: r for r in original["T_calibration_candidates"]}
    for p, name in ((base, "none"), (own, "e2r_own")):
        score = display.score(p, y)
        assert score["correct"] == prior[name]["correct"]
        np.testing.assert_allclose(score["nll"], prior[name]["nll"], atol=1e-6)
    personal.insert(0, prior["spectrum_personal"])
    shared_choice = min(shared, key=display.selection_key)
    personal_choice = min(personal, key=display.selection_key)
    methods = {name: display.digest(Path(__file__).with_name(name)) for name in (
        Path(__file__).name, "exp_display_fusion_refinement.py", "shared_decoder_robustness.py",
    )}
    display.write_json(SELECTION, {
        "seed": bundle["seed"], "original_bundle_sha256": original["bundle_sha256"],
        "source_sha256": methods, "T_validation_keys": keys[val].tolist(), "deep_weight": weight,
        "T_shared_candidates": shared, "T_personal_candidates": personal,
        "selected_shared": shared_choice, "selected_personal": personal_choice,
        "best_protected": min((r for r in personal if r.get("feet_share", 1) < 1),
                              key=display.selection_key),
    })
    print("T shared:", shared, "T personal:", personal, flush=True)
    print("T selected shared:", shared_choice, "T selected personal:", personal_choice, flush=True)


def evaluate(bundle, original, device, verify):
    selection = json.loads(SELECTION.read_text())
    assert selection["original_bundle_sha256"] == original["bundle_sha256"]
    for name, sha in selection["source_sha256"].items():
        assert sha == display.digest(Path(__file__).with_name(name))
    classic, a, b, features, _, keys = outputs(bundle, "E", device)
    weight = selection["deep_weight"]
    base = mix_shared(classic, a, b, weight, .50)
    shared = mix_shared(classic, a, b, weight, selection["selected_shared"]["d12_share"])
    ids = np.arange(len(keys))
    own, average, donor = (adjust_windows(bundle, base, features["ordered"], ids, arm)
                           for arm in ("own", "other8", "donor"))
    share = selection["best_protected"]["feet_share"]
    prob = {"original": base, "shared": shared, "original_e2r": own,
            "protected_e2r": protect_feet(base, own, share),
            "protected_average": protect_feet(base, average, share),
            "protected_donor": protect_feet(base, donor, share)}
    with np.load(display.OUT / "E_predictions.npz") as saved:
        np.testing.assert_array_equal(keys, saved["keys"])
        for name, p in (("shared", base), ("e2r_own", own), ("classic", classic), ("d12", a), ("d18", b)):
            np.testing.assert_allclose(p, saved[name], atol=1e-5, rtol=1e-4)
            np.testing.assert_array_equal(p.argmax(1), saved[name].argmax(1))
        prob["original_selected_personal"] = saved["selected_personal"]
        y = display.evaluation_labels()
        np.testing.assert_array_equal(y, saved["labels"])
    selected = selection["selected_personal"]
    if selected["name"] == "e2r":
        prob["selected_personal"] = protect_feet(base, own, selected["feet_share"])
    else:
        prob["selected_personal"] = prob["original_selected_personal"]
    metrics = predictions_metrics(prob, y)
    for name, p in prob.items():
        metrics[name]["nll"] = display.nll(p, y)
    comparisons = {
        "shared_vs_original": ("shared", "original"),
        "selected_personal_vs_original_selected": ("selected_personal", "original_selected_personal"),
        "protected_vs_original_e2r": ("protected_e2r", "original_e2r"),
        "protected_vs_average": ("protected_e2r", "protected_average"),
        "protected_vs_donor": ("protected_e2r", "protected_donor"),
    }
    paired = {}
    for name, (a, b) in comparisons.items():
        paired[name] = changes(prob[a], prob[b], y)
        paired[name]["net_by_class"] = (np.array(class_correct(prob[a], y)) - class_correct(prob[b], y)).tolist()
    report = {"T_selection_sha256": display.digest(SELECTION), "E": metrics, "paired": paired}
    path = OUT / "E_predictions.npz"
    if verify:
        with np.load(path) as saved:
            np.testing.assert_array_equal(keys, saved["keys"])
            np.testing.assert_array_equal(y, saved["labels"])
            for name, p in prob.items():
                np.testing.assert_allclose(p, saved[name], atol=1e-5, rtol=1e-4)
                np.testing.assert_array_equal(p.argmax(1), saved[name].argmax(1))
        assert report["paired"] == json.loads((OUT / "results.json").read_text())["paired"]
        print("E replay verified.", flush=True)
    else:
        with path.open("xb") as stream:
            np.savez_compressed(stream, keys=keys, labels=y, **prob)
        display.write_json(OUT / "results.json", report)
    print("E:", {name: (row["correct"], row["nll"]) for name, row in metrics.items()}, flush=True)
    print("Net by class:", {name: row["net_by_class"] for name, row in paired.items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=[42], required=True)
    parser.add_argument("--stage", choices=("freeze", "evaluate", "verify"), required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    original = json.loads(display.T_FREEZE.read_text())
    assert original["bundle_sha256"] == display.digest(display.BUNDLE)
    assert original["source_sha256"] == display.file_fingerprints()
    bundle = torch.load(display.BUNDLE, map_location="cpu", weights_only=True)
    assert bundle["seed"] == args.seed and bundle["shared"] == original["selected_shared"]
    if args.stage == "freeze":
        OUT.mkdir(exist_ok=True)
        freeze(bundle, original, device)
    else:
        evaluate(bundle, original, device, args.stage == "verify")
