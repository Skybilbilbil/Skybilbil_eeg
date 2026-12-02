"""T-only selection of small refinements to the frozen display decoder."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import softmax
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
import torch

from audit_common_personal_closure import changes, predictions_metrics
import exp_shared_model_display as display
from reproduce_shared_fusion import predict_deep
from shared_decoder_robustness import build_robust_d12


OUT = display.OUT.parent / "display_fusion_refinement"
BASE_MODEL = OUT / "readouts_s42.npz"
SELECTION = OUT / "T_selection.json"
FEET = display.CLASSES.index("feet")
OTHER = [i for i in range(4) if i != FEET]
FEET_WEIGHTS = (0., .15, .30, .40, .50, .55, .60)
READOUT_WEIGHTS = (.05, .10, .15, .20, .25, .30, .40, .50)


def outputs(bundle, day, device):
    a, b = (bundle["member_metadata"][name] for name in bundle["shared"]["members"])
    assert (a["dim"], a["recipe"], b["dim"], b["recipe"]) == (12, "v25", 18, "revised")
    signal, _, y, keys = display.load_cohort(day, (a["coordinates"], b["coordinates"]))
    classic = display.infer_classic(bundle, signal["full_trace_ea"])
    d18 = display.infer_member(b, bundle["states"][b["name"]], signal, device)
    d12 = build_robust_d12(device).eval()
    d12.load_state_dict(bundle["states"][a["name"]], strict=True)
    windows = []

    def capture(_module, _inputs, cov):
        assert cov.shape[1:] == (4, 20, 20) and cov.isfinite().all()
        windows.append(cov.cpu().numpy())

    hook = d12.ract1.register_forward_hook(capture)
    try:
        p12 = predict_deep(d12, signal[a["coordinates"]], device)
    finally:
        hook.remove()
    features = np.concatenate(windows)
    features = display.logvec(features.reshape(-1, 20, 20)).reshape(len(keys), 4, -1)
    return classic, p12, d18, {"ordered": features.reshape(len(keys), -1),
                              "pooled": features.mean(axis=1)}, y, keys


def fit_readout(features, labels):
    mean = features.mean(axis=0)
    scale = features.std(axis=0) + 1e-6
    model = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
    model.fit((features - mean) / scale, labels)
    np.testing.assert_array_equal(model.classes_, np.arange(4))
    return mean, scale, model.coef_, model.intercept_


def readout_probability(x, parameters, name):
    mean, scale, coef, intercept = (parameters[f"{name}_{key}"]
                                    for key in ("mean", "scale", "coef", "intercept"))
    return softmax(((x - mean) / scale) @ coef.T + intercept, axis=1)


def feet_fusion(base, classic, deep, weight):
    """Change the feet marginal while keeping the other classes' conditional odds."""
    p = base.copy()
    p[:, FEET] = (1 - weight) * classic[:, FEET] + weight * deep[:, FEET]
    p[:, OTHER] *= ((1 - p[:, FEET]) / base[:, OTHER].sum(axis=1))[:, None]
    return p


def candidates(classic, deep, base, readouts):
    yield "original", 0., base
    for weight in FEET_WEIGHTS:
        yield "feet", weight, feet_fusion(base, classic, deep, weight)
    for name in ("ordered", "pooled"):
        for weight in READOUT_WEIGHTS:
            yield name, weight, (1 - weight) * base + weight * readouts[name]


def stage_freeze(bundle, frozen, device):
    classic, d12, d18, features, y, keys = outputs(bundle, "T", device)
    val = bundle["validation"].numpy()
    train = np.setdiff1d(np.arange(len(y)), val)
    np.testing.assert_array_equal(keys[val], frozen["T_validation_keys"])
    parameters = {}
    for name, values in features.items():
        fitted = fit_readout(values[train], y[train])
        parameters.update({f"{name}_{key}": x for key, x in
                           zip(("mean", "scale", "coef", "intercept"), fitted)})
    p = {name: readout_probability(x[val], parameters, name) for name, x in features.items()}
    w = bundle["shared"]["weight"]
    deep = (d12[val] + d18[val]) / 2
    base = (1 - w) * classic[val] + w * deep
    np.testing.assert_allclose(feet_fusion(base, classic[val], deep, w), base, atol=1e-7, rtol=0)
    assert display.score(base, y[val])["correct"] == bundle["shared"]["correct"]
    rows = []
    for name, weight, prob in candidates(classic[val], deep, base, p):
        display.validate_probabilities(prob, len(val))
        correct = prob.argmax(axis=1) == y[val]
        rows.append({"name": name, "weight": weight, **display.score(prob, y[val]),
                     "class_correct": np.bincount(y[val][correct], minlength=4).tolist()})
    rank = display.selection_key
    family = {name: min((r for r in rows if r["name"] == name), key=rank)
              for name in ("original", "feet", "ordered", "pooled")}
    selected = min(rows, key=rank)
    with BASE_MODEL.open("xb") as stream:
        np.savez_compressed(stream, **parameters)
    freeze = {"selected": selected, "best_by_family": family, "T_candidates": rows,
              "T_validation_keys": keys[val].tolist(), "T_train_count": len(train),
              "T_validation_count": len(val), "seed": bundle["seed"],
              "display_bundle_sha256": frozen["bundle_sha256"],
              "readouts_sha256": display.digest(BASE_MODEL),
              "source_sha256": display.digest(Path(__file__)),
              "guard_sha256": display.digest(Path(__file__).with_name("shared_decoder_robustness.py"))}
    display.write_json(SELECTION, freeze)
    print("T-only selection:", selected, "family results:", family, flush=True)


def stage_evaluate(bundle, frozen, device, verify):
    select = json.loads(SELECTION.read_text())
    assert select["display_bundle_sha256"] == frozen["bundle_sha256"]
    assert select["readouts_sha256"] == display.digest(BASE_MODEL)
    assert select["source_sha256"] == display.digest(Path(__file__))
    assert select["guard_sha256"] == display.digest(Path(__file__).with_name("shared_decoder_robustness.py"))
    classic, d12, d18, features, _, keys = outputs(bundle, "E", device)
    y = display.evaluation_labels()
    deep = (d12 + d18) / 2
    w = bundle["shared"]["weight"]
    base = (1 - w) * classic + w * deep
    with np.load(display.OUT / "E_predictions.npz") as saved:
        np.testing.assert_array_equal(keys, saved["keys"])
        np.testing.assert_array_equal(y, saved["labels"])
        for name, p in (("classic", classic), ("d12", d12), ("d18", d18), ("shared", base)):
            np.testing.assert_allclose(p, saved[name], atol=1e-5, rtol=1e-4)
            np.testing.assert_array_equal(p.argmax(1), saved[name].argmax(1))
    with np.load(BASE_MODEL) as parameters:
        p = {name: readout_probability(x, parameters, name) for name, x in features.items()}
    best = select["best_by_family"]
    prob = {name: arr for name, weight, arr in candidates(classic, deep, base, p)
            if weight == best[name]["weight"]}
    prob["selected"] = prob[select["selected"]["name"]]
    prob.update({f"{name}_readout": q for name, q in p.items()})
    metrics = predictions_metrics(prob, y)
    for name, p in prob.items():
        metrics[name]["nll"] = display.nll(p, y)
    pairs = {name: changes(prob[name], base, y) for name in ("selected", "feet", "ordered", "pooled")}
    pairs["selected"]["net_by_class"] = (np.diag(metrics["selected"]["confusion_true_by_pred"]) -
                                          np.diag(metrics["original"]["confusion_true_by_pred"])).tolist()
    result = {"T_selection_sha256": display.digest(SELECTION), "selected": select["selected"],
              "E_count": len(keys), "E": metrics, "paired_vs_original": pairs}
    path = OUT / "E_predictions.npz"
    if verify:
        report = json.loads((OUT / "results.json").read_text())
        with np.load(path) as saved:
            np.testing.assert_array_equal(keys, saved["keys"])
            np.testing.assert_array_equal(y, saved["labels"])
            for name, p in prob.items():
                np.testing.assert_allclose(p, saved[name], atol=1e-5, rtol=1e-4)
                np.testing.assert_array_equal(p.argmax(1), saved[name].argmax(1))
                assert report["E"][name]["correct"] == metrics[name]["correct"]
        assert report["selected"] == result["selected"] and report["paired_vs_original"] == pairs
        print("Replayed and verified all E decisions.", flush=True)
    else:
        with path.open("xb") as stream:
            np.savez_compressed(stream, keys=keys, labels=y, **prob)
        display.write_json(OUT / "results.json", result)
    print("E:", {name: (m["correct"], round(m["nll"], 4)) for name, m in metrics.items()},
          "selected pair:", pairs["selected"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=[42], required=True)
    parser.add_argument("--stage", choices=("freeze", "evaluate", "verify"), required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    frozen = json.loads(display.T_FREEZE.read_text())
    assert frozen["bundle_sha256"] == display.digest(display.BUNDLE)
    assert frozen["source_sha256"] == display.file_fingerprints()
    bundle = torch.load(display.BUNDLE, map_location="cpu", weights_only=True)
    assert bundle["seed"] == args.seed and bundle["shared"] == frozen["selected_shared"]
    if args.stage == "freeze":
        OUT.mkdir(exist_ok=True)
        stage_freeze(bundle, frozen, device)
    else:
        stage_evaluate(bundle, frozen, device, verify=args.stage == "verify")
