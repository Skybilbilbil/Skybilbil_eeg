"""Audit the v33 decoder claims using the selected display checkpoint."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
from pyriemann.classification import MDM
import torch
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

from audit_common_personal_closure import changes, predictions_metrics
from audit_covariance_log_readout import svec
import exp_shared_model_display as display
from exp_mixopt_d12 import bp, cov_tn, logvec
from reproduce_shared_fusion import predict_deep
from shared_decoder_robustness import build_robust_d12


OUT = display.OUT.parent / "decoder_advantages"


def check_zero_window(frozen, guarded, device):
    x = torch.zeros(3, 20, 563, device=device)
    x[1, :, 192:] = torch.randn_like(x[1, :, 192:])
    x[2] = torch.linspace(-0.1234, 1.352234, 20, device=device)[:, None]
    x[2, :, 0] = 500  # The Hann window assigns this sample zero weight.
    x.requires_grad_()
    old, new = frozen.ract1(x), guarded.ract1(x)
    assert not old[0].isfinite().any() and not old[1, 0].isfinite().any()
    expected = (1 / 20 + 1e-5) * torch.eye(20, device=device)
    torch.testing.assert_close(new[0], expected.expand_as(new[0]), rtol=0, atol=0)
    torch.testing.assert_close(new[1, 0], expected, rtol=0, atol=0)
    torch.testing.assert_close(new[1, 1:], old[1, 1:], rtol=0, atol=0)
    torch.testing.assert_close(new[2], expected.expand_as(new[2]), rtol=0, atol=0)
    new.square().sum().backward()
    assert x.grad.isfinite().all()
    eeg = torch.zeros(1, 1, 22, 562, device=device)
    with torch.inference_mode():
        logits = guarded(eeg)
    assert logits.isfinite().all()
    return {"old_zero_and_mixed_nonfinite_entries": int((~old[:2].isfinite()).sum()),
            "constant_window_guard_passes": True,
            "fallback_min_eigenvalue": float(expected[0, 0]), "zero_trial_logits_finite": True}


def test_geometry(t, e, fit, y):
    # Use the same nearest-centre rule under two metrics. The shear acts
    # after the input covariance has been formed, with no second trace scaling.
    shear = np.eye(t.shape[1])
    shear[0, 1], shear[1, 1] = 0.75, 1.6
    predictions, invariance = {}, {}
    for metric in ("riemann", "logeuclid"):
        model = MDM(metric=metric, n_jobs=1).fit(t[fit], y[fit])
        transformed = MDM(metric=metric, n_jobs=1).fit(shear @ t[fit] @ shear.T, y[fit])
        d = model.transform(e)
        ds = transformed.transform(shear @ e @ shear.T)
        predictions[metric + "_mdm"] = np.eye(4)[model.classes_[d.argmin(axis=1)]]
        invariance[metric] = {
            "max_abs_distance_change": float(np.max(np.abs(d - ds))),
            "changed_decisions": int(np.count_nonzero(d.argmin(axis=1) != ds.argmin(axis=1))),
        }
    np.testing.assert_allclose(invariance["riemann"]["max_abs_distance_change"], 0, atol=1e-6)
    assert invariance["riemann"]["changed_decisions"] == 0
    assert invariance["logeuclid"]["max_abs_distance_change"] > 1e-3
    return predictions, invariance


def classic_ablation(t, e, fit, val, y):
    # Diagonalize before taking the logarithm, so even the retained diagonal
    # cannot contain information from off-diagonal covariance entries.
    def log_power(cov):
        return np.log(cov.diagonal(axis1=-2, axis2=-1).clip(1e-12))

    p_val, p_e = {}, {}
    for name, encode in (("full_log", logvec), ("full_linear", svec), ("diagonal_log", log_power)):
        features = encode(t)
        mean = features[fit].mean(axis=0)
        scale = features[fit].std(axis=0) + 1e-6
        classifier = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
        classifier.fit((features[fit] - mean) / scale, y[fit])
        np.testing.assert_array_equal(classifier.classes_, np.arange(4))
        p_val[name] = classifier.predict_proba((features[val] - mean) / scale)
        p_e[name] = classifier.predict_proba((encode(e) - mean) / scale)
    return p_val, p_e


def audit_attention(model, train, val, e, device):
    layer = model.att2
    assert layer.n_heads == 1 and layer.attn_change is None
    weights = []
    extract = layer.LogEuclideanMean

    def collect(matrix, values):
        weights.append(matrix.double().cpu())
        return extract(matrix, values)

    with patch.object(layer, "LogEuclideanMean", collect):
        predict_deep(model, train, device)
    weights = torch.cat(weights)
    mean = weights.mean(0).to(device=device, dtype=torch.float32)
    entropy = -(weights * weights.clamp_min(1e-16).log()).sum(-1) / np.log(mean.shape[0])
    info = {"T_mean_attention": mean.cpu().tolist(),
            "T_normalized_entropy": float(entropy.mean()),
            "T_mean_max_attention": float(weights.max(dim=-1).values.mean())}

    p_val = {"dynamic": predict_deep(model, val, device)}
    p_e = {"dynamic": predict_deep(model, e, device)}
    alternatives = {
        "T_mean": mean, "uniform": torch.full_like(mean, 1 / len(mean)),
        "within_window": torch.eye(len(mean), device=device),
    }
    for name, replacement in alternatives.items():
        # Intervene only at the aggregation interface. For d18 the
        # learned V projection and residual coefficient remain in use.
        with patch.object(layer, "LogEuclideanMean", lambda _, values: extract(replacement, values)):
            p_val[name] = predict_deep(model, val, device)
            p_e[name] = predict_deep(model, e, device)
    return p_val, p_e, info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=[42], required=True)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    freeze = json.loads(display.T_FREEZE.read_text())
    assert freeze["bundle_sha256"] == display.digest(display.BUNDLE)
    assert freeze["source_sha256"] == display.file_fingerprints()
    bundle = torch.load(display.BUNDLE, map_location="cpu", weights_only=True)
    assert bundle["shared"] == freeze["selected_shared"] and bundle["seed"] == args.seed
    members = [bundle["member_metadata"][m] for m in bundle["shared"]["members"]]
    assert [(m["dim"], m["recipe"]) for m in members] == [(12, "v25"), (18, "revised")]
    coordinates = [m["coordinates"] for m in members]
    t, raw, yt, kt = display.load_cohort("T", coordinates)
    del raw
    e, raw, _, ke = display.load_cohort("E", coordinates)
    del raw
    val = bundle["validation"].numpy()
    fit = np.setdiff1d(np.arange(len(kt)), val)
    np.testing.assert_array_equal(kt[val], freeze["T_validation_keys"])

    ct, ce = [cov_tn(bp(data["full_trace_ea"].numpy())[:, :, 124:562]) for data in (t, e)]
    pv, pe = classic_ablation(ct, ce, fit, val, yt)
    geometry, shear = test_geometry(ct, ce, fit, yt)
    pc_v = display.infer_classic(bundle, t["full_trace_ea"][val])
    pc_e = display.infer_classic(bundle, e["full_trace_ea"])
    np.testing.assert_allclose(pv["full_log"], pc_v, atol=1e-10, rtol=1e-10)
    np.testing.assert_allclose(pe["full_log"], pc_e, atol=1e-10, rtol=1e-10)
    print("Classic readouts and common shear test completed.", flush=True)

    guard = build_robust_d12(device).eval()
    guard.load_state_dict(bundle["states"][members[0]["name"]], strict=True)
    weight = bundle["shared"]["weight"]
    conditions_v = {arm: [] for arm in ("T_mean", "uniform", "within_window")}
    conditions_e = {}
    baseline_v, baseline_e, att = [], [], {}
    for m in members:
        name, coord = m["name"], m["coordinates"]
        model = display.build_member(m["dim"], m["recipe"], device).eval()
        model.load_state_dict(bundle["states"][name], strict=True)
        if m["dim"] == 12:
            zero = check_zero_window(model, guard, device)
        av, ae, att[name] = audit_attention(model, t[coord][fit], t[coord][val], e[coord], device)
        baseline_v.append(av["dynamic"])
        baseline_e.append(ae["dynamic"])
        np.testing.assert_allclose(ae["dynamic"].sum(1), 1, atol=1e-6)
        for arm in ("T_mean", "uniform", "within_window"):
            conditions_v[arm].append(av[arm])
            conditions_e[f"d{m['dim']}_{arm}"] = ae[arm]
        print(f"{name} attention interventions completed.", flush=True)

    # Exercise the complete existing forward, fusion and personal-correction
    # pipeline using the same checkpoint, with only the d12 builder replaced.
    frozen_builder = display.build_member
    with patch.object(display, "build_member", lambda d, r, dev:
                      build_robust_d12(dev) if (d, r) == (12, "v25") else frozen_builder(d, r, dev)):
        guarded_keys, guarded = display.replay(bundle, device)
    np.testing.assert_array_equal(guarded_keys, ke)

    def fuse(classic, first, second):
        return (1 - weight) * classic + weight * (first + second) / 2

    base = fuse(pc_e, *baseline_e)
    both, val_predictions = {}, {"original": fuse(pc_v, *baseline_v)}
    for arm in ("T_mean", "uniform", "within_window"):
        val_predictions[arm] = fuse(pc_v, *conditions_v[arm])
        first, second = conditions_e[f"d12_{arm}"], conditions_e[f"d18_{arm}"]
        both[f"both_{arm}"] = fuse(pc_e, first, second)
        both[f"d12_only_{arm}"] = fuse(pc_e, first, baseline_e[1])
        both[f"d18_only_{arm}"] = fuse(pc_e, baseline_e[0], second)
    alternate_classic = {f"fusion_{name}": fuse(pe[name], *baseline_e)
                         for name in ("full_linear", "diagonal_log")}
    val_predictions.update({f"classic_{name}": p for name, p in pv.items()})
    val_predictions.update({f"fusion_{name}": fuse(pv[name], *baseline_v)
                            for name in ("full_linear", "diagonal_log")})
    val_scores = {name: display.score(p, yt[val]) for name, p in val_predictions.items()}

    # E labels are read only after all prespecified predictions have been made.
    y = display.evaluation_labels()
    with np.load(display.OUT / "E_predictions.npz") as cache:
        np.testing.assert_array_equal(ke, cache["keys"])
        np.testing.assert_array_equal(y, cache["labels"])
        for name, actual in guarded.items():
            np.testing.assert_allclose(actual, cache[name], atol=1e-5, rtol=1e-4)
            np.testing.assert_array_equal(actual.argmax(1), cache[name].argmax(1))
        for name, actual in zip(("d12", "d18", "shared"), (*baseline_e, base)):
            np.testing.assert_allclose(actual, cache[name], atol=1e-5, rtol=1e-4)
            np.testing.assert_array_equal(actual.argmax(1), cache[name].argmax(1))
    zero["all_guarded_E_arms_match_frozen"] = sorted(guarded)
    zero["max_abs_fusion_delta_vs_original_replay"] = float(np.max(np.abs(guarded["shared"] - base)))
    predictions = {**pe, **geometry, **conditions_e, **both, **alternate_classic, "shared": base,
                   "d12": baseline_e[0], "d18": baseline_e[1]}
    deltas = {name: changes(p, base, y) for name, p in {**both, **alternate_classic}.items()}
    deltas.update({f"full_log_vs_{name}": changes(pe["full_log"], pe[name], y)
                   for name in ("full_linear", "diagonal_log")})
    result = {"seed": args.seed, "bundle_sha256": freeze["bundle_sha256"],
              "audit_sha256": display.digest(Path(__file__)),
              "guard_sha256": display.digest(Path(__file__).with_name("shared_decoder_robustness.py")),
              "n_T_fit": len(fit), "n_T_validation": len(val), "n_E": len(ke),
              "shear": shear, "T_validation": val_scores, "attention": att, "guard": zero,
              "E": predictions_metrics(predictions, y), "paired": deltas}
    OUT.mkdir(exist_ok=True)
    display.write_json(OUT / "results.json", result)
    with (OUT / "E_predictions.npz").open("xb") as stream:
        np.savez_compressed(stream, keys=ke, labels=y, **predictions)
    print("T validation:", val_scores)
    print("E correct:", {name: row["correct"] for name, row in result["E"].items()})
    print("Common shear:", shear, "d12 guard:", zero)


if __name__ == "__main__":
    main()
