"""Same-fold d12 ablation of the v25 consistency revision."""

import argparse
import hashlib
import json
from itertools import product
from pathlib import Path

import numpy as np
from scipy.io import loadmat
import torch
from torch.nn.functional import cross_entropy

from audit_common_personal_closure import changes, predictions_metrics
from consistent_shared_model import FullTrialE2R, align_motor_channels, corrected_model_for
from exp_consistent_shared_fusion import (
    EPOCHS, BATCH_SIZE, VALIDATION_COUNT, OUT as REVISED, evaluation_labels,
    source_hashes, subject_paths, write_json,
)
from exp_mixopt_d12 import MixOptimizer, WIN, STEP, apply_ea_to_numpy, compute_ea_matrix_from_numpy
from exp_optimizer_projection import CurrentPointOptimizer
from mAtt.mAtt import ChannelPriorWeighting, E2R
from reproduce_shared_fusion import OUT as V25, model_for, predict_deep


OUT = REVISED.parent / "consistent_shared_attribution"
ARMS = ("new_front", "new_back", "new_full_22")
ALL_ARMS = ("v25", *ARMS, "new_full_17")
D = 12


def setup(arm, device):
    if arm in ("v25", "new_front"):
        model = model_for(D, device)
        if arm == "new_front":
            model.channel_weight = None
            model.ract1 = FullTrialE2R(WIN).to(device)
    else:
        model = corrected_model_for(D, device)
        if arm == "new_back":
            model.channel_weight = ChannelPriorWeighting().to(device)
            model.ract1 = E2R(WIN, STEP).to(device)
    return model


def input_family(arm):
    if arm in ("v25", "new_back"):
        return "v25"
    if arm == "new_full_22":
        return "unit_22"
    return "unit_17"


def load_signals(families, evaluate):
    inputs = {family: [] for family in families}
    labels_t = []
    for subject in range(1, 10):
        path_t, path_e = subject_paths(subject)
        train = loadmat(path_t, variable_names=("x_train", "y_train"))
        raw = np.concatenate((train["x_train"], loadmat(path_e, variable_names=("x_test",))["x_test"]))
        labels_t.append(train["y_train"].ravel().astype(np.int64))
        for family in inputs:
            if family == "unit_17":
                aligned = align_motor_channels(raw)
            else:
                x = raw if family == "v25" else raw - raw.mean(axis=-1, keepdims=True)
                aligned = apply_ea_to_numpy(x, compute_ea_matrix_from_numpy(x))
                if family == "unit_22":
                    # Same retained-subspace covariance rule as new_full_17,
                    # but retain all 22 channels before the whitening transform.
                    aligned /= np.sqrt(np.mean(np.square(x).sum(axis=1)))
            section = aligned[288:] if evaluate else aligned[:288]
            inputs[family].append(section.astype(np.float32, copy=False))
    return {family: torch.from_numpy(np.concatenate(rows)) for family, rows in inputs.items()}, np.concatenate(labels_t)


def source_fingerprint():
    sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    return {"experiment": sha, **source_hashes()}


def train(arm, seed, device):
    destination = OUT / f"{arm}.pt"
    freeze = OUT / f"{arm}_T.json"
    if destination.exists() or freeze.exists():
        raise FileExistsError(arm)
    fingerprints = source_fingerprint()
    family = input_family(arm)
    inputs, labels = load_signals((family,), evaluate=False)
    x = inputs[family]
    y = torch.from_numpy(labels)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(x))
    validation, training = order[:VALIDATION_COUNT], order[VALIDATION_COUNT:]
    xv = x[validation].to(device).unsqueeze(1)
    yv = y[validation].to(device)
    torch.manual_seed(seed)
    model = setup(arm, device)
    adam = torch.optim.Adam(model.parameters(), lr=5e-4, weight_decay=.02)
    optimizer = MixOptimizer(adam) if arm == "new_front" else CurrentPointOptimizer(adam)
    best = float("inf")
    for epoch in range(1, EPOCHS + 1):
        model.train()
        order = rng.permutation(training)
        for i in range(0, len(order) - BATCH_SIZE + 1, BATCH_SIZE):
            ids = order[i:i+BATCH_SIZE]
            optimizer.zero_grad()
            loss = cross_entropy(model(x[ids].to(device).unsqueeze(1)), y[ids].to(device))
            if not torch.isfinite(loss):
                raise FloatingPointError(f"{arm}, epoch {epoch}")
            loss.backward()
            optimizer.step()
        if epoch % 5 == 0:
            with torch.inference_mode():
                value = float(cross_entropy(model.eval()(xv), yv))
            if value < best:
                best, selected = value, epoch
                state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        if epoch % 20 == 0:
            print(arm, epoch, value, flush=True)
    with destination.open("xb") as file:
        torch.save(state, file)
    write_json(freeze, {
        "seed": seed, "epoch": selected, "validation_nll": best, "sources": fingerprints,
        "sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
    })
    print(arm, "selected", selected, best)


def compare(device):
    fingerprints = source_fingerprint()
    states = {}
    for arm in ARMS:
        path = OUT / f"{arm}.pt"
        selected = json.loads((OUT / f"{arm}_T.json").read_text())
        assert selected["seed"] == 42 and selected["sources"] == fingerprints
        assert hashlib.sha256(path.read_bytes()).hexdigest() == selected["sha256"]
        states[arm] = torch.load(path, map_location="cpu", weights_only=True)
    old_model = torch.load(V25 / "shared_bundle_s42.pt", map_location="cpu", weights_only=True)
    revised_model = torch.load(REVISED / "bundle_s42.pt", map_location="cpu", weights_only=True)
    revised_selection = json.loads((REVISED / "T_selection.json").read_text())
    assert revised_selection["source_sha256"] == source_hashes()
    assert hashlib.sha256((REVISED / "bundle_s42.pt").read_bytes()).hexdigest() == revised_selection["bundle_sha256"]
    states["v25"] = old_model["deep"][12]
    states["new_full_17"] = revised_model["deep"][12]
    signals, _ = load_signals(("v25", "unit_17", "unit_22"), evaluate=True)
    reference_d18 = model_for(18, device).eval()
    reference_d18.load_state_dict(old_model["deep"][18])
    p18 = predict_deep(reference_d18, signals["v25"], device)
    members = {}
    for arm in ALL_ARMS:
        model = setup(arm, device).eval()
        model.load_state_dict(states[arm])
        members[arm] = predict_deep(model, signals[input_family(arm)], device)
    labels = evaluation_labels()
    with np.load(V25 / "E_predictions.npz") as old, np.load(REVISED / "E_predictions.npz") as new:
        np.testing.assert_array_equal(old["labels"], labels)
        np.testing.assert_array_equal(new["labels"], labels)
        np.testing.assert_allclose(members["new_full_17"], new["d12"], atol=1e-5, rtol=1e-4)
        weight = old_model["weight"]
        # Freeze d18, classical probabilities and weight to isolate d12's contribution.
        fused = {arm: (1-weight)*old["classic"] + weight*(p18+p)/2 for arm, p in members.items()}
        np.testing.assert_array_equal(fused["v25"].argmax(1), old["fusion"].argmax(1))
    differences = {}
    signs = np.array(list(product((-1, 1), repeat=9)))
    pairs = [
        ("new_front", "v25"), ("new_back", "v25"), ("new_full_17", "new_back"),
        ("new_full_17", "new_front"), ("new_full_22", "new_full_17"),
    ]
    for a, b in pairs:
        row = changes(fused[a], fused[b], labels)
        net = np.array(list(row["per_subject_net"].values()))
        row["subject_sign_flip_p"] = float((np.abs(signs @ net) >= abs(net.sum())).mean())
        differences[f"{a}_vs_{b}"] = row
    results = {
        "weight": weight, "fixed_other_deep_member": "v25 d18",
        "single_d12": predictions_metrics(members, labels),
        "fusion": predictions_metrics(fused, labels),
        "fusion_deltas": differences, "design": "single seed 42; identical fold and training budget",
    }
    write_json(OUT / "results.json", results)
    with (OUT / "E_predictions.npz").open("xb") as stream:
        np.savez_compressed(stream, labels=labels,
                            **{f"d12_{a}": members[a] for a in ALL_ARMS},
                            **{f"fusion_{a}": fused[a] for a in ALL_ARMS})
    print("E single:", {a: row["correct"] for a, row in results["single_d12"].items()})
    print("E fused:", {a: row["correct"] for a, row in results["fusion"].items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=[42], required=True)
    parser.add_argument("--stage", choices=("train", "evaluate"), required=True)
    parser.add_argument("--arm", choices=ARMS)
    args = parser.parse_args()
    if (args.stage == "train") != (args.arm is not None):
        parser.error("--arm is required for training")
    torch.set_num_threads(2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.stage == "train" and device != "cuda":
        raise RuntimeError("Train on the available GPU")
    OUT.mkdir(parents=True, exist_ok=True)
    if args.stage == "train":
        train(args.arm, args.seed, device)
    else:
        compare(device)


if __name__ == "__main__":
    main()
