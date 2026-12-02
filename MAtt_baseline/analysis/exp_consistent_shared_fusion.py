"""Train or replay the corrected shared model on the v25 seed-42 split."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.special import softmax
import torch
from torch.nn.functional import cross_entropy

from audit_common_personal_closure import changes, predictions_metrics
from consistent_shared_model import align_motor_channels, corrected_model_for
from exp_mixopt_d12 import DATA, ROOT
from exp_optimizer_projection import CurrentPointOptimizer
from reproduce_shared_fusion import DIMS, OUT as BASELINE, classic_features, predict_deep
from alignment import apply_ea_to_numpy, compute_ea_matrix_from_numpy


OUT = BASELINE.parent / "consistent_shared_fusion"
MODE = "masked-ea-covering-windows-frechet-residual"
CLASSIC_KEYS = ("mean", "scale", "coef", "intercept")
EPOCHS = 100
BATCH_SIZE = 128
VALIDATION_COUNT = 388
TRIALS_PER_SESSION = 288


def subject_paths(subject):
    return tuple(DATA / f"BCIC_S{subject:02d}_{day}.mat" for day in ("T", "E"))


def load_inputs(classical_bundle, unit_factor=1.0):
    """Fit both branches' existing unlabeled T+E references before splitting."""
    deep, classic, labels = [], [], []
    for subject in range(1, 10):
        t_path, e_path = subject_paths(subject)
        training = loadmat(t_path, variable_names=("x_train", "y_train"))
        evaluation = loadmat(e_path, variable_names=("x_test",))["x_test"]
        raw = np.concatenate((training["x_train"], evaluation)).astype(np.float64)
        raw *= unit_factor
        deep.append(align_motor_channels(raw))
        # The frozen classical branch still works in the full 22-channel space.
        aligned = apply_ea_to_numpy(raw, compute_ea_matrix_from_numpy(raw))
        features = (classic_features(aligned) - classical_bundle["mean"].numpy()) / classical_bundle["scale"].numpy()
        classic.append(softmax(
            features @ classical_bundle["coef"].numpy().T + classical_bundle["intercept"].numpy(),
            axis=1,
        ))
        labels.append(training["y_train"].ravel().astype(np.int64))
    assert all(len(x) == 2 * TRIALS_PER_SESSION for x in deep)
    cut = TRIALS_PER_SESSION
    return (
        torch.from_numpy(np.concatenate([x[:cut] for x in deep])),
        np.concatenate([p[:cut] for p in classic]),
        np.concatenate(labels),
        torch.from_numpy(np.concatenate([x[cut:] for x in deep])),
        np.concatenate([p[cut:] for p in classic]),
    )


def evaluation_labels():
    return np.concatenate([
        loadmat(subject_paths(s)[1], variable_names=("y_test",))["y_test"].ravel()
        for s in range(1, 10)
    ]).astype(np.int64)


def train_members(seed, x, y, p_classic, baseline, device):
    order = np.random.default_rng(seed).permutation(len(x))
    va, tr = order[:VALIDATION_COUNT], order[VALIDATION_COUNT:]
    xt, yt = x, torch.from_numpy(y)
    xv, yv = xt[va].to(device).unsqueeze(1), yt[va].to(device)
    states, selection, probabilities = {}, {}, []
    for dim in DIMS:
        rng = np.random.default_rng(seed)
        np.testing.assert_array_equal(order, rng.permutation(len(x)))
        torch.manual_seed(seed)
        model = corrected_model_for(dim, device)
        optimizer = CurrentPointOptimizer(
            torch.optim.Adam(model.parameters(), lr=5e-4, weight_decay=.02)
        )
        best = float("inf")
        for epoch in range(1, EPOCHS + 1):
            model.train()
            perm = rng.permutation(tr)
            for i in range(0, len(perm) - BATCH_SIZE + 1, BATCH_SIZE):
                ids = perm[i:i + BATCH_SIZE]
                optimizer.zero_grad()
                loss = cross_entropy(model(xt[ids].to(device).unsqueeze(1)), yt[ids].to(device))
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Nonfinite loss for d={dim} at epoch {epoch}")
                loss.backward()
                optimizer.step()
            if epoch % 5 == 0:
                with torch.inference_mode():
                    val_loss = float(cross_entropy(model.eval()(xv), yv))
                if val_loss < best:
                    best = val_loss
                    states[dim] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    selection[dim] = {"epoch": epoch, "validation_nll": best}
                if epoch % 10 == 0:
                    print(f"d={dim} epoch={epoch} val NLL={val_loss:.6f}", flush=True)
        model.load_state_dict(states[dim])
        probabilities.append(predict_deep(model.eval(), xt[va], device))
    pc = p_classic[va]
    pd = np.mean(probabilities, axis=0)
    grid = np.linspace(0, 1, 21).round(2)
    curve = {f"{w:.2f}": int((((1 - w) * pc + w * pd).argmax(1) == y[va]).sum()) for w in grid}
    weight = float(max(curve, key=curve.get))
    bundle = {
        "mode": MODE, "seed": seed, "weight": weight, "deep": states,
        **{key: baseline[key] for key in CLASSIC_KEYS},
    }
    return bundle, {
        "mode": MODE, "members": selection, "T_validation_correct": curve,
        "T_validation_count": len(va), "T_training_count": len(tr), "weight": weight,
    }


def predict(bundle, aligned_deep, p_classic, device):
    if bundle["mode"] != MODE:
        raise ValueError("Checkpoint architecture does not match the corrected shared model")
    probabilities = {}
    for dim in DIMS:
        model = corrected_model_for(dim, device).eval()
        model.load_state_dict(bundle["deep"][dim])
        probabilities[f"d{dim}"] = predict_deep(model, aligned_deep, device)
    p_deep = np.mean([probabilities[f"d{dim}"] for dim in DIMS], axis=0)
    weight = bundle["weight"]
    return {
        "classic": p_classic, "deep": p_deep, "fusion": (1 - weight) * p_classic + weight * p_deep,
        **probabilities,
    }


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_hashes():
    paths = [
        Path(__file__), Path(__file__).with_name("consistent_shared_model.py"),
        Path(__file__).with_name("exp_optimizer_projection.py"),
        Path(__file__).with_name("reproduce_shared_fusion.py"),
        Path(__file__).with_name("exp_mixopt_d12.py"),
        ROOT / "preprocess/alignment.py", ROOT / "MAtt_baseline/utils/functions.py",
        *sorted((ROOT / "MAtt_baseline/mAtt").glob("*.py")),
        BASELINE / "shared_bundle_s42.pt", BASELINE / "E_predictions.npz",
        *(path for s in range(1, 10) for path in subject_paths(s)),
    ]
    return {str(path.resolve().relative_to(ROOT)): digest(path) for path in paths}


def write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=[42], required=True)
    parser.add_argument("--stage", choices=("train", "verify"), required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.stage == "train" and device != "cuda":
        raise RuntimeError("Train the two corrected members on the available GPU")
    checkpoint = OUT / "bundle_s42.pt"
    selection_file = OUT / "T_selection.json"
    result_file = OUT / "results.json"
    cache_file = OUT / "E_predictions.npz"
    if args.stage == "train" and any(p.exists() for p in
                                     (checkpoint, selection_file, result_file, cache_file)):
        raise FileExistsError("The corrected model's output already exists")
    baseline = torch.load(BASELINE / "shared_bundle_s42.pt", map_location="cpu", weights_only=True)
    hashes = source_hashes()
    if args.stage == "train":
        train, p_train, y_train, evaluation, p_evaluation = load_inputs(baseline)
        bundle, selection = train_members(args.seed, train, y_train, p_train, baseline, device)
        OUT.mkdir(parents=True, exist_ok=True)
        with checkpoint.open("xb") as stream:
            torch.save(bundle, stream)
        selection["source_sha256"] = hashes
        selection["bundle_sha256"] = digest(checkpoint)
        write_json(selection_file, selection)
    else:
        selection = json.loads(selection_file.read_text())
    assert hashes == selection["source_sha256"]
    assert digest(checkpoint) == selection["bundle_sha256"]
    bundle = torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert bundle["seed"] == args.seed and bundle["weight"] == selection["weight"]
    if args.stage == "verify":
        _, _, _, evaluation, p_evaluation = load_inputs(bundle)
    probabilities = predict(bundle, evaluation, p_evaluation, device)
    labels = evaluation_labels()
    with np.load(BASELINE / "E_predictions.npz") as old:
        np.testing.assert_array_equal(labels, old["labels"])
        np.testing.assert_allclose(probabilities["classic"], old["classic"], atol=1e-10, rtol=1e-10)
        diff = changes(probabilities["fusion"], old["fusion"], labels)
        at_old_weight = (1 - baseline["weight"]) * probabilities["classic"] + baseline["weight"] * probabilities["deep"]
    result = {
        "E": predictions_metrics(probabilities, labels),
        "T_selected_weight": selection["weight"],
        "fusion_vs_v25": diff,
        "at_v25_weight": predictions_metrics({"fusion": at_old_weight}, labels)["fusion"],
    }
    if args.stage == "train":
        with cache_file.open("xb") as stream:
            np.savez_compressed(stream, labels=labels, **probabilities)
        write_json(result_file, result)
    else:
        with np.load(cache_file) as cache:
            np.testing.assert_array_equal(labels, cache["labels"])
            for key, rows in probabilities.items():
                np.testing.assert_allclose(rows, cache[key], atol=1e-5, rtol=1e-4)
                np.testing.assert_array_equal(rows.argmax(1), cache[key].argmax(1))
        assert result == json.loads(result_file.read_text())
    print(args.stage, {key: item["correct"] for key, item in result["E"].items()},
          "weight", selection["weight"], flush=True)


if __name__ == "__main__":
    main()
