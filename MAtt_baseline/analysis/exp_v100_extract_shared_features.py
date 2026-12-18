"""Cache frozen v93 MAtt features and raw band-covariance features for v100 analyses."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat
import torch

from consistent_shared_model import KEPT, corrected_model_for
from exp_band_readout import BANDS, features as band_features, signals as band_signals
from exp_mixopt_d12 import DATA, SUBJ, apply_ea_to_numpy, logvec
from reproduce_shared_fusion import model_for


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "MAtt_baseline/results/v100_shared_features"
OLD = ROOT / "MAtt_baseline/results/shared_training_day"
MOTOR = ROOT / "MAtt_baseline/results/motor_training_day"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def triu_multiplicity(dimension):
    row, col = np.triu_indices(dimension)
    return np.where(row == col, 1.0, np.sqrt(2.0)).astype(np.float32)


@torch.inference_mode()
def extract_model(model, blocks, dimension, device):
    stages = {"input": [], "e2r": [], "tangent": []}
    probabilities = []
    multiplicity = triu_multiplicity(dimension)

    def record_e2r(_module, _inputs, covariances):
        batch, windows, size, _ = covariances.shape
        matrices = covariances.reshape(-1, size, size).cpu().numpy()
        stages["e2r"].append(logvec(matrices).reshape(batch, windows * size * (size + 1) // 2))

    hook = model.ract1.register_forward_hook(record_e2r)
    try:
        for block in blocks:
            tensor = torch.as_tensor(block, dtype=torch.float32, device=device)
            for batch in tensor.split(128):
                x = batch.unsqueeze(1)
                stages["input"].append(model._raw_cov_vec(x).cpu().numpy())
                feature = model.get_features(x)
                probabilities.append(model.linear(feature).softmax(1).cpu().numpy())
                weighted = feature.cpu().numpy().reshape(len(feature), -1, len(multiplicity))
                stages["tangent"].append((weighted * multiplicity).reshape(len(feature), -1))
    finally:
        hook.remove()
    return {key: np.concatenate(value).astype(np.float32) for key, value in stages.items()}, \
        np.concatenate(probabilities).astype(np.float32)


def load_d12_blocks(day, train_reference):
    key = "x_train" if day == "T" else "x_test"
    blocks = []
    for s, person in enumerate(SUBJ):
        path = DATA / f"BCIC_{person}_{day}.mat"
        raw = loadmat(path, variable_names=[key])[key].astype(float)
        blocks.append(apply_ea_to_numpy(raw, train_reference[s]).astype(np.float32))
    return blocks


def load_d18_blocks(day, reference):
    key = "x_train" if day == "T" else "x_test"
    blocks = []
    for s, person in enumerate(SUBJ):
        path = DATA / f"BCIC_{person}_{day}.mat"
        raw = loadmat(path, variable_names=[key])[key].astype(float)
        retained = raw[:, KEPT]
        retained -= retained.mean(axis=-1, keepdims=True)
        aligned = np.zeros_like(raw, dtype=np.float32)
        aligned[:, KEPT] = np.einsum("ij,bjt->bit", reference[s], retained)
        blocks.append(aligned)
    return blocks


def main(seed):
    assert seed == 42
    OUT.mkdir(parents=True, exist_ok=True)
    # Match the saved CPU replay probabilities exactly; extraction remains fast enough.
    device = "cpu"
    torch.set_num_threads(4)

    old_ckpt = torch.load(OLD / "T_shared_weights.pt", map_location="cpu", weights_only=False)
    motor_ckpt = torch.load(MOTOR / "T_weights.pt", map_location="cpu", weights_only=False)
    d12 = model_for(12, device).eval()
    d12.load_state_dict(old_ckpt["bundle"]["deep"][12])
    d18 = corrected_model_for(18, device).eval()
    d18.load_state_dict(motor_ckpt["bundle"]["deep"][18])

    split = np.load(OLD / "T_validation.npz")
    train, validation = split["train"], split["validation"]
    y_t = np.concatenate([
        loadmat(DATA / f"BCIC_{p}_T.mat", variable_names=["y_train"])["y_train"].ravel().astype(int)
        for p in SUBJ
    ])
    y_e = np.concatenate([
        loadmat(DATA / f"BCIC_{p}_E.mat", variable_names=["y_test"])["y_test"].ravel().astype(int)
        for p in SUBJ
    ])
    np.testing.assert_array_equal(y_t[validation], split["labels"])

    manifest = {
        "seed": seed,
        "device": device,
        "sources": {
            "shared_checkpoint": digest(OLD / "T_shared_weights.pt"),
            "motor_checkpoint": digest(MOTOR / "T_weights.pt"),
            "split": digest(OLD / "T_validation.npz"),
        },
        "verification": {},
    }
    for day, labels in (("T", y_t), ("E", y_e)):
        d12_blocks = load_d12_blocks(day, old_ckpt["train_reference"].numpy())
        d12_stages, d12_prob = extract_model(d12, d12_blocks, 12, device)
        d18_blocks = load_d18_blocks(day, motor_ckpt["reference"].numpy())
        d18_stages, d18_prob = extract_model(d18, d18_blocks, 18, device)
        if day == "T":
            np.testing.assert_allclose(d12_prob[validation], split["deep12"], atol=2e-5, rtol=2e-4)
            np.testing.assert_allclose(
                d18_prob[validation],
                np.load(MOTOR / "T.npz")["d18"],
                atol=2e-5,
                rtol=2e-4,
            )
            manifest["verification"]["T_d12_max_abs"] = float(
                np.max(np.abs(d12_prob[validation] - split["deep12"]))
            )
            manifest["verification"]["T_d18_max_abs"] = float(
                np.max(np.abs(d18_prob[validation] - np.load(MOTOR / "T.npz")["d18"]))
            )
        else:
            np.testing.assert_allclose(
                d18_prob, np.load(MOTOR / "E.npz")["d18"], atol=2e-5, rtol=2e-4
            )
            manifest["verification"]["E_d18_max_abs"] = float(
                np.max(np.abs(d18_prob - np.load(MOTOR / "E.npz")["d18"]))
            )

        blocks = band_signals(day)
        bands = np.stack([
            band_features(blocks, band)[:, 1:].reshape(len(labels), -1)
            for band in BANDS
        ]).astype(np.float32)
        np.savez_compressed(
            OUT / f"features_{day}.npz",
            labels=labels.astype(np.int64),
            train=train.astype(np.int64),
            validation=validation.astype(np.int64),
            d12_input=d12_stages["input"],
            d12_e2r=d12_stages["e2r"],
            d12_tangent=d12_stages["tangent"],
            d12_prob=d12_prob,
            d18_tangent=d18_stages["tangent"],
            d18_prob=d18_prob,
            bands=bands,
            band_frequencies=np.asarray(BANDS, dtype=np.int16),
        )
        manifest["verification"][day] = {
            **manifest["verification"].get(day, {}),
            "d12_prob_shape": list(d12_prob.shape),
            "d12_input_shape": list(d12_stages["input"].shape),
            "d12_e2r_shape": list(d12_stages["e2r"].shape),
            "d12_tangent_shape": list(d12_stages["tangent"].shape),
            "d18_tangent_shape": list(d18_stages["tangent"].shape),
            "bands_shape": list(bands.shape),
        }
        print(day, manifest["verification"][day], flush=True)

    with (OUT / "manifest.json").open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", required=True, type=int, choices=[42])
    main(parser.parse_args().seed)
