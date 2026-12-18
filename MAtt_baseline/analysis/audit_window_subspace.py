"""Decompose the original IV-2a window correction. Both days are development data."""
import argparse
from itertools import permutations
from pathlib import Path

import numpy as np
import torch
from scipy.io import loadmat
from scipy.special import softmax

from audit_shared_training_day import (DATA, PEOPLE, SUBJ, apply_ea_to_numpy, extract,
                                       fit_feature, model_for)
from exp_matched_adaptation import BAND, OLD, OUT as CAL, STAGE, labels, read, source_hash, write

OUT = CAL.parent / "window_subspace"
MATCHED = CAL.parent / "matched_outcomes"


def split_directions(raw, own, pooled):
    # Project each person's four directions onto the other eight people's
    # mean contrasts, or onto all their contrasts for the wider control.
    parts = {}
    for name, rank in (("mean", 3), ("all", 24)):
        inside = np.empty_like(own)
        for i in range(9):
            others = np.delete(raw, i, axis=0)
            basis = others.mean(0) if name == "mean" else others.reshape(32, -1)
            _, s, v = np.linalg.svd(basis, full_matrices=False)
            assert (s > s[0] * 1e-10).sum() == rank
            v = v[:rank]
            inside[i] = (own[i] @ v.T) @ v
            np.testing.assert_allclose((own[i] - inside[i]) @ v.T, 0, atol=1e-10)
            np.testing.assert_allclose(pooled[i] @ v.T @ v, pooled[i], atol=1e-10)
        parts[name] = inside
    return parts


def difference(y, people, old, new):
    delta = (new.argmax(1) == y).astype(int) - (old.argmax(1) == y)
    return dict(fixed=int((delta > 0).sum()), lost=int((delta < 0).sum()), net=int(delta.sum()),
                by_person=[int(delta[people == i].sum()) for i in range(9)],
                by_class=[int(delta[y == c].sum()) for c in range(4)])


def measure(scores, y, people):
    # Correct-class score minus the mean of the other three. Give each
    # person and task equal weight even on the unbalanced T validation set.
    margin = (4 * scores[np.arange(len(y)), y] - scores.sum(1)) / 3
    per = np.array([[margin[(people == i) & (y == c)].mean() for c in range(4)]
                    for i in range(9)])
    return dict(margin=float(per.mean()), by_person=per.mean(1).tolist(),
                by_class=per.mean(0).tolist(), correct=int((scores.argmax(1) == y).sum()))


def compare_choices(scores, shared, calibrated, y, people):
    # Define agreement using the two window votes alone, before consulting labels.
    group, own = [scores[k].argmax(1) for k in ("other8", "own")]
    split = group != own
    rows = {}
    for name, use in (("agree", ~split), ("disagree", split),
                      ("group_only_right", split & (group == y)),
                      ("own_only_right", split & (own == y)),
                      ("neither_right", split & (own != y) & (group != y))):
        row = dict(n=int(use.sum()), changes=difference(y[use], people[use], shared[use],
                                                        calibrated[use]))
        for label, pred in (("shared", shared), ("calibrated", calibrated)):
            top = pred.argmax(1)
            row[label] = dict(group=int((use & (top == group)).sum()),
                              own=int((use & (top == own)).sum()),
                              correct=int((use & (top == y)).sum()))
        rows[name] = row
    return rows


def main(seed):
    torch.set_num_threads(4)
    split = np.load(OLD / "T_validation.npz")
    train, val = split["train"], split["validation"]
    np.testing.assert_array_equal(np.r_[val, train], np.random.default_rng(seed).permutation(2592))
    manifest = read(STAGE / "selection.json")
    weights = OLD / "T_shared_weights.pt"
    assert source_hash(weights) == manifest["checkpoint"]
    ckpt = torch.load(weights, weights_only=False, map_location="cpu")
    model = model_for(12, "cpu").eval()
    model.load_state_dict(ckpt["bundle"]["deep"][12])
    config = read(CAL / "selection.json")
    coeff = config["shared_calibration"]["bank"]
    hashes = read(CAL.parent / "calibration_sources/results.json")["inputs"]
    for file, digest in hashes.items():
        assert source_hash(CAL.parent / file) == digest
    results = dict(seed=seed, inputs=hashes, checkpoint=manifest["checkpoint"],
                   script=source_hash(Path(__file__)), coefficients=coeff,
                   scope="Exploratory. T train defines both subspaces. Original coefficients "
                         "selected on T validation. No retraining or refitting. E previously examined.")
    for day, key in (("T", "x_train"), ("E", "x_test")):
        blocks = []
        for person, ref in zip(SUBJ, ckpt["train_reference"]):
            path = DATA / f"BCIC_{person}_{day}.mat"
            assert source_hash(path) == manifest["inputs"][path.name]
            raw = loadmat(path, variable_names=[key])[key].astype(float)
            blocks.append(apply_ea_to_numpy(raw, ref.numpy()).astype("f"))
        x = extract(model, blocks)[0]["e2r"]
        rows = val if day == "T" else np.arange(2592)
        people = PEOPLE[rows]
        matched, stage, band = [np.load(folder / f"{day}.npz") for folder in (MATCHED, STAGE, BAND)]
        for bundle in (matched, stage, band):
            np.testing.assert_array_equal(bundle["index"], rows)
        if day == "T":
            raw, center, directions, scale = fit_feature(x, labels(day), train)
            own = directions["own"]
            parts = split_directions(raw, own, directions["other8"])
        z = (x[rows] - center[people]) / scale[people, None]
        scores = {k: np.einsum("nd,ncd->nc", z, v[people])
                  for k, v in {**directions, **parts}.items()}
        for k in directions:
            np.testing.assert_allclose(scores[k], stage["e2r_" + k], atol=1e-6, rtol=0)
        # Equation (30): keep p, the seven personal band terms and all nine
        # coefficients unchanged. Only the window term is decomposed.
        base = coeff[0] * np.log(matched["shared"].clip(1e-12))
        for b, h in enumerate(coeff[2:]):
            base += h * np.log(band[f"own_{b}"].clip(1e-12))
        logits = base + coeff[1] * scores["own"]
        np.testing.assert_allclose(softmax(logits, axis=1), matched["calibrated"], atol=1e-7)
        np.testing.assert_array_equal(logits.argmax(1), matched["calibrated"].argmax(1))
        y = labels(day)[rows]
        np.testing.assert_array_equal(y, matched["labels"])
        result = {k: measure(scores[k], y, people) for k in directions}
        result["choices"] = compare_choices(scores, matched["shared"], logits, y, people)
        result["full_correct"] = int((logits.argmax(1) == y).sum())
        result["no_window_to_full"] = difference(y, people, base, logits)
        for k, part in parts.items():
            inside = scores[k]
            outside = scores["own"] - inside
            rms = np.sqrt((part ** 2).sum(2).mean(1))
            kept = base + coeff[1] * inside
            # Match the RMS length of the original four directions. Also
            # preserve lengths exactly while reassigning the outside terms.
            scaled = base + coeff[1] * inside / rms[people, None]
            permuted = [int(((kept + coeff[1] * outside[:, perm]).argmax(1) == y).sum())
                        for perm in permutations(range(4))]
            assert permuted[0] == result["full_correct"]
            result[k] = dict(inside=measure(inside, y, people), outside=measure(outside, y, people),
                             inside_to_full=difference(y, people, kept, logits),
                             scaled_to_full=difference(y, people, scaled, logits),
                             correct_by_permutation=permuted)
            scores[k + "_outside"] = outside
            scores[k + "_calibration"] = kept
            scores[k + "_scaled"] = scaled
        results[day] = result
        print(day, result)
        with (OUT / f"{day}.npz").open("xb") as fp:
            np.savez_compressed(fp, index=rows, labels=y, base=base, logits=logits, **scores)
    write(OUT / "results.json", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=[42], required=True)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    main(args.seed)
