"""Replay the frozen T-only shared model. Both evaluation sets are development data."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.io import loadmat
from scipy.special import softmax

from audit_shared_training_day import (ARMS, CLASSES, DATA, GAINS, OUT as OLD, PEOPLE,
                                       SUBJ, apply_ea_to_numpy, extract, fit_feature,
                                       model_for, predict_fusion, sha256)

OUT = OLD.parent / "stage_transfer"


def predict():
    archive = np.load(OLD / "T_validation.npz")
    train, val = archive["train"], archive["validation"]
    assert not np.intersect1d(train, val).size
    config = json.loads((OLD / "results.json").read_text())
    path = OLD / "T_shared_weights.pt"
    assert config["checkpoint_sha256"] == sha256(path)
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    bundle = ckpt["bundle"]
    model = model_for(12, "cpu").eval()
    model.load_state_dict(bundle["deep"][12])
    manifest = dict(checkpoint=config["checkpoint_sha256"], inputs={}, classes=CLASSES,
                    gain_grid=GAINS, seed=42, script=sha256(Path(__file__)),
                    scope="development only, previous use of both T validation and E")
    params = {}
    for day, key in (("T", "train"), ("E", "test")):
        arrays, labels = [], []
        for s, person in enumerate(SUBJ):
            path = DATA / f"BCIC_{person}_{day}.mat"
            manifest["inputs"][path.name] = sha256(path)
            if day == "T":
                assert manifest["inputs"][path.name] == config["source_sha256"][path.name]
            raw = loadmat(path, variable_names=["x_" + key] + (["y_train"] if day == "T" else []))
            if day == "T":
                labels.append(raw["y_train"].ravel().astype(int))
            x = raw["x_" + key].astype(float)
            arrays.append(apply_ea_to_numpy(x, ckpt["train_reference"][s].numpy()).astype("f"))
        stages, _ = extract(model, arrays)
        rows = val if day == "T" else np.arange(len(PEOPLE))
        p = predict_fusion(bundle, np.concatenate(arrays)[rows], "cpu")
        p["people"] = PEOPLE[rows]
        p["index"] = rows
        if day == "T":
            y = np.concatenate(labels)
            np.testing.assert_array_equal(y[val], archive["labels"])
            for name in ("fusion", "classic", "deep"):
                np.testing.assert_allclose(p[name], archive[name], atol=2e-5)
                np.testing.assert_array_equal(p[name].argmax(1), archive[name].argmax(1))
            # Reuse exact saved T probabilities for comparability.
            p["fusion"] = archive["fusion"]
        for name, x in stages.items():
            if day == "T":
                params[name] = fit_feature(x, y, train)[1:]
            center, directions, scale = params[name]
            ids = PEOPLE[rows]
            for arm in ARMS:
                tag = f"{name}_{arm}"
                score = np.einsum("nd,ncd->nc", x[rows]-center[ids], directions[arm][ids])/scale[ids, None]
                if day == "T":
                    np.testing.assert_allclose(score, archive[tag + "_score"], atol=1e-5)
                p[tag] = score
        with (OUT / f"{day}.npz").open("xb") as fp:
            np.savez_compressed(fp, **p)
        manifest[day] = sha256(OUT / f"{day}.npz")
    return manifest, y[val]


def metrics(y, people, base, probs):
    old, pred = base.argmax(1), probs.argmax(1)
    hit = pred == y
    conf = np.bincount(y * 4 + pred, minlength=16).reshape(4, 4)
    pe = (conf.sum(0) / len(y)) @ (conf.sum(1) / len(y))
    loss = -np.log(probs[np.arange(len(y)), y])
    def counts(use):
        return [int(hit[use].sum()), int((hit & (old != y) & use).sum()),
                int((~hit & (old == y) & use).sum())]
    return dict(acc=hit.mean(), kappa=(hit.mean()-pe)/(1-pe), nll=loss.mean(), confusion=conf.tolist(),
                counts=counts(np.ones(len(y), bool)), by_class=[counts(y == c) for c in range(4)],
                by_subject=[counts(people == i) for i in range(9)],
                acc_by_subject=[hit[people == i].mean() for i in range(9)])


def evaluate(day, y):
    p = np.load(OUT / f"{day}.npz")
    base = p["fusion"]
    logp = np.log(base.clip(1e-12))
    arms = {k: p[k] for k in ("classic", "deep", "fusion")}
    for gain in GAINS:
        # Confidence-only comparison preserves the original argmax.
        arms[f"power_{gain}"] = softmax((1+gain)*logp, axis=1)
        for stage in ("input", "e2r", "tangent"):
            for source in ARMS:
                key = f"{stage}_{source}"
                arms[f"{key}_{gain}"] = softmax(logp+gain*p[key], axis=1)
    out = {k: metrics(y, p["people"], base, v) for k, v in arms.items()}
    if day == "T":
        for g in GAINS:
            np.testing.assert_allclose(arms[f"e2r_own_{g}"],
                                       np.load(OLD / "T_validation.npz")[f"calibrated_own_{g:g}"], atol=1e-5)
    for k,v in out.items():
        if "own" in k or k == "fusion":
            print(day,k,v["counts"],round(100*v["acc"],2),round(v["nll"],4), flush=True)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", required=True, type=int, choices=[42])
    parser.parse_args()
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True)
    manifest, labels = predict()
    t = evaluate("T", labels)
    candidates = [k for k in t if "_own_" in k or k == "fusion"]
    choice = min(candidates, key=lambda k: (-t[k]["acc"],t[k]["nll"]))
    manifest["choice_by_T_accuracy_then_nll"] = choice
    (OUT / "selection.json").write_text(json.dumps(manifest, indent=2))
    e = np.concatenate([loadmat(DATA/f"BCIC_{s}_E.mat", variable_names=["y_test"])["y_test"].ravel()
                        for s in SUBJ]).astype(int)
    assert np.all(np.bincount(e)==648)
    results = {"T":t, "E":evaluate("E",e)}
    with (OUT/"results.json").open("x") as fp:
        json.dump(results, fp, indent=2, allow_nan=False)
