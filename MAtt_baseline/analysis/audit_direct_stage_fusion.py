"""Recount the paired predictions and repeat with the network's input alone."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.special import softmax

from exp_calibration_budget import coordinates, decode
from exp_direct_stage_fusion import (DATA, OLD, OUT as REF, STAGE, SUBJECTS, labels,
                                     metrics, read, source_hash)

OUT = REF.parent / "direct_stage_input"


def signals(day):
    key = "x_train" if day == "T" else "x_test"
    features = []
    for subject in SUBJECTS:
        path = DATA / f"BCIC_{subject}_{day}.mat"
        assert source_hash(path) == read(STAGE/"selection.json")["inputs"][path.name]
        x = loadmat(path, variable_names=[key])[key].astype(float)
        assert x.shape == (288,22,562)
        # Use the existing 438-point crop before EA, retaining the two ordered windows.
        features.append(coordinates(x[:,:,124:], list(range(22)), 128))
    return features


def save(filename, values):
    with (OUT/filename).open("x") as fp:
        json.dump(values, fp, indent=2, allow_nan=False)


def main(seed):
    OUT.mkdir(exist_ok=True)
    for name, digest in read(REF/"frozen.json").items():
        assert source_hash(REF/name) == digest
    params = read(REF/"selection.json")["own"]
    w = params["weight"]
    split = np.load(OLD/"T_validation.npz")
    idx, val = split["train"], split["validation"]
    np.testing.assert_array_equal(np.r_[val,idx], np.random.default_rng(seed).permutation(2592))
    yt, t = labels("T"), signals("T")
    groups = [idx[idx//288 == i] for i in range(9)]
    train = [x[g%288] for x,g in zip(t,groups)]
    targets = [yt[g] for g in groups]
    manifest = dict(seed=seed, script=source_hash(Path(__file__)), fixed=params,
                    selection=source_hash(REF/"selection.json"), input_samples=[124,562],
                    scope="post hoc controls, identical scale and weight, no refit on validation")
    for day, rows in (("T",val), ("E",np.arange(2592))):
        stage = np.load(STAGE/f"{day}.npz")
        ref = np.load(REF/f"{day}.npz")
        np.testing.assert_array_equal(rows, ref["index"])
        # Verify the earlier predictions via probability products instead of log sums.
        shared = stage["fusion"]
        base = shared*np.exp(stage["e2r_own"])
        base /= base.sum(1,keepdims=True)
        np.testing.assert_allclose(base, ref["base"], atol=1e-10)
        full = (1-w)*base + w*ref["direct_own"]
        np.testing.assert_allclose(full, ref["own"], atol=1e-10)
        held = t if day=="T" else signals(day)
        distance = decode(train, targets, held)[rows]
        direct = softmax(-0.5*train[0].shape[1]*params["scale"]*distance, axis=1)
        path = OUT/f"{day}.npz"
        with path.open("xb") as fp:
            np.savez_compressed(fp, shared=shared, base=base, full=full, direct128=direct,
                                full128=(1-w)*base+w*direct, no_stage128=(1-w)*shared+w*direct,
                                no_stage250=(1-w)*shared+w*ref["direct_own"])
        manifest[day] = source_hash(path)
    save("manifest.json",manifest)
    results = {}
    for day, y, people in (("T",yt[val],val//288),("E",labels("E"),np.arange(2592)//288)):
        pred = np.load(OUT/f"{day}.npz")
        results[day] = {}
        for name,p in pred.items():
            np.testing.assert_allclose(p.sum(1),1)
            m = metrics(y, people, pred["base"], p)
            hit = p.argmax(1)==y
            before = pred["base"].argmax(1)==y
            net = np.bincount(people,weights=hit.astype(int)-before.astype(int)).astype(int)
            m["net_by_subject"] = net.tolist()
            assert net.sum()==m["counts"][1]-m["counts"][2]
            if name=="full":
                assert m["counts"] == read(REF/"results.json")[day]["own"]["counts"]
            if day=="E":
                draws = np.random.default_rng(seed).choice(net,(10000,9))
                m["paired_subject_bootstrap_95_pp"] = np.quantile(
                    draws.mean(1)*100/288,[0.025,0.975]).tolist()
            results[day][name] = m
            print(day, name, m["counts"], round(100*m["acc"],2), net.tolist(), flush=True)
    save("results.json",results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,required=True,choices=[42])
    main(parser.parse_args().seed)
