"""Do raw-channel templates add to the frozen window correction? Development data only."""
import argparse
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import mne
import numpy as np
from scipy.io import loadmat
from scipy.optimize import minimize_scalar
from scipy.special import softmax

from audit_mounting_sites import DATA, FS, TASK, SUBJECTS
from audit_stage_transfer import OUT as STAGE, OLD, metrics
from finalize_measurement_decoder import covariance_view, predict, source_hash

OUT = STAGE.parent / "direct_stage_fusion"
RAW = STAGE.parent / "erd_measurement_contribution" / "iv2a_results.json"
ARCHIVE = STAGE.parents[3] / "EEG_Data/BCI_IIa/BCICIV_2a_gdf.zip"
TRUTH = STAGE.parent / "erd_same_session_fit/true_labels.zip"
ARMS = ("own", "shared", "donor")


def read(path):
    return json.loads(path.read_text())


def save(name, obj):
    with (OUT / name).open("x") as fp:
        json.dump(obj, fp, indent=2, allow_nan=False)


def signals(day):
    hashes = read(RAW)["config"]["inputs"][day]
    features = []
    with TemporaryDirectory() as folder, ZipFile(ARCHIVE) as files:
        for i, subject in enumerate(SUBJECTS, 1):
            path = Path(files.extract(f"A{i:02d}{day}.gdf", folder))
            assert source_hash(path) == hashes[subject]
            raw = mne.io.read_raw_gdf(path, verbose="ERROR")
            events, codes = mne.events_from_annotations(raw, verbose="ERROR")
            starts = events[events[:, 2] == codes["768"], 0]
            assert raw.info["sfreq"] == FS and len(starts) == 288
            offsets = np.arange(round(TASK[0]*FS), round(TASK[1]*FS))
            task = raw.get_data(picks=np.arange(22))[:, starts[:, None]+offsets].transpose(1, 0, 2)
            features.append(covariance_view(task, list(range(22)), "ordered_two"))
    return features


def labels(day):
    key = "y_train" if day == "T" else "y_test"
    values = []
    with ZipFile(TRUTH) as official:
        for i, subject in enumerate(SUBJECTS, 1):
            path = DATA / f"BCIC_{subject}_{day}.mat"
            assert source_hash(path) == read(STAGE/"selection.json")["inputs"][path.name]
            y = loadmat(path, variable_names=[key])[key].ravel().astype(int)
            mat = io.BytesIO(official.read(f"A{i:02d}{day}.mat"))
            np.testing.assert_array_equal(y, loadmat(mat)["classlabel"].ravel()-1)
            values.append(y)
    return np.concatenate(values)


def loss(y, p):
    return -np.log(p[np.arange(len(y)), y].clip(1e-15)).mean()


def combine(day, rows, train, targets, held, selection, y=None):
    archive = STAGE / f"{day}.npz"
    assert source_hash(archive) == read(STAGE/"selection.json")[day]
    stage = np.load(archive)
    np.testing.assert_array_equal(rows, stage["index"])
    np.testing.assert_array_equal(rows // 288, stage["people"])
    base = softmax(np.log(stage["fusion"].clip(1e-12)) + stage["e2r_own"], axis=1)
    scores = predict(train, targets, held, "shrink_half")
    predictions = {"base": base}
    for arm in ARMS:
        # Distances are means over coordinates. Scale the Gaussian log score on T.
        logits = -0.5 * held[0].shape[1] * np.concatenate(scores[arm])[rows]
        if day == "T":
            res = minimize_scalar(lambda a: loss(y, softmax(np.exp(a)*logits, axis=1)),
                                  bounds=(-6, 3), method="bounded")
            assert res.success
            scale = np.exp(res.x)
            direct = softmax(scale*logits, axis=1)
            weight = min(np.linspace(0, 1, 21), key=lambda w: loss(y, (1-w)*base + w*direct))
            selection[arm] = dict(scale=scale, weight=weight)
        # Compare both identical coefficients and equal validation budgets.
        for key in ("own", arm) if arm != "own" else ("own",):
            params = selection[key]
            w = params["weight"]
            direct = softmax(params["scale"]*logits, axis=1)
            name = arm if key == arm else arm + "_fixed"
            predictions[name] = (1-w)*base + w*direct
        predictions["direct_"+arm] = direct
    with (OUT / f"{day}.npz").open("xb") as fp:
        np.savez_compressed(fp, index=rows, **predictions)
    return predictions


def main(seed):
    OUT.mkdir(exist_ok=True)
    split = np.load(OLD/"T_validation.npz")
    idx, val = split["train"], split["validation"]
    full = np.arange(2592)
    np.testing.assert_array_equal(np.sort(np.r_[idx,val]), full)
    assert read(STAGE/"selection.json")["choice_by_T_accuracy_then_nll"] == "e2r_own_1.0"
    t, yt = signals("T"), labels("T")
    np.testing.assert_array_equal(yt[val], split["labels"])
    groups = [idx[idx//288 == i] for i in range(9)]
    train = [x[g % 288] for x,g in zip(t,groups)]
    targets = [yt[g] for g in groups]
    selection = dict(seed=seed, scope="development only, previously examined T and E",
                     scale="T NLL, log scale [-6,3]", weight="T NLL on 0:0.05:1",
                     stage=source_hash(STAGE/"selection.json"), split=source_hash(OLD/"T_validation.npz"),
                     inputs=read(RAW)["config"]["inputs"], script=source_hash(Path(__file__)))
    t_pred = combine("T", val, train, targets, t, selection, yt[val])
    save("selection.json", selection)
    print({k:selection[k] for k in ARMS}, flush=True)
    e_pred = combine("E", full, train, targets, signals("E"), read(OUT/"selection.json"))
    save("frozen.json", {k:source_hash(OUT/k) for k in ("selection.json","T.npz","E.npz")})
    ye = labels("E")
    np.testing.assert_array_equal(np.bincount(ye), [648]*4)
    draws = np.random.default_rng(seed).integers(9, size=(10000,9))
    results = {}
    for day, rows, y, pred in (("T", val, yt[val], t_pred), ("E", full, ye, e_pred)):
        results[day] = {}
        for name,p in pred.items():
            np.testing.assert_allclose(p.sum(1), 1)
            m = metrics(y, rows//288, pred["base"], p)
            if day == "E":
                net = np.array([fixed-new for _,fixed,new in m["by_subject"]])
                m["net_by_subject"] = net.tolist()
                m["paired_subject_bootstrap_95_pp"] = np.percentile(
                    net[draws].mean(1)*100/288, [2.5,97.5]).tolist()
            print(day, name, m["counts"], round(m["acc"]*100,2), round(m["nll"],4),
                  m.get("net_by_subject",""))
            results[day][name] = m
        assert results[day]["base"]["counts"][0] == (278 if day=="T" else 1738)
    save("results.json",results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,required=True,choices=[42])
    main(parser.parse_args().seed)
