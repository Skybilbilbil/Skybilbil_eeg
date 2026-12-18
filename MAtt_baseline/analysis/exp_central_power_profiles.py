"""IV-2a exploratory test of named central power measurements on fixed predictions."""
import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import softmax

from audit_sensor_band_contrasts import (BANDS, BCI2A_CHANNELS, OUT as SENSOR,
                                         band_log_power, relative, spectra)
from exp_band_readout import signals
from exp_matched_adaptation import OLD, OUT as MODEL, labels, loss, read, score, source_hash, write

OUT = MODEL.parent / "central_power_profiles"
SITES = ("C3", "Cz", "C4")
RINGS = (("FC3", "CP3", "C5", "C1"), ("FCz", "CPz", "C1", "C2"), ("FC4", "CP4", "C2", "C6"))


def power(day):
    sites = [BCI2A_CHANNELS.index(c) for c in SITES]
    rings = [[BCI2A_CHANNELS.index(c) for c in ring] for ring in RINGS]
    values = []
    for x in signals(day):
        # The spatial difference is taken on the signal, before the power spectrum.
        contrast = x[:, sites] - x[:, rings].mean(axis=2)
        f, psd = spectra(np.concatenate((x, contrast), axis=1))
        z = np.stack([band_log_power(f, psd, lo, hi) for _, lo, hi in BANDS], axis=-1)
        values.append(z)
    z = np.concatenate(values)
    orig = np.stack([relative(col) for col in z[:, :22].transpose(2, 0, 1)], axis=-1)
    return dict(relative=orig, central=orig[:, sites], local=z[:, 22:])


def profile(x, rows, y):
    # Estimate within-class scatter around the subject's own four class means.
    groups = rows // 288 * 4 + y[rows]
    means = np.stack([x[rows[groups == g]].mean(axis=0) for g in range(36)])
    residual = x[rows] - means[groups]
    sd = np.stack([residual[rows // 288 == s].std(axis=0) for s in range(9)])
    means = means.reshape(9, 4, -1, 2)
    center = means.mean(axis=1)
    return center, sd, (means - center[:, None]) / sd[:, None]


def masks(own):
    # Select one of the two rhythms per site from training contrasts alone.
    choose = np.eye(2)[np.square(own).mean(axis=1).argmax(axis=-1)]
    return dict(both=np.ones_like(choose), strongest=choose,
                mu=np.broadcast_to([1., 0.], choose.shape),
                beta=np.broadcast_to([0., 1.], choose.shape))


def terms(z, template):
    # Half negative squared distance, dropping the class-independent term.
    return (z[:, None] - template / 2) * template


def gain(logits, q, y):
    def objective(g):
        return loss(y, softmax(logits + g*q, axis=1))
    res = minimize_scalar(objective, bounds=(0, 3), method="bounded")
    assert res.success
    return float(min([0., res.x, 3.], key=objective))


def main(seed):
    OUT.mkdir(exist_ok=True)
    hashes = read(MODEL / "frozen.json")
    for name, digest in hashes.items():
        assert source_hash(MODEL / name) == digest
    split = np.load(OLD / "T_validation.npz")
    tr, va = split["train"], split["validation"]
    np.testing.assert_array_equal(np.r_[va, tr], np.random.default_rng(seed).permutation(2592))
    old = np.load(SENSOR / "class_maps.npz")
    np.testing.assert_array_equal(np.sort(tr), np.sort(old["training"]))
    yt = labels("T")
    np.testing.assert_array_equal(yt, old["labels_T"])
    selection = dict(seed=seed, script=source_hash(Path(__file__)), model=hashes,
                     maps=source_hash(SENSOR / "class_maps.npz"), split=source_hash(OLD / "T_validation.npz"),
                     sites=SITES, neighbors=RINGS, bands=BANDS, gains={},
                     scope="IV-2a development, same users. Previous E feedback. "
                           "T train profiles, T validation global gains. No separate networks.")
    parms, output = {}, {}
    for day, rows in (("T", va), ("E", np.arange(2592))):
        block = np.load(MODEL / f"{day}.npz")
        np.testing.assert_array_equal(block["index"], rows)
        base = {k: block[k] for k in ("shared", "personal")}
        people = rows // 288
        preds, arrays = dict(base), dict(index=rows)
        for kind, x in power(day).items():
            if day == "T":
                parms[kind] = profile(x, tr, yt)
            center, sd, own = parms[kind]
            if kind == "relative" and day == "T":
                original = np.stack([[old[f"{b}_T_S{s:02}"] for b, _, _ in BANDS]
                                     for s in range(1, 10)]).transpose(0, 2, 3, 1)
                np.testing.assert_allclose(own*sd[:, None], original, atol=1e-10)
            arrays[kind] = x
            if day == "T":
                for name, val in zip(("center", "sd", "own"), parms[kind]):
                    arrays[kind+"_"+name] = val
            z = (x[rows] - center[people]) / sd[people]
            sources = dict(own=own, mean=(own.sum(0) - own) / 8)
            if kind != "relative":
                sources.update({f"shift{i}": np.roll(own, -i, axis=0) for i in range(1, 9)})
            for maskname, mask in masks(own).items():
                if kind == "relative" and maskname != "both":
                    continue
                for source, template in sources.items():
                    if maskname != "both" and source not in ("own", "mean"):
                        continue
                    q = (terms(z, template[people]) * mask[people, None]).sum(axis=(2, 3))
                    for model, p in base.items():
                        prefix = f"{model}_{kind}_{maskname}_"
                        key = prefix + source
                        lp = np.log(p.clip(1e-12))
                        if day == "T":
                            selection["gains"][key] = gain(lp, q, yt[va])
                        for fit in ("own", source) if source != "own" else ("own",):
                            g = selection["gains"][prefix+fit]
                            suffix = "_fixed" if fit != source else ""
                            preds[key+suffix] = softmax(lp + g*q, axis=1)
        if day == "T":
            write(OUT / "selection.json", selection)
        with (OUT / f"{day}.npz").open("xb") as fp:
            np.savez_compressed(fp, **arrays, **preds)
        output[day] = source_hash(OUT / f"{day}.npz")
    write(OUT / "frozen.json", dict(**output, selection=source_hash(OUT / "selection.json")))
    results = {}
    for day in ("T", "E"):
        block = np.load(OUT / f"{day}.npz")
        rows = block["index"]
        y = labels(day)[rows]
        matched = np.load(MODEL.parent / "matched_outcomes" / f"{day}.npz")
        np.testing.assert_array_equal(y, matched["labels"])
        np.testing.assert_array_equal(rows, matched["index"])
        if day == "E":
            assert (np.bincount(rows//288*4 + y) == 72).all()
        results[day] = {}
        for key in preds:
            model = key.split("_")[0]
            p, new = block[model], block[key]
            entry = dict(vs_base=score(y, rows//288, p, new, seed))
            if key != model:
                mine = "_".join(key.split("_")[:3]) + "_own"
                entry["to_own"] = score(y, rows//288, new, block[mine], seed)
            results[day][key] = entry
            m = entry["vs_base"]
            print(day, key, m["counts"], round(m["nll"], 5), m["net"])
    write(OUT / "results.json", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=[42], required=True)
    main(parser.parse_args().seed)
