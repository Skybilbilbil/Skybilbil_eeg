"""Examine individual power contrasts, their exact score increments and frequency controls."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np
from scipy.special import softmax

from exp_central_power_profiles import (MODEL, OLD, OUT as PROFILES, gain, labels, masks, read,
                                        score, source_hash, terms, write)

OUT = PROFILES.parent / "central_power_checks"
# Follow-up contrasts and examples identified after inspection of E.
CASES = (288+283, 6*288+244)


def main(seed):
    OUT.mkdir(exist_ok=True)
    frozen = read(PROFILES / "frozen.json")
    for name, path in zip(("T", "E", "selection"), ("T.npz", "E.npz", "selection.json")):
        assert source_hash(PROFILES / path) == frozen[name]
    settings = read(PROFILES / "selection.json")
    split = np.load(OLD / "T_validation.npz")
    np.testing.assert_array_equal(np.r_[split["validation"], split["train"]],
                                  np.random.default_rng(seed).permutation(2592))
    train = np.load(PROFILES / "T.npz")
    result = dict(script=source_hash(Path(__file__)), seed=seed, inputs=frozen,
                  scope="Follow-up on previously examined IV-2a days, no new test. "
                        "Cz contrasts, features and example trials examined post hoc.")
    for kind, prior in (("central", "personal"), ("local", "shared")):
        own = train[kind+"_own"]
        mask = masks(own)["strongest"]
        prefix = prior+"_"+kind+"_strongest_"
        g = settings["gains"][prefix+"own"]
        # Compare all common rhythm assignments (one band for each site).
        choices = {"".join(map(str, c)): np.broadcast_to(np.eye(2)[list(c)], mask.shape)
                   for c in product(range(2), repeat=3)}
        choices.update(own=mask, weak=1-mask)
        for i in range(1, 9):
            choices[f"shift{i}"] = np.roll(mask, -i, axis=0)
        fit = {}
        report = dict(gain=g, chosen=mask.argmax(-1).tolist(), fitted=fit)
        for day in ("T", "E"):
            b = np.load(PROFILES / f"{day}.npz")
            rows = b["index"]
            ids = rows//288
            y = labels(day)[rows]
            np.testing.assert_array_equal(rows, split["validation"] if day=="T" else np.arange(2592))
            p = b[prior]
            lp = np.log(p.clip(1e-12))
            x = b[kind][rows]
            sd = train[kind+"_sd"]
            z = (x-train[kind+"_center"][ids])/sd[ids]
            part = terms(z, own[ids])
            add = g * (part*mask[ids, None]).sum(-1)
            logits = lp + add.sum(-1)
            pred = softmax(logits, axis=1)
            np.testing.assert_allclose(pred, b[prefix+"own"], atol=1e-10)
            np.testing.assert_array_equal(pred.argmax(1), b[prefix+"own"].argmax(1))
            # Keep all entries fixed except for the specified contribution.
            controls = dict(base=p, full=pred, mean=b[prefix+"mean"], mean_fixed=b[prefix+"mean_fixed"])
            for j, site in enumerate(settings["sites"]):
                controls["drop_"+site] = softmax(logits-add[:, :, j], axis=1)
            for operation in ("equal", "reverse"):
                changed = own.copy()
                pair = own[:, 2:, 1, 1]
                changed[:, 2:, 1, 1] = pair.mean(axis=1, keepdims=True) if operation=="equal" else pair[:, ::-1]
                inc = g*(terms(z, changed[ids])*mask[ids, None]).sum(axis=(2, 3))
                controls[operation] = softmax(lp+inc, axis=1)
            # For each alternative, keep the user's own task means and scale.
            for key, option in choices.items():
                q = (part*option[ids, None]).sum(axis=(2, 3))
                if day == "T":
                    fit[key] = gain(lp, q, y)
                controls[key] = softmax(lp+fit[key]*q, axis=1)
                controls[key+"_fixed"] = softmax(lp+g*q, axis=1)
            np.testing.assert_allclose(fit["own"], g)
            compare = {k: score(y, ids, v, pred, seed) for k, v in controls.items()}
            report[day] = dict(to_full=compare, correct={k:int((v.argmax(1)==y).sum())
                                                        for k,v in controls.items()})
            print(kind, day, report[day]["correct"])
            with (OUT / f"{kind}_{day}.npz").open("xb") as fp:
                np.savez_compressed(fp, index=rows, z=z, add=add, **controls)
            if day == "T":
                continue
            # E labels only for description of completed predictions.
            means = np.stack([[z[(ids==i)&(y==j)].mean(0) for j in range(4)] for i in range(9)])
            contrasts = np.stack([v[:, 2, 1, 1]-v[:, 3, 1, 1] for v in (own, means)], axis=1)
            report["feet_minus_tongue"] = contrasts.tolist()
            report["feet_minus_tongue_db"] = (contrasts*sd[:, 1, 1, None]*10/np.log(10)).tolist()
            report["examples"] = []
            for j in CASES:
                turn = dict(person=int(ids[j])+1, trial=int(j%288)+1, truth=int(y[j]),
                            z=z[j, 1, 1].item(), initial=float(lp[j, 2]-lp[j, 3]),
                            increments=(add[j, 2]-add[j, 3]).tolist(),
                            final=float(logits[j, 2]-logits[j, 3]),
                            probabilities={k:controls[k][j].tolist() for k in
                                           ("base", "drop_Cz", "equal", "reverse", "full")})
                np.testing.assert_allclose(turn["initial"]+sum(turn["increments"]), turn["final"])
                report["examples"].append(turn)
            print(kind, "Cz beta", contrasts.round(3))
        result[kind] = report
    coeff = np.array(read(MODEL / "selection.json")["shared_calibration"]["bank"])
    assert settings["bands"][1][1:] == [13, 30]
    data = np.load(MODEL.parent / "band_readout" / "E.npz")
    np.testing.assert_array_equal(data["index"], rows)
    source = read(MODEL / "selection.json")["inputs"]["band_readout"]["E"]
    assert source_hash(MODEL.parent / "band_readout" / "E.npz") == source
    # How does the existing 13-30 Hz score vary with Cz power?
    beta = np.log(data["own_2"].clip(1e-12))*coeff[4]
    z = np.load(OUT / "central_E.npz")["z"][:, 1, 1]
    result["beta_association"] = []
    for i in range(9):
        sel = (ids==i) & (y>=2)
        assert sel.sum()==144
        result["beta_association"].append(float(np.corrcoef(z[sel], (beta[:, 2]-beta[:, 3])[sel])[0,1]))
    write(OUT / "results.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=[42], required=True)
    main(parser.parse_args().seed)
