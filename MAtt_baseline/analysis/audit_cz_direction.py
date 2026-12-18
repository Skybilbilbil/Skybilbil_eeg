"""Post hoc IV-2a mechanism test: one sign from the task labels, no class templates at prediction."""
import argparse
from pathlib import Path

import numpy as np
from scipy.special import softmax

from exp_central_power_profiles import OLD, OUT as PROFILES, gain, labels, read, score, source_hash, write

OUT = PROFILES.parent / "cz_direction"


def main(seed):
    OUT.mkdir(exist_ok=True)
    frozen = read(PROFILES / "frozen.json")
    for k in ("T", "E"):
        assert source_hash(PROFILES / f"{k}.npz") == frozen[k]
    split = np.load(OLD / "T_validation.npz")
    tr, va = split["train"], split["validation"]
    np.testing.assert_array_equal(np.r_[va, tr], np.random.default_rng(seed).permutation(2592))
    yt = labels("T")
    t = np.load(PROFILES / "T.npz")
    params = dict(inputs=frozen, seed=seed, script=source_hash(Path(__file__)),
                  scope="Exploratory follow-up after seeing E. Same shared and calibrated predictions. "
                        "T-only sign, unlabelled subject scale and global validation gains.")
    # Subject mean and scale are estimated without reference to task or test data.
    for kind in ("local", "central"):
        x = t[kind][:, 1, 1]
        sets = [tr[tr//288 == s] for s in range(9)]
        center = np.array([x[g].mean() for g in sets])
        sd = np.array([x[g].std() for g in sets])
        differences = np.array([x[g[yt[g]==2]].mean()-x[g[yt[g]==3]].mean() for g in sets])
        direction = np.sign(differences)
        assert np.all(direction != 0)
        # Only the samples for estimating the sign are subsampled, not those for the backbone.
        rng = np.random.default_rng(seed)
        recovery = {}
        for n in (4, 20):
            rates = []
            for s, g in enumerate(sets):
                a, b = [x[g[yt[g]==j]] for j in (2, 3)]
                samples = np.array([rng.choice(a,n,replace=False).mean()-rng.choice(b,n,replace=False).mean()
                                    for _ in range(1000)])
                rates.append(float(np.mean(np.sign(samples)==direction[s])))
            recovery[n] = rates
        params[kind] = dict(center=center.tolist(), sd=sd.tolist(), difference=differences.tolist(),
                            direction=direction.tolist(), recovery=recovery, gains={})
    hashes = {}
    for day, rows in (("T", va), ("E", np.arange(2592))):
        b = np.load(PROFILES / f"{day}.npz")
        np.testing.assert_array_equal(b["index"], rows)
        ids = rows//288
        values = dict(index=rows)
        for kind in ("local", "central"):
            cfg = params[kind]
            z = (b[kind][rows,1,1]-np.array(cfg["center"])[ids])/np.array(cfg["sd"])[ids]
            sign = np.array(cfg["direction"])[ids]
            values[kind+"_z"] = z
            # +/- half adds exactly g*sign*z to log odds of feet vs tongue.
            for prior in ("shared", "personal"):
                lp = np.log(b[prior].clip(1e-12))
                for name, d in (("own",sign), ("positive",1.), ("negative",-1.), ("reverse",-sign)):
                    q = (z*d)[:,None] * np.array([0., 0., .5, -.5])
                    key = prior+"_"+name
                    if day=="T":
                        cfg["gains"][key] = gain(lp,q,yt[va])
                    for use in (name,"own") if name!="own" else ("own",):
                        g = cfg["gains"][prior+"_"+use]
                        tag = kind+"_"+key+("_fixed" if name!=use else "")
                        values[tag] = softmax(lp+g*q,axis=1)
        if day=="T":
            write(OUT / "selection.json", params)
        with (OUT / f"{day}.npz").open("xb") as fp:
            np.savez_compressed(fp, **values)
        hashes[day] = source_hash(OUT / f"{day}.npz")
    write(OUT / "frozen.json", dict(**hashes, selection=source_hash(OUT / "selection.json")))
    report = {}
    for day in ("T","E"):
        b = np.load(PROFILES / f"{day}.npz")
        a = np.load(OUT / f"{day}.npz")
        rows = a["index"]
        y = labels(day)[rows]
        report[day] = {}
        for k in a.files:
            if k=="index" or k.endswith("_z"):
                continue
            kind, prior = k.split("_")[:2]
            base, prob = b[prior],a[k]
            m = score(y,rows//288,base,prob,seed)
            report[day][k] = dict(vs_base=m, to_own=score(y,rows//288,prob,a[kind+"_"+prior+"_own"],seed))
            print(day,k,m["counts"],round(m["nll"],5),m["net"])
    write(OUT / "results.json",report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=[42], required=True)
    main(parser.parse_args().seed)
