"""IV-2a: which task contrasts add to a fixed shared classifier for known users?"""
import argparse
from pathlib import Path

import numpy as np
from scipy.special import softmax

from audit_calibration_sources import MATCHED, OUT as SOURCES
from exp_matched_adaptation import (BAND, OLD, OUT as CAL, STAGE, labels, logfit,
                                    read, score, source_hash, write)

OUT = CAL.parent / "personal_terms"


def main(seed):
    hashes = read(SOURCES / "results.json")["inputs"]
    for file, digest in hashes.items():
        assert source_hash(CAL.parent / file) == digest
    split = np.load(OLD / "T_validation.npz")
    np.testing.assert_array_equal(np.r_[split["validation"], split["train"]],
                                  np.random.default_rng(seed).permutation(2592))
    weights = np.array(read(CAL / "selection.json")["shared_calibration"]["bank"])
    fit = {}
    report = dict(inputs=hashes, seed=seed, original=weights.tolist(), script=source_hash(Path(__file__)),
                  scope="Exploratory matched-user comparison. T validation coefficients only. "
                        "No individual networks. E previously used for development.")
    OUT.mkdir(exist_ok=True)
    for day in ("T", "E"):
        rows = split["validation"] if day == "T" else np.arange(2592)
        m, s, b = [np.load(root / f"{day}.npz") for root in (MATCHED, STAGE, BAND)]
        for block in (m, s, b):
            np.testing.assert_array_equal(rows, block["index"])
        p = m["shared"]
        lp = np.log(p.clip(1e-12))
        q = s["e2r_own"]
        bank = {source: np.stack([np.log(b[f"{source}_{j}"].clip(1e-12))
                                 for j in range(7)], axis=-1) for source in ("own", "others")}

        # Eq. (30), deleting one term without changing any remaining coefficient.
        preds = dict(shared=p, windows=softmax(weights[0]*lp + weights[1]*q, axis=1),
                     bands=softmax(weights[0]*lp + bank["own"] @ weights[2:], axis=1))
        # Independently change the source of each contrast. Recipient-specific
        # centering, distance scales, trial order and classifier remain fixed.
        for wsource, direction in (("own", q), ("others", s["e2r_other8"])):
            for bsource, r in bank.items():
                name = f"{wsource}_{bsource}"
                x = np.concatenate([lp[..., None], direction[..., None], r], axis=-1)
                if day == "T":
                    fit[name] = logfit(x, split["labels"])
                preds[name] = softmax(x @ weights, axis=1)
                preds["refit_" + name] = softmax(x @ fit[name], axis=1)
        if day == "T":
            write(OUT / "coefficients.json", fit)
        for name in ("own_own", "refit_own_own"):
            np.testing.assert_allclose(preds[name], m["calibrated"], atol=1e-7, rtol=0)
            np.testing.assert_array_equal(preds[name].argmax(1), m["calibrated"].argmax(1))
        with (OUT / f"{day}.npz").open("xb") as fp:
            np.savez_compressed(fp, index=rows, **preds)
        y = labels(day)[rows]
        np.testing.assert_array_equal(y, m["labels"])
        if day == "E":
            assert np.all(np.bincount((rows//288)*4 + y, minlength=36) == 72)
        report[day] = {}
        for name, prob in preds.items():
            rel = score(y, rows//288, p, prob, seed)
            restored = score(y, rows//288, prob, preds["own_own"], seed)
            report[day][name] = dict(vs_shared=rel, to_personal=restored)
            print(day, name, rel["counts"], restored["counts"], restored["net"])
    write(OUT / "results.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=[42], required=True)
    main(parser.parse_args().seed)
