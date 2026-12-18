"""IV-2a development comparison of task directions before individual-network fusion."""
import argparse
from pathlib import Path

import numpy as np
from scipy.special import softmax

from exp_matched_adaptation import (BAND, OLD, OUT as CAL, SOURCES, STAGE, labels,
                                    logfit, read, score, source_hash, write)

MATCHED = CAL.parent / "matched_outcomes"
OUT = CAL.parent / "calibration_sources"


def main(seed):
    OUT.mkdir(exist_ok=True)
    split = np.load(OLD / "T_validation.npz")
    np.testing.assert_array_equal(np.r_[split["validation"], split["train"]],
                                  np.random.default_rng(seed).permutation(2592))
    config = read(CAL / "selection.json")
    own = config["shared_calibration"]["bank"]
    refit, results = {}, {}
    inputs = {str(p.relative_to(OUT.parent)): source_hash(p)
              for p in (OLD / "T_validation.npz", CAL / "selection.json",
                        CAL / "E.npz", CAL / "T.npz")}
    for day in ("T", "E"):
        rows = split["validation"] if day == "T" else np.arange(2592)
        file = f"{day}.npz"
        for root in (MATCHED, BAND, STAGE):
            path = root / file
            inputs[str(path.relative_to(OUT.parent))] = source_hash(path)
            if root != MATCHED:
                assert source_hash(path) == config["inputs"][root.name][day]
        m, b, s, c = [np.load(root / file) for root in (MATCHED, BAND, STAGE, CAL)]
        for block in (m, b, s, c):
            np.testing.assert_array_equal(block["index"], rows)
        np.testing.assert_allclose(m["shared"], c["shared"])
        preds = {"shared": m["shared"]}
        for source in SOURCES:
            direction = "other8" if source == "others" else source
            # Equation (30): log p, one window score, seven log band probabilities.
            x = np.stack([np.log(m["shared"].clip(1e-12)), s["e2r_" + direction],
                          *[np.log(b[f"{source}_{j}"].clip(1e-12)) for j in range(7)]], axis=-1)
            if day == "T":
                refit[source] = logfit(x, split["labels"])
            preds["fixed_" + source] = softmax(x @ own, axis=1)
            preds["refit_" + source] = softmax(x @ refit[source], axis=1)
            np.testing.assert_allclose(preds["fixed_" + source], c[f"shared_{source}_bank"])
        np.testing.assert_allclose(preds["refit_own"], m["calibrated"], atol=1e-7)
        if day == "T":
            write(OUT / "coefficients.json", refit)
        with (OUT / file).open("xb") as fp:
            np.savez_compressed(fp, index=rows, **preds)
        y = labels(day)[rows]
        np.testing.assert_array_equal(y, m["labels"])
        results[day] = {}
        for name, p in preds.items():
            report = score(y, rows // 288, p, m["calibrated"], seed)
            results[day][name] = dict(correct=int((p.argmax(1) == y).sum()), to_own=report)
            print(day, name, results[day][name]["correct"], report["counts"], report["net"])
    write(OUT / "results.json", dict(seed=seed, inputs=inputs, results=results,
          script=source_hash(Path(__file__)), fit=source_hash(Path(__file__).with_name("exp_matched_adaptation.py")),
          scope="Post hoc IV-2a comparison. T validation refit of nine coefficients only. "
                "Band scales, shared model and features fixed. No individual network. E previously examined."))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=[42], required=True)
    main(parser.parse_args().seed)
