"""IV-2a sensitivity of the frozen 13-30 Hz personal template term only."""

import argparse
from pathlib import Path

import numpy as np
from scipy.special import softmax

from exp_band_readout import BANDS, OUT as BAND, features, signals
from exp_central_power_profiles import BCI2A_CHANNELS, RINGS, SITES, OUT as POWER, band_log_power, spectra
from exp_matched_adaptation import OLD, OUT as CAL, labels, read, score, source_hash, write
from finalize_measurement_decoder import fit, measure_distance

OUT = BAND.parent / "local_beta_input"
BETA = BANDS.index((13, 30))


def adjust(x, site, ring, log_power, target):
    # Only the input copy for the beta template changes. The local voltage is
    # multiplied by exp((target - log_power)/2), keeping its waveform shape.
    neighbors = x[:, ring].mean(axis=1)
    local = x[:, site] - neighbors
    changed = x.copy()
    changed[:, site] = neighbors + local * np.exp(0.5 * (target - log_power))[:, None]
    check = band_log_power(*spectra(changed[:, site] - neighbors), 13, 30)
    np.testing.assert_allclose(check, target, atol=1e-10, rtol=0)
    return changed


def main(seed):
    split = np.load(OLD / "T_validation.npz")
    tr, va = split["train"], split["validation"]
    np.testing.assert_array_equal(np.r_[va, tr], np.random.default_rng(seed).permutation(2592))
    groups = [tr[tr // 288 == i] for i in range(9)]
    y_train = labels("T")
    params = read(BAND / "selection.json")
    assert params["bands"][BETA] == [13, 30]
    temperature = params["personal"][str(BETA)]
    weight = read(CAL / "selection.json")["shared_calibration"]["bank"][2 + BETA]
    report = dict(
        seed=seed,
        scope="Post hoc T/E development, one template band only. "
        "All other inputs, templates and coefficients frozen. Can change cross-covariances.",
        temperature=temperature,
        weight=weight,
        rings=dict(zip(SITES, RINGS)),
    )
    for day, rows in [("T", va), ("E", np.arange(2592))]:
        raw = signals(day)
        local = np.load(POWER / f"{day}.npz")["local"][:, :, 1]
        if day == "T":
            center = np.stack([local[g].mean(0) for g in groups])
            report["target_log_power"] = center.tolist()
            z = features(raw, BANDS[BETA])[:, 1:].reshape(2592, -1)
            background, templates, variance, factor = fit(
                [z[g] for g in groups], [y_train[g] for g in groups], "shrink_half"
            )
        matched = np.load(CAL.parent / f"matched_outcomes/{day}.npz")
        beta = np.load(BAND / f"{day}.npz")
        for archive in (matched, beta):
            np.testing.assert_array_equal(archive["index"], rows)
        y = matched["labels"]
        np.testing.assert_array_equal(y, labels(day)[rows])
        base, original = matched["calibrated"], beta[f"own_{BETA}"]
        saved = dict(index=rows, labels=y, original=base, beta=original)
        report[day] = {}
        for j, name in enumerate(("unchanged", *SITES)):
            if j:
                site = BCI2A_CHANNELS.index(name)
                ring = [BCI2A_CHANNELS.index(c) for c in RINGS[j - 1]]
                trial = [
                    adjust(x, site, ring, local[i * 288 : (i + 1) * 288, j - 1], center[i, j - 1])
                    for i, x in enumerate(raw)
                ]
            else:
                trial = raw
            h = features(trial, BANDS[BETA])[:, 1:].reshape(9, 288, -1)
            dist = np.concatenate(
                [
                    measure_distance(x, background[i], templates[i], variance[i], factor)[0]
                    for i, x in enumerate(h)
                ]
            )[rows]
            prob = softmax(-0.5 * h.shape[-1] * temperature * dist, axis=1)
            shift = weight * (np.log(prob.clip(1e-12)) - np.log(original.clip(1e-12)))
            pred = softmax(np.log(base) + shift, axis=1)
            if not j:
                np.testing.assert_allclose(prob, original, atol=1e-10, rtol=0)
                np.testing.assert_array_equal(base.argmax(1), pred.argmax(1))
            saved[name] = pred
            saved[name + "_delta"] = shift
            summary = score(y, rows // 288, base, pred, seed)
            summary["changed"] = int((base.argmax(1) != pred.argmax(1)).sum())
            report[day][name] = summary
            print(day, name, summary["counts"], summary["changed"], summary["net"])
            if day == "E":
                for i, rival in [(447, 3), (1789, 3), (1243, 0)]:
                    print(
                        i,
                        "feet minus rival shift",
                        shift[i, 2] - shift[i, rival],
                        "decision",
                        base[i].argmax(),
                        pred[i].argmax(),
                    )
        with (OUT / f"{day}.npz").open("xb") as f:
            np.savez_compressed(f, **saved)
    files = [Path(__file__), OLD / "T_validation.npz", CAL / "selection.json", BAND / "selection.json"]
    files += [d / f"{day}.npz" for d in (POWER, BAND, CAL.parent / "matched_outcomes", OUT) for day in "TE"]
    report["hashes"] = {str(f.relative_to(OUT.parents[1])): source_hash(f) for f in files}
    write(OUT / "results.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", required=True, type=int, choices=[42])
    args = parser.parse_args()
    OUT.mkdir()
    main(args.seed)
