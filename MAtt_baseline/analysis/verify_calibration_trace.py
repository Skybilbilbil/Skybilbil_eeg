"""Reconcile individual score decompositions with archived IV-2a predictions (development only)."""

import argparse
from pathlib import Path

import numpy as np
from scipy.special import softmax

from exp_matched_adaptation import BAND, OLD, OUT as CAL, STAGE, labels, read, write, source_hash
from mAtt.mAtt import BCI2A_CHANNELS

ROOT = CAL.parent
OUT = ROOT / "calibration_trace"
CASES = [(447, 3), (1789, 3), (1243, 0)]  # E: S02 #160, S07 #62, S05 #92. Feet vs rival.


def load_day(name, day, rows):
    block = np.load(ROOT / name / f"{day}.npz")
    np.testing.assert_array_equal(block["index"], rows)
    return block


def changes(y, old, new):
    diff = (new.argmax(1) == y).astype(int) - (old.argmax(1) == y)
    return [int((diff > 0).sum()), int((diff < 0).sum()), int(diff.sum())]


def main(seed):
    va, tr = np.split(np.random.default_rng(seed).permutation(2592), [388])
    split = np.load(OLD / "T_validation.npz")
    np.testing.assert_array_equal(tr, split["train"])
    np.testing.assert_array_equal(va, split["validation"])
    w = np.array(read(CAL / "selection.json")["shared_calibration"]["bank"])
    bands = read(BAND / "selection.json")["bands"]
    report = dict(
        seed=seed,
        bands=bands,
        sites=BCI2A_CHANNELS,
        cases={},
        scope="T/E development. Weighted score differences, no refitting. "
        "Ablations remove a term only. Coordinate allocations are descriptive, not electrode removals.",
    )
    for day, rows in [("T", va), ("E", np.arange(2592))]:
        m, p, b, s, local, h, win, co = [
            load_day(name, day, rows)
            for name in (
                "matched_outcomes",
                "personal_terms",
                BAND.name,
                STAGE.name,
                "local_beta_input",
                "hand_foot_signs",
                "calibration_windows",
                "calibration_coordinates",
            )
        ]
        y = m["labels"]
        for block in (local, h, win, co):
            np.testing.assert_array_equal(y, block["labels"])
        shared = w[0] * np.log(m["shared"])
        window = w[1] * s["e2r_own"]
        bank = np.stack([v * np.log(b[f"own_{i}"].clip(1e-12)) for i, v in enumerate(w[2:])], axis=1)
        logits = shared + window + bank.sum(1)

        def check(z, expected):
            np.testing.assert_allclose(softmax(z, axis=1), expected, atol=2e-6, rtol=0)
            np.testing.assert_array_equal(z.argmax(1), expected.argmax(1))

        check(shared + window, p["windows"])
        check(shared + bank.sum(1), p["bands"])
        check(logits, m["calibrated"])
        check(logits, p["own_own"])
        windows = win["parts"].astype(float)
        coords = co["parts"].astype(float)
        assert windows.shape == (len(rows), 4, 4) and coords.shape == (len(rows), 7, 2, 22, 4)
        np.testing.assert_allclose(windows.sum(1), window, atol=1e-6, rtol=0)
        band_total = coords.sum((2, 3))
        # Within-band normalization adds constants common to all four classes.
        err = band_total - bank
        np.testing.assert_allclose(err - err.mean(2, keepdims=True), 0, atol=1e-6)
        check(shared + windows.sum(1) + band_total.sum(1), m["calibrated"])
        for site in ("C3", "Cz", "C4"):
            check(logits + local[site + "_delta"], local[site])
        lift = local["Cz_delta"][:, 3] - local["Cz_delta"][:, 2]
        same = lift * h["foot_z"] * h["foot_own_direction"] > 0
        np.testing.assert_array_equal(y, labels(day)[rows])
        row = dict(
            shared_to_joint=changes(y, shared, logits),
            avg_to_joint=changes(y, p["refit_others_others"], logits),
            normalized_Cz_to_joint=changes(y, local["Cz"], logits),
            sign_agreement_by_subject=np.bincount(rows[same] // 288, minlength=9).tolist(),
            n_by_subject=np.bincount(rows // 288).tolist(),
        )
        for name, parts in [("windows", windows), ("bands", bank)]:
            row[name + "_restore"] = [
                changes(y, logits - part, logits) for part in parts.transpose(1, 0, 2)
            ]
        for name, data in [
            ("drop_windows", p["bands"]),
            ("drop_bands", p["windows"]),
            ("replace_windows", p["refit_others_own"]),
            ("replace_bands", p["refit_own_others"]),
        ]:
            row[name + "_to_joint"] = changes(y, data, logits)
        report[day] = row
        print(day, row)
        if day == "E":
            for i, rival in CASES:

                def gap(x):
                    return (x[i, ..., 2] - x[i, ..., rival]).tolist()

                def without(parts):
                    return (logits[i] - parts[i]).argmax(-1).tolist()

                key = f"S{i//288+1:02}_{i%288+1}"
                assert y[i] == (3 if i == 1789 else 2)
                entry = dict(
                    index=i,
                    rival=rival,
                    label=int(y[i]),
                    shared=gap(shared),
                    window=gap(window),
                    band=gap(bank.sum(1)),
                    joint=gap(logits),
                    windows=gap(windows),
                    bands=gap(bank),
                    band_halves=gap(coords.sum(3)),
                    site_totals=gap(coords.sum((1, 2))),
                    site_beta=gap(coords[:, 2].sum(1)),
                    local_z=float(h["foot_z"][i]),
                    Cz_normalized=gap(logits + local["Cz_delta"]),
                    without_windows_one_at_a_time=without(windows),
                    without_bands_one_at_a_time=without(bank),
                    cz_prediction=int(local["Cz"][i].argmax()),
                    decisions={k: int(p[k][i].argmax()) for k in p.files if k != "index"},
                )
                report["cases"][key] = entry
                print(
                    key,
                    "shared, windows, bands, total:",
                    gap(shared),
                    gap(window),
                    gap(bank.sum(1)),
                    gap(logits),
                )
    report["hashes"] = {
        str(f.relative_to(ROOT.parent)): source_hash(f)
        for f in [Path(__file__), CAL / "selection.json", BAND / "selection.json"]
        + [
            ROOT / name / f"{day}.npz"
            for name in (
                "matched_outcomes",
                "personal_terms",
                BAND.name,
                STAGE.name,
                "local_beta_input",
                "hand_foot_signs",
                "calibration_windows",
                "calibration_coordinates",
            )
            for day in "TE"
        ]
    }
    write(OUT / "results.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=[42], required=True)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    main(args.seed)
