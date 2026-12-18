"""Independent reconstruction of archived IV-2a 128 Hz beta scores (development only)."""

import argparse
import json
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.io import loadmat
from scipy.optimize import brentq
from scipy.special import softmax

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
DATA = ROOT.parent / "saved_data/matt_official_data/data/BCICIV_2a_mat"


def measure(day):
    relative, local, labels = [], [], []
    tag = "train" if day == "T" else "test"
    with ZipFile(RES / "erd_same_session_fit/true_labels.zip") as truth:
        for s in range(1, 10):
            mat = loadmat(DATA / f"BCIC_S{s:02}_{day}.mat")
            y = loadmat(BytesIO(truth.read(f"A{s:02}{day}.mat")))["classlabel"].ravel() - 1
            np.testing.assert_array_equal(y, mat[f"y_{tag}"].ravel())
            labels.append(y)
            x = mat[f"x_{tag}"][:, :, 124:562].astype(float)
            # Cz minus FCz, CPz, C1 and C2 mean. All indices zero-based.
            cz = x[:, 9] - x[:, [3, 15, 8, 10]].mean(1)
            # Independent Welch calculation with periodic Hann, 128 samples, 64 hop.
            block = np.concatenate([x, cz[:, None]], axis=1)
            frame = np.lib.stride_tricks.sliding_window_view(block, 128, axis=-1)[:, :, ::64]
            window = np.hanning(129)[:-1]
            fft = np.fft.rfft(window * (frame - frame.mean(-1, keepdims=True)))
            psd = (abs(fft[..., 13:31]) ** 2).mean(-2) * 2 / (128 * (window @ window))
            logpower = np.log(psd[..., 1:-1].sum(-1) + 0.5 * (psd[..., 0] + psd[..., -1]))
            relative.append(logpower[:, :22] - logpower[:, :22].mean(-1, keepdims=True))
            local.append(logpower[:, 22])
    x, c, y = map(np.concatenate, (relative, local, labels))
    old = np.load(RES / f"central_power_profiles/{day}.npz")
    np.testing.assert_allclose(x, old["relative"][:, :, 1], atol=1e-10, rtol=0)
    np.testing.assert_allclose(c, old["local"][:, 1, 1], atol=1e-10, rtol=0)
    return x, c, y.astype(int)


def gain(base, z, y):
    # Convex validation NLL. Solve its derivative instead of minimizing the loss.
    def deriv(g):
        p = softmax(np.log(base.clip(1e-12)) + g * z, axis=1)
        return ((p * z).sum(1) - z[np.arange(y.size), y]).mean()

    if deriv(0) >= 0:
        return 0.0
    if deriv(3) <= 0:
        return 3.0
    return brentq(deriv, 0, 3)


def main(seed):
    va, tr = np.split(np.random.default_rng(seed).permutation(2592), [388])
    split = np.load(RES / "shared_training_day/T_validation.npz")
    for i, k in ((va, "validation"), (tr, "train")):
        np.testing.assert_array_equal(i, split[k])
    print("day variant correct corrected new_errors net_by_person E_person_bootstrap_95pp")
    groups = [tr[tr // 288 == s] for s in range(9)]
    signs, scales, gains = {}, {}, {}
    for day, rows in (("T", va), ("E", np.arange(2592))):
        x, c, labels = measure(day)
        y, s = labels[rows], rows // 288
        orig = np.load(RES / f"matched_outcomes/{day}.npz")
        b = np.load(RES / f"central_power_profiles/{day}.npz")
        p, q = orig["shared"], orig["calibrated"]
        for l, r in (
            (rows, orig["index"]),
            (rows, b["index"]),
            (y, orig["labels"]),
            (p, b["shared"]),
            (q, b["personal"]),
        ):
            np.testing.assert_array_equal(l, r)
        hands = np.load(RES / f"hand_foot_signs/{day}.npz")
        maps_file = np.load(RES / f"beta_maps/{day}.npz")
        for archive in (hands, maps_file):
            np.testing.assert_array_equal(archive["index"], rows)
            np.testing.assert_array_equal(archive["labels"], y)
        hand_stats = json.loads((RES / "hand_foot_signs/results.json").read_text())[day]
        map_stats = json.loads((RES / "beta_maps/results.json").read_text())["results"][day]

        def check(tag, base, prob, maps=False):
            archive, stats = (maps_file, map_stats) if maps else (hands, hand_stats)
            saved = archive["prob_" + tag if maps else tag]
            # Bounded minimization and the likelihood derivative give slightly different gains.
            np.testing.assert_allclose(prob, saved, atol=1e-5, rtol=0)
            old, new = base.argmax(1), prob.argmax(1)
            np.testing.assert_array_equal(new, saved.argmax(1))
            delta = (new == y).astype(int) - (old == y)

            def counts(idx, entry):
                result = [
                    entry[k] for k in ("correct", "corrected", "new_errors" if maps else "new_wrong", "net")
                ]
                assert result == [
                    (new[idx] == y[idx]).sum(),
                    (delta[idx] > 0).sum(),
                    (delta[idx] < 0).sum(),
                    delta[idx].sum(),
                ], tag

            data = stats[tag]
            counts(slice(None), data)
            for key, grouping in (("subject", s), ("class", y)):
                for i, entry in enumerate(data[("per_" if maps else "by_") + key]):
                    counts(grouping == i, entry)
            if not maps:
                for pair, pair_data in data["pair_mutual"].items():
                    i, j = (1, 0) if pair == "hand" else (2, 3)
                    for kind, pred in (("baseline", old), ("corrected", new)):
                        assert pair_data[kind]["first_to_second"] == sum((y == i) & (pred == j))
                        assert pair_data[kind]["second_to_first"] == sum((y == j) & (pred == i))
            person = np.bincount(s, delta, minlength=9).astype(int)
            ci = ""
            if day == "E":
                draws = np.random.default_rng(seed).choice(person, (10000, 9)).mean(1) / 288 * 100
                ci = np.percentile(draws, [2.5, 97.5]).round(2)
            print(day, tag, (new == y).sum(), (delta > 0).sum(), (delta < 0).sum(), person, ci)

        for name in ("hand", "foot"):
            check(name + "_zero", p, p)
        np.testing.assert_array_equal(
            hands["foot_own"], np.load(RES / f"cz_direction/{day}.npz")["local_shared_own"]
        )
        shifts = {}
        for name, feat, a, d in [("hand", x[:, 11] - x[:, 7], 1, 0), ("foot", c, 2, 3)]:
            if day == "T":
                scales[name] = np.array([(feat[g].mean(), feat[g].std()) for g in groups])
                delta = np.array(
                    [feat[g[labels[g] == a]].mean() - feat[g[labels[g] == d]].mean() for g in groups]
                )
                signs[name] = dict(
                    own=np.sign(delta),
                    other8=np.sign(delta.sum() - delta),
                    positive=np.ones(9),
                    negative=-np.ones(9),
                    reverse=-np.sign(delta),
                )
            else:
                means = np.array(
                    [[feat[(labels == k) & (s == i)].mean() for k in (a, d)] for i in range(9)]
                )
                print(name, "T/E signs", signs[name]["own"], np.sign(means[:, 0] - means[:, 1]))
            mu, sd = scales[name][s].T
            z = np.outer((feat[rows] - mu) / sd, (np.eye(4)[a] - np.eye(4)[d]) / 2)
            for key, direction in signs[name].items():
                score = z * direction[s, None]
                if day == "T":
                    if key != "reverse":
                        gains[name, key] = gain(p, score, y)

                if key == "own":
                    shifts[name] = score * gains[name, key]
                for mode in (("own", key) if key not in ("own", "reverse") else ("own",)):
                    prob = softmax(np.log(p) + score * gains[name, mode], axis=1)
                    tag = name + "_" + key
                    if key not in ("own", "reverse"):
                        tag += "_fixed" if mode == "own" else "_refit"
                    check(tag, p, prob)
        check("combined_own", p, softmax(np.log(p) + sum(shifts.values()), axis=1))

        def class_means(indices):
            return np.array([[x[g[labels[g] == k]].mean(0) for k in range(4)] for g in indices])

        if day == "T":
            m = class_means(groups)
            center = m.mean(1)
            own = m - center[:, None]
            sources = {"own": own, "other8": (own.sum(0) - own) / 8, "donor": np.roll(own, -1, axis=0)}
            # The two successive own-map RMS divisors reduce to this one divisor.
            scale = np.array(
                [np.mean(((x[g] - center[i]) @ own[i].T) ** 2) ** 0.5 for i, g in enumerate(groups)]
            )
        else:
            me = class_means(np.split(rows, 9))
            me -= me.mean(1, keepdims=True)

            def unit(a):
                return a / np.linalg.norm(a, axis=2, keepdims=True)

            cross = np.einsum("ict,jct->ijc", unit(own), unit(me))
            cos = json.loads((RES / "beta_maps/results.json").read_text())["cross_day_cosine"]
            for source, mask in [("own", np.eye(9, dtype=bool)), ("other8", ~np.eye(9, dtype=bool))]:
                values = cross[mask].mean(0)
                np.testing.assert_allclose(values, cos[source + "_mean_by_class"], atol=1e-10, rtol=0)
                print("cosine", source, values)
        for source, maps in sources.items():
            score = np.sum((x[rows] - center[s])[:, None] * maps[s], axis=2) / scale[s, None]
            for name, base in [("shared", p), ("personal", q)]:
                if day == "T":
                    gains[name, source] = gain(base, score, y)

                for mode in (("",) if source == "own" else ("_same", "_refit")):
                    key = name + "_" + source + mode
                    g = gains[name, "own" if mode == "_same" else source]
                    prob = softmax(np.log(base) + g * score, axis=1)
                    check(key, base, prob, maps=True)
            np.testing.assert_allclose(score, maps_file["score_" + source], rtol=0, atol=1e-10)
        for name, base in [("shared", p), ("personal", q)]:
            check(name + "_base", base, base, maps=True)
        # Keep the two references in the paper separate.
        terms = np.load(RES / f"personal_terms/{day}.npz")
        np.testing.assert_array_equal(terms["index"], rows)
        np.testing.assert_array_equal(terms["refit_own_own"].argmax(1), q.argmax(1))
        for name, base in [("shared", p), ("other8", terms["refit_others_others"])]:
            diff = (q.argmax(1) == y).astype(int) - (base.argmax(1) == y)
            print(
                day,
                name,
                "to Q",
                sum(diff > 0),
                sum(diff < 0),
                diff.sum(),
                np.bincount(s, diff).astype(int),
            )
    print("PASS: 31 arms per day, all predictions and paired counts matched.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=[42], required=True)
    main(parser.parse_args().seed)
