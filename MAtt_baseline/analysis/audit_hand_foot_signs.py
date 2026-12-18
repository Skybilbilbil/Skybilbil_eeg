"""Audit hand-laterality and foot-tongue sign corrections on fixed shared predictions."""
import argparse
from pathlib import Path

import numpy as np
from scipy.special import softmax
from scipy.stats import binomtest

from exp_central_power_profiles import (OLD, OUT as PROFILES, gain, labels, score, source_hash,
                                        write)

OUT = PROFILES.parent / "hand_foot_signs"
CLASS_NAMES = ("left_hand", "right_hand", "feet", "tongue")
PAIRS = {
    # feature = C4-C3 relative beta; first class right hand, second class left hand.
    "hand": dict(classes=(1, 0)),
    # feature = local Cz beta; first class feet, second class tongue.
    "foot": dict(classes=(2, 3)),
}


def features(day):
    block = np.load(PROFILES / f"{day}.npz")
    # Repo channel order is fixed and verified by audit_sensor_band_contrasts.
    from mAtt.mAtt import BCI2A_CHANNELS
    c3, c4 = BCI2A_CHANNELS.index("C3"), BCI2A_CHANNELS.index("C4")
    cz_local, beta = ("C3", "Cz", "C4").index("Cz"), 1
    assert (BCI2A_CHANNELS[c3], BCI2A_CHANNELS[c4]) == ("C3", "C4")
    assert ("C3", "Cz", "C4")[cz_local] == "Cz"
    hand = block["relative"][:, c4, beta] - block["relative"][:, c3, beta]
    foot = block["local"][:, cz_local, beta]
    return block, hand, foot


def subject_parameters(x, rows, y, first, second):
    center, sd, difference = [], [], []
    for subject in range(9):
        group = rows[rows // 288 == subject]
        center.append(x[group].mean())
        sd.append(x[group].std())
        difference.append(x[group[y[group] == first]].mean()
                          - x[group[y[group] == second]].mean())
    center, sd, difference = map(np.asarray, (center, sd, difference))
    assert np.all(sd > 0) and np.all(difference != 0)
    return center, sd, difference


def correction(z, direction, first, second):
    """Add g*z*direction to one class and its negative to the paired class."""
    q = np.zeros((len(z), 4))
    q[:, first], q[:, second] = .5 * z * direction, -.5 * z * direction
    return q


def summarize(y, people, base, pred, seed, pair_names):
    report = score(y, people, base, pred, seed)
    base_confusion = np.bincount(
        y * 4 + base.argmax(1), minlength=16).reshape(4, 4)
    corrected, new_wrong = report["counts"][1:]
    p_value = 1.0 if corrected + new_wrong == 0 else float(
        binomtest(corrected, corrected + new_wrong, .5).pvalue)
    pair_confusion = {}
    for name in pair_names:
        first, second = PAIRS[name]["classes"]
        confusion = np.asarray(report["confusion"])
        pair_confusion[name] = dict(
            baseline=dict(first_to_second=int(base_confusion[first, second]),
                          second_to_first=int(base_confusion[second, first]),
                          total=int(base_confusion[first, second]
                                    + base_confusion[second, first])),
            corrected=dict(first_to_second=int(confusion[first, second]),
                           second_to_first=int(confusion[second, first]),
                           total=int(confusion[first, second] + confusion[second, first])))
    by_subject = []
    for subject, values in enumerate(report["by_subject"]):
        correct, fixed, broken = map(int, values)
        by_subject.append(dict(subject=subject + 1, correct=correct, corrected=fixed,
                               new_wrong=broken, net=fixed - broken))
    by_class = []
    for label, values in enumerate(report["by_class"]):
        correct, fixed, broken = map(int, values)
        by_class.append(dict(label=CLASS_NAMES[label], correct=correct, corrected=fixed,
                             new_wrong=broken, net=fixed - broken))
    return dict(
        accuracy=float(report["acc"]), kappa=float(report["kappa"]), nll=float(report["nll"]),
        correct=int(report["counts"][0]), corrected=int(corrected),
        new_wrong=int(new_wrong), net=int(corrected - new_wrong),
        mcnemar_exact_p=p_value,
        paired_person_95_pp=report.get("paired_person_95_pp"),
        by_subject=by_subject, by_class=by_class, pair_mutual=pair_confusion)


def paired(a, b, y, people):
    ah, bh = a.argmax(1) == y, b.argmax(1) == y
    a_only = int((ah & ~bh).sum())
    b_only = int((bh & ~ah).sum())
    delta = np.asarray([int((ah[people == s] & ~bh[people == s]).sum()
                            - (bh[people == s] & ~ah[people == s]).sum())
                        for s in range(9)])
    return dict(a_only=a_only, b_only=b_only, net_a_minus_b=a_only - b_only,
                mcnemar_exact_p=1.0 if a_only + b_only == 0 else float(
                    binomtest(a_only, a_only + b_only, .5).pvalue),
                by_subject_delta=delta.tolist())


def day_predictions(day, rows, block, y, params):
    ids = rows // 288
    logp = np.log(block["shared"].clip(1e-12))
    _, hand, foot = features(day)
    values = dict(index=rows, labels=y, subject=ids + 1, shared=block["shared"])
    corrections = {}
    for name, cfg in PAIRS.items():
        first, second = cfg["classes"]
        center = np.asarray(params[name]["center"])
        sd = np.asarray(params[name]["sd"])
        direction = np.asarray(params[name]["direction"])
        x = hand if name == "hand" else foot
        z = (x[rows] - center[ids]) / sd[ids]
        own_sign = direction[ids]
        other_sign = np.asarray(params[name]["other8_direction"])[ids]
        q = {
            "own": correction(z, own_sign, first, second),
            "other8": correction(z, other_sign, first, second),
            "positive": correction(z, 1.0, first, second),
            "negative": correction(z, -1.0, first, second),
            "reverse": correction(z, -own_sign, first, second),
        }
        corrections[name] = q
        g = params[name]["gains"]["own"]
        values[f"{name}_own"] = softmax(logp + g * q["own"], axis=1)
        values[f"{name}_other8_fixed"] = softmax(logp + g * q["other8"], axis=1)
        values[f"{name}_other8_refit"] = softmax(
            logp + params[name]["gains"]["other8"] * q["other8"], axis=1)
        values[f"{name}_positive_fixed"] = softmax(logp + g * q["positive"], axis=1)
        values[f"{name}_positive_refit"] = softmax(
            logp + params[name]["gains"]["positive"] * q["positive"], axis=1)
        values[f"{name}_negative_fixed"] = softmax(logp + g * q["negative"], axis=1)
        values[f"{name}_negative_refit"] = softmax(
            logp + params[name]["gains"]["negative"] * q["negative"], axis=1)
        values[f"{name}_reverse"] = softmax(logp + g * q["reverse"], axis=1)
        values[f"{name}_zero"] = block["shared"]
        values[f"{name}_z"] = z
        values[f"{name}_own_direction"] = own_sign
        values[f"{name}_other8_direction"] = other_sign
        values[f"{name}_own_increment"] = g * q["own"]
    values["combined_own"] = softmax(
        logp + params["hand"]["gains"]["own"] * corrections["hand"]["own"]
        + params["foot"]["gains"]["own"] * corrections["foot"]["own"], axis=1)
    return values


def main(seed):
    OUT.mkdir(exist_ok=True)
    split = np.load(OLD / "T_validation.npz")
    tr, va = split["train"], split["validation"]
    np.testing.assert_array_equal(np.r_[va, tr], np.random.default_rng(seed).permutation(2592))
    t_block, t_hand, t_foot = features("T")
    e_block, e_hand, e_foot = features("E")
    yt, ye = labels("T"), labels("E")
    np.testing.assert_array_equal(yt[va], split["labels"])
    np.testing.assert_array_equal(t_block["index"], va)
    np.testing.assert_array_equal(e_block["index"], np.arange(2592))
    params = {}
    for name, (x, first, second) in {
            "hand": (t_hand, 1, 0), "foot": (t_foot, 2, 3)}.items():
        center, sd, difference = subject_parameters(x, tr, yt, first, second)
        direction = np.sign(difference)
        other8 = (difference.sum() - difference) / 8
        other8_direction = np.sign(other8)
        ids = va // 288
        z = (x[va] - center[ids]) / sd[ids]
        q = {key: correction(z, values[ids], first, second)
             for key, values in dict(own=direction, other8=other8_direction,
                                     positive=np.ones(9), negative=-np.ones(9)).items()}
        lp = np.log(t_block["shared"].clip(1e-12))
        params[name] = dict(
            center=center.tolist(), sd=sd.tolist(), difference=difference.tolist(),
            direction=direction.tolist(), other8_difference=other8.tolist(),
            other8_direction=other8_direction.tolist(),
            gains={key: gain(lp, q[key], yt[va]) for key in q})
    t = day_predictions("T", va, t_block, yt[va], params)
    with (OUT / "T.npz").open("xb") as fp:
        np.savez_compressed(fp, **t)

    e = day_predictions("E", np.arange(2592), e_block, ye, params)
    with (OUT / "E.npz").open("xb") as fp:
        np.savez_compressed(fp, **e)

    for name in PAIRS:
        first, second = PAIRS[name]["classes"]
        x = e_hand if name == "hand" else e_foot
        e_diff = np.asarray([
            x[(ye == first) & (np.arange(2592) // 288 == s)].mean()
            - x[(ye == second) & (np.arange(2592) // 288 == s)].mean() for s in range(9)])
        params[name]["e_diagnostic_difference"] = e_diff.tolist()
        params[name]["e_diagnostic_direction"] = np.sign(e_diff).tolist()
        params[name]["same_sign_subjects"] = int(
            np.sum(np.sign(e_diff) == np.asarray(params[name]["direction"])))

    results = dict(
        seed=seed,
        scope="Post hoc IV-2a development audit on previously examined T and E. "
              "Fixed carries from central_power_profiles; T-train signs and scales, "
              "T-validation scalar gains only. E is descriptive diagnosis, not independent validation.",
        feature_definitions=dict(
            hand="relative log beta C4-C3; signed class contrast right_hand-left_hand",
            foot="local log beta at Cz; signed class contrast feet-tongue"),
        sources=dict(
            script=source_hash(Path(__file__)),
            T=source_hash(PROFILES / "T.npz"),
            E=source_hash(PROFILES / "E.npz"),
            profiles_frozen=source_hash(PROFILES / "frozen.json"),
            validation_split=source_hash(OLD / "T_validation.npz")),
        parameters=params)
    for day, values in (("T", t), ("E", e)):
        y, people = values["labels"], values["subject"] - 1
        base = values["shared"]
        day_result = dict(baseline=summarize(y, people, base, base, seed, tuple(PAIRS)))
        for key, pred in values.items():
            if key in ("index", "labels", "subject", "shared") or key.endswith(
                    ("_z", "_direction", "_increment")):
                continue
            names = tuple(name for name in PAIRS if key.startswith(name + "_"))
            if key == "combined_own":
                names = tuple(PAIRS)
            day_result[key] = summarize(y, people, base, pred, seed, names)
        day_result["paired_arm_contrasts"] = {
            "hand_own_vs_foot_own": paired(values["hand_own"], values["foot_own"], y, people),
            "hand_own_vs_other8_refit": paired(
                values["hand_own"], values["hand_other8_refit"], y, people),
            "foot_own_vs_other8_refit": paired(
                values["foot_own"], values["foot_other8_refit"], y, people),
            "combined_vs_hand_own": paired(
                values["combined_own"], values["hand_own"], y, people),
            "combined_vs_foot_own": paired(
                values["combined_own"], values["foot_own"], y, people),
        }
        results[day] = day_result

    assert results["T"]["hand_own"]["correct"] == 302, results["T"]["hand_own"]
    assert results["T"]["foot_own"]["correct"] == 300, results["T"]["foot_own"]
    assert results["E"]["hand_own"]["correct"] == 1757, results["E"]["hand_own"]
    assert results["E"]["foot_own"]["correct"] == 1791, results["E"]["foot_own"]
    assert results["E"]["combined_own"]["correct"] == 1784, results["E"]["combined_own"]
    old = results["E"]["foot_own"]
    assert (old["corrected"], old["new_wrong"]) == (69, 37), old
    results["verification"] = dict(
        expected_correct=dict(T=dict(hand=302, foot=300),
                              E=dict(hand=1757, foot=1791, combined=1784)),
        old_cz_corrected_new_wrong=[69, 37],
        reproduced=(old["corrected"], old["new_wrong"]) == (69, 37))
    write(OUT / "results.json", results)
    for day in ("T", "E"):
        for key in ("hand_own", "foot_own", "combined_own"):
            value = results[day][key]
            print(day, key, value["corrected"], value["new_wrong"], value["net"],
                  value["mcnemar_exact_p"], flush=True)
    print("same-sign cross-day", {name: params[name]["same_sign_subjects"] for name in PAIRS},
          flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=[42], required=True)
    main(parser.parse_args().seed)
