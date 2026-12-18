"""Audit reproducible beta task maps as corrections to frozen shared probabilities."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import softmax

from audit_sensor_band_contrasts import BANDS


BASE = Path(__file__).resolve().parents[1]
CENTRAL = BASE / "results" / "central_power_profiles"
SENSOR = BASE / "results" / "sensor_band_contrasts"
MATCHED = BASE / "results" / "matched_adaptation"
OUTCOMES = BASE / "results" / "matched_outcomes"
OLD = BASE / "results" / "shared_training_day"
OUT = BASE / "results" / "beta_maps"
SOURCES = ("own", "other8", "donor")
CLASSES = ("left_hand", "right_hand", "feet", "tongue")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    assert not path.exists(), f"Refusing to overwrite {path}"
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def class_statistics(features, labels):
    means = np.stack([features[labels == c].mean(axis=0) for c in range(4)])
    center = means.mean(axis=0)
    return means - center, center


def cosine(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def nll(y, probabilities):
    return float(-np.log(np.maximum(probabilities[np.arange(len(y)), y], 1e-300)).mean())


def fit_gain(log_base, score, y):
    def objective(gain):
        return nll(y, softmax(log_base + gain * score, axis=1))

    result = minimize_scalar(objective, bounds=(0.0, 3.0), method="bounded")
    assert result.success
    return float(min((0.0, result.x, 3.0), key=objective))


def report(base, arm, y, people):
    base_ok = base.argmax(axis=1) == y
    arm_ok = arm.argmax(axis=1) == y
    corrected = ~base_ok & arm_ok
    new_errors = base_ok & ~arm_ok

    def counts(rows):
        return {
            "n": int(rows.sum()),
            "correct": int(arm_ok[rows].sum()),
            "corrected": int(corrected[rows].sum()),
            "new_errors": int(new_errors[rows].sum()),
            "net": int(corrected[rows].sum() - new_errors[rows].sum()),
        }

    return {
        "n": int(len(y)),
        "correct": int(arm_ok.sum()),
        "accuracy": float(arm_ok.mean()),
        "nll": nll(y, arm),
        "corrected": int(corrected.sum()),
        "new_errors": int(new_errors.sum()),
        "net": int(corrected.sum() - new_errors.sum()),
        "per_subject": [counts(people == subject) for subject in range(9)],
        "per_class": [counts(y == c) for c in range(4)],
        "per_subject_class": [
            [counts((people == subject) & (y == c)) for c in range(4)]
            for subject in range(9)
        ],
    }


def standardize(score, scale, rows):
    assert score.shape[0] == len(rows)
    return score / scale[rows // 288, None]


def day_scores(features, center, maps, rows):
    centered = features[rows] - center[rows // 288]
    output = {}
    for source in SOURCES:
        template = maps[source][rows // 288]
        output[source] = np.einsum(
            "nx,ncx->nc", centered, template, optimize=True
        )
    return output


def main(seed):
    beta = next(item for item in BANDS if item[0] == "beta")
    assert beta == ("beta", 13.0, 30.0)

    split = np.load(OLD / "T_validation.npz")
    train, validation = split["train"], split["validation"]
    y_validation = split["labels"]
    assert (len(train), len(validation)) == (2204, 388)
    assert np.array_equal(
        np.r_[validation, train], np.random.default_rng(seed).permutation(2592)
    )

    central_t = np.load(CENTRAL / "T.npz")
    assert np.array_equal(central_t["index"], validation)
    matched_t = np.load(MATCHED / "T.npz")
    assert np.array_equal(matched_t["index"], validation)
    np.testing.assert_allclose(central_t["shared"], matched_t["shared"], atol=0, rtol=0)
    np.testing.assert_allclose(central_t["personal"], matched_t["personal"], atol=0, rtol=0)

    sensor = np.load(SENSOR / "class_maps.npz")
    assert np.array_equal(sensor["training"], train)
    labels_t = sensor["labels_T"]
    np.testing.assert_array_equal(labels_t[validation], y_validation)
    beta_index = [name for name, _, _ in BANDS].index("beta")
    features_t = central_t["relative"][:, :, beta_index]

    raw = []
    centers = []
    for subject in range(9):
        rows = train[train // 288 == subject]
        centered, center = class_statistics(features_t[rows], labels_t[rows])
        assert np.linalg.norm(center) > 0
        raw.append(centered)
        centers.append(center)
        np.testing.assert_allclose(
            raw[-1], sensor[f"beta_T_S{subject + 1:02d}"], atol=1e-10, rtol=1e-10
        )
    raw = np.stack(raw)
    centers = np.stack(centers)

    # One RMS scale per target subject normalizes its four-map template set.
    norms = np.sqrt(np.mean(np.sum(raw**2, axis=-1), axis=-1))
    own = raw / norms[:, None, None]
    other8 = np.stack(
        [np.delete(raw, subject, axis=0).mean(axis=0) for subject in range(9)]
    ) / norms[:, None, None]
    donor = raw[np.roll(np.arange(9), -1)] / norms[:, None, None]
    templates = {"own": own, "other8": other8, "donor": donor}
    np.testing.assert_allclose(raw.sum(axis=1), 0.0, atol=1e-12)
    np.testing.assert_allclose(
        np.sqrt(np.mean(np.sum(own**2, axis=-1), axis=-1)), 1.0, atol=1e-12
    )

    train_scores = day_scores(features_t, centers, templates, train)
    scales = np.stack(
        [
            np.sqrt(np.mean(train_scores["own"][train // 288 == subject] ** 2))
            for subject in range(9)
        ]
    )
    assert np.all(scales > 0)
    score_t = {
        source: standardize(values, scales, validation)
        for source, values in day_scores(
            features_t, centers, templates, validation
        ).items()
    }

    base_t = {
        "shared": central_t["shared"].astype(np.float64),
        "personal": central_t["personal"].astype(np.float64),
    }
    gains = {}
    for base_name, base in base_t.items():
        log_base = np.log(np.maximum(base, 1e-12))
        own_gain = fit_gain(log_base, score_t["own"], y_validation)
        gains[base_name] = {
            "same": own_gain,
            "refit": {"own": own_gain},
        }
        for source in ("other8", "donor"):
            gains[base_name]["refit"][source] = fit_gain(
                log_base, score_t[source], y_validation
            )
    print("T gains", gains, flush=True)

    # Cross-day check after coefficient fitting; it does not change any arm.
    central_e = np.load(CENTRAL / "E.npz")
    matched_e = np.load(MATCHED / "E.npz")
    outcomes_e = np.load(OUTCOMES / "E.npz")
    rows_e = np.arange(2592)
    for block in (central_e, matched_e, outcomes_e):
        assert np.array_equal(block["index"], rows_e)
    np.testing.assert_allclose(central_e["shared"], matched_e["shared"], atol=0, rtol=0)
    np.testing.assert_allclose(central_e["personal"], matched_e["personal"], atol=0, rtol=0)
    labels_e = outcomes_e["labels"].astype(np.int64)
    features_e = central_e["relative"][:, :, beta_index]
    raw_e = []
    for subject in range(9):
        rows = rows_e[rows_e // 288 == subject]
        raw_e.append(class_statistics(features_e[rows], labels_e[rows])[0])
        np.testing.assert_allclose(
            raw_e[-1], sensor[f"beta_E_S{subject + 1:02d}"], atol=1e-10, rtol=1e-10
        )
    raw_e = np.stack(raw_e)
    own_cos = np.array(
        [[cosine(raw[s, c], raw_e[s, c]) for c in range(4)] for s in range(9)]
    )
    other_cos = np.array(
        [
            [
                np.mean(
                    [cosine(raw[j, c], raw_e[s, c]) for j in range(9) if j != s]
                )
                for c in range(4)
            ]
            for s in range(9)
        ]
    )
    cross_day = {
        "own_mean_by_class": own_cos.mean(axis=0).tolist(),
        "other8_mean_by_class": other_cos.mean(axis=0).tolist(),
        "own_overall": float(own_cos.mean()),
        "other8_overall": float(other_cos.mean()),
        "feet_own": float(own_cos[:, 2].mean()),
        "feet_other8": float(other_cos[:, 2].mean()),
        "note": "Cosine between T training-fold and E class contrast maps.",
    }
    print("cross-day cosine", cross_day, flush=True)

    score_e = {
        source: standardize(values, scales, rows_e)
        for source, values in day_scores(
            features_e, centers, templates, rows_e
        ).items()
    }
    base_e = {
        "shared": central_e["shared"].astype(np.float64),
        "personal": central_e["personal"].astype(np.float64),
    }

    results = {"T": {}, "E": {}}
    arrays = {"T": {"index": validation, "labels": y_validation,
                    "subject": validation // 288, "class": y_validation},
              "E": {"index": rows_e, "labels": labels_e,
                    "subject": rows_e // 288, "class": labels_e}}
    for day, y, people, bases, scores in (
        ("T", y_validation, validation // 288, base_t, score_t),
        ("E", labels_e, rows_e // 288, base_e, score_e),
    ):
        for base_name, base in bases.items():
            log_base = np.log(np.maximum(base, 1e-12))
            probabilities = {f"{base_name}_base": base}
            probabilities[f"{base_name}_own"] = softmax(
                log_base + gains[base_name]["refit"]["own"] * scores["own"], axis=1
            )
            for source in ("other8", "donor"):
                probabilities[f"{base_name}_{source}_same"] = softmax(
                    log_base + gains[base_name]["same"] * scores[source], axis=1
                )
                probabilities[f"{base_name}_{source}_refit"] = softmax(
                    log_base + gains[base_name]["refit"][source] * scores[source], axis=1
                )
            for arm_name, probability in probabilities.items():
                results[day][arm_name] = report(base, probability, y, people)
                arrays[day]["prob_" + arm_name] = probability
            print(
                day,
                base_name,
                {
                    name: (
                        metrics["correct"],
                        metrics["corrected"],
                        metrics["new_errors"],
                        metrics["net"],
                    )
                    for name, metrics in results[day].items()
                    if name.startswith(base_name + "_")
                },
                flush=True,
            )
        for source in SOURCES:
            arrays[day]["score_" + source] = scores[source]

    arrays["T"].update(
        train_index=train,
        center=centers,
        scale=scales,
        **{f"map_{source}": value for source, value in templates.items()},
    )
    provenance = {
        str(path.relative_to(BASE)): digest(path)
        for path in (
            Path(__file__),
            Path(__file__).with_name("audit_sensor_band_contrasts.py"),
            Path(__file__).with_name("exp_central_power_profiles.py"),
            OLD / "T_validation.npz",
            CENTRAL / "T.npz",
            CENTRAL / "E.npz",
            SENSOR / "class_maps.npz",
            MATCHED / "T.npz",
            MATCHED / "E.npz",
            OUTCOMES / "E.npz",
        )
    }
    for day in ("T", "E"):
        with (OUT / f"{day}.npz").open("xb") as handle:
            np.savez_compressed(handle, **arrays[day])
    output_hashes = {f"{day}.npz": digest(OUT / f"{day}.npz") for day in ("T", "E")}
    write_json(
        OUT / "results.json",
        {
            "seed": seed,
            "classes": CLASSES,
            "protocol": {
                "band_hz": [beta[1], beta[2]],
                "training": "T fold, 2204 trials",
                "coefficient_selection": "T validation, 388 trials",
                "E": "2592 prior-development trials, post hoc only",
                "maps": "per-subject four T-training class means; subtract equal-weight class center",
                "trial_center": "target subject's equal-weight mean of the four T-training class means",
                "direction_scale": "target subject's common RMS over four own maps",
                "projection_scale": "target subject's common RMS of own four-class training projections",
                "alternative_sources": "other-eight raw map mean or next-person raw maps, "
                                       "projected with the target center and scale",
                "gain": "one global nonnegative scalar per base/source; NLL fit on T validation, bound 0..3",
                "comparison": "own fixed gain applied to alternatives and separately refit alternative gains",
                "network_training": 0,
                "person_filtering": False,
                "band_search": False,
            },
            "cross_day_cosine": cross_day,
            "gains": gains,
            "provenance": provenance,
            "outputs": output_hashes,
            "results": results,
            "scope": "Exploratory IV-2a nine-person reused T/E development data. "
                     "E does not select coefficients or features.",
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=(42,), required=True)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    main(args.seed)
