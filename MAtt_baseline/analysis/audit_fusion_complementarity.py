"""Check complementary errors and matched fusion-weight selection on archived IV-2a trials."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1] / "results"
HYBRID = ROOT / "matched_hybrid"
OUT = ROOT / "fusion_complementarity"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def predictions(day):
    with np.load(ROOT / "matched_outcomes" / f"{day}.npz") as a, np.load(HYBRID / f"{day}.npz") as h:
        np.testing.assert_array_equal(a["index"], h["index"])
        for name in ("shared", "calibrated", "individual"):
            np.testing.assert_allclose(a[name], h[name], rtol=0, atol=1e-12)
        return {k: a[k] for k in ("index", "labels", "shared", "calibrated", "individual", "full")}


def blend(data, name, weight):
    return (1 - weight) * data[name] + weight * data["individual"]


def loss(y, prob):
    return float(-np.log(prob[np.arange(len(y)), y].clip(1e-15)).mean())


def main(seed):
    hashes = json.loads((HYBRID / "frozen.json").read_text())
    for name, sha in hashes.items():
        assert digest(HYBRID / name) == sha
    train = predictions("T")
    np.testing.assert_array_equal(train["index"], np.random.default_rng(seed).permutation(2592)[:388])
    y = train["labels"]
    selected = {}
    # Both branches use the same training-day rule, including the likelihood tie-break.
    for name in ("shared", "calibrated"):
        def criterion(w):
            p = blend(train, name, w)
            return -int((p.argmax(1) == y).sum()), loss(y, p)

        w = min(np.linspace(0, 1, 21).round(2), key=criterion)
        selected[name] = dict(weight=float(w), correct=-criterion(w)[0], nll=criterion(w)[1])
    weight = selected["calibrated"]["weight"]
    assert weight == json.loads((HYBRID / "selection.json").read_text())["accuracy_weight"]
    test = predictions("E")
    np.testing.assert_array_equal(test["index"], np.arange(2592))
    y = test["labels"]
    final = blend(test, "calibrated", weight)
    np.testing.assert_allclose(final, test["full"], rtol=0, atol=1e-12)
    won = final.argmax(1) == y
    q, u = (test[k].argmax(1) for k in ("calibrated", "individual"))
    assert np.all(final.argmax(1)[q == u] == q[q == u])
    cases = {}
    for name, mask in {"agree": q == u, "only_calibrated": (q == y) & (u != y),
                       "only_individual": (u == y) & (q != y),
                       "neither_disagree": (q != u) & (q != y) & (u != y)}.items():
        cases[name] = dict(n=int(mask.sum()), full_correct=int(won[mask].sum()))
    assert sum(v["n"] for v in cases.values()) == len(y)
    comparisons = {}
    for name, p in {"shared": test["shared"], "calibrated": test["calibrated"],
                    "individual": test["individual"], "full": final,
                    "uncorrected_fixed": blend(test, "shared", weight),
                    "uncorrected_refit": blend(test, "shared", selected["shared"]["weight"])}.items():
        ok = p.argmax(1) == y
        net = (won.astype(int) - ok).reshape(9, 288).sum(1)
        comparisons[name] = dict(correct=int(ok.sum()), nll=loss(y, p), corrected=int((won & ~ok).sum()),
                                 new_errors=int((~won & ok).sum()), net_by_subject=net.tolist())
    results = dict(seed=seed, scope="retrospective IV-2a, same nine participants", sources=hashes,
                   labels_and_predictions={d: digest(ROOT / "matched_outcomes" / f"{d}.npz") for d in "TE"},
                   validation=selected, test=cases, full_vs=comparisons)
    OUT.mkdir(exist_ok=True)
    with (OUT / "results.json").open("x") as f:
        json.dump(results, f, indent=2, allow_nan=False)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True, choices=[42])
    main(parser.parse_args().seed)
