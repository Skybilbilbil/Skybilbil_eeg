"""Replay the frozen IV-2a E2R correction and split it into four window terms."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.special import softmax
import torch

from audit_shared_training_day import (CLASSES, DATA, PEOPLE, SUBJ, apply_ea_to_numpy,
                                       extract, model_for)
from audit_v24_same_feature_calibration import fit_feature
from exp_matched_adaptation import BAND, OLD, OUT as CAL, STAGE, read, source_hash, write

OUT = CAL.parent / "calibration_windows"
MATCHED = CAL.parent / "matched_outcomes"
TERMS = CAL.parent / "personal_terms"
ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = (
    (447, 2, 3, "feet_minus_tongue"),
    (1789, 2, 3, "feet_minus_tongue"),
    (1243, 2, 0, "feet_minus_left"),
)


def load_ckpt():
    manifest = read(STAGE / "selection.json")
    checkpoint = OLD / "T_shared_weights.pt"
    assert source_hash(checkpoint) == manifest["checkpoint"]
    bundle = torch.load(checkpoint, weights_only=False, map_location="cpu")
    model = model_for(12, "cpu").eval()
    model.load_state_dict(bundle["bundle"]["deep"][12])
    return model, bundle, manifest


def extract_day(model, bundle, manifest, day):
    key = "x_train" if day == "T" else "x_test"
    blocks, labels, hashes = [], [], {}
    for person, reference in zip(SUBJ, bundle["train_reference"]):
        path = DATA / f"BCIC_{person}_{day}.mat"
        hashes[path.name] = source_hash(path)
        assert hashes[path.name] == manifest["inputs"][path.name]
        source = loadmat(path, variable_names=[key, "y_train" if day == "T" else "y_test"])
        raw = source[key].astype(np.float64)
        assert raw.shape == (288, 22, 562)
        blocks.append(apply_ea_to_numpy(raw, reference.numpy()).astype(np.float32))
        labels.append(source["y_train" if day == "T" else "y_test"].ravel().astype(int))
    features = extract(model, blocks)[0]["e2r"]
    assert features.shape == (2592, 840)
    return features, np.concatenate(labels), hashes


def inspect_windows(model):
    """Verify chronological patch order and map each patch through conv2."""
    captured, hooks = {}, []

    def keep(name):
        def hook(_module, _inputs, output):
            captured[name] = output.detach().clone()
        return hook

    hooks.append(model.conv2.register_forward_hook(keep("conv2")))
    hooks.append(model.In2.register_forward_hook(keep("in2")))
    hooks.append(model.ract1.register_forward_hook(keep("e2r")))
    rng = np.random.default_rng(0)
    trial = rng.standard_normal((1, 1, 22, 562)).astype(np.float32)
    try:
        with torch.inference_mode():
            model(torch.from_numpy(trial))
    finally:
        for hook in hooks:
            hook.remove()

    conv_length = captured["conv2"].shape[-1]
    patches = captured["e2r"]
    assert conv_length == 563 and patches.shape == (1, 4, 20, 20)
    source = captured["in2"].squeeze(-2)
    starts = [i * model.ract1.step for i in range(patches.shape[1])]
    for i, start in enumerate(starts):
        manual = model.ract1.signal2spd(
            source[..., start:start + model.ract1.win],
            window=model.ract1.window,
        )
        np.testing.assert_allclose(manual, patches[:, i], atol=1e-6, rtol=0)

    kernel = int(model.conv2.kernel_size[1])
    padding = int(model.conv2.padding[1])
    nominal_support = [
        [max(0, start - padding), min(562, start + model.ract1.win + kernel - 1 - padding)]
        for start in starts
    ]
    afs = 128
    rows = []
    for i, (start, (support_start, support_end)) in enumerate(zip(starts, nominal_support)):
        rows.append({
            "window": i,
            "conv2_output_start": start,
            "conv2_output_end_exclusive": start + model.ract1.win,
            "nominal_conv_support_start": support_start,
            "nominal_conv_support_end_exclusive": support_end,
            "nominal_conv_support_seconds": [round(support_start / afs, 8),
                                             round(support_end / afs, 8)],
        })
    overlaps = [
        max(0, min(nominal_support[i][1], nominal_support[i + 1][1])
            - max(nominal_support[i][0], nominal_support[i + 1][0]))
        for i in range(3)
    ]
    return {
        "order": "chronological, window index 0 to 3",
        "manual_patch_match": True,
        "input_samples": 562,
        "sample_rate_hz": afs,
        "conv2_kernel_samples": kernel,
        "conv2_padding_samples": padding,
        "conv2_output_samples": conv_length,
        "e2r_window_samples": int(model.ract1.win),
        "e2r_step_samples": int(model.ract1.step),
        "hann_first_weight": float(model.ract1.window[0]),
        "windows": rows,
        "nominal_conv_support_overlap_samples": overlaps,
        "nominal_conv_support_extent": [
            min(row["nominal_conv_support_start"] for row in rows),
            max(row["nominal_conv_support_end_exclusive"] for row in rows),
        ],
        "full_sequence_instance_norm": ["In1", "In2"],
        "all_input_samples_can_affect_each_window": True,
        "maps_to_disjoint_original_intervals": False,
        "ablation_interpretation": (
            "Subtracting one window contribution removes its personal log-score term only. "
            "It does not delete raw samples or the frozen shared model's use of those features."
        ),
        "mapping_note": (
            "The ranges are nominal convolution coverage in the supplied 562-point MAT array, "
            "ignoring full-sequence In1/In2 normalization and the zero Hann weight at the first "
            "patch point. Every input sample can affect every window through normalization. "
            "124:562 is a separate classic/power slice, and the MAT file provides no cue origin."
        ),
    }


def load_blocks(day, rows):
    matched = np.load(MATCHED / f"{day}.npz")
    stage = np.load(STAGE / f"{day}.npz")
    band = np.load(BAND / f"{day}.npz")
    terms = np.load(TERMS / f"{day}.npz")
    for block in (matched, stage, band, terms):
        np.testing.assert_array_equal(rows, block["index"])
    return matched, stage, band, terms


def difference(y, people, reference, logits):
    old = reference.argmax(1) == y
    new = logits.argmax(1) == y
    delta = new.astype(int) - old.astype(int)
    return {
        "correct": int(new.sum()),
        "accuracy_pct": round(100 * float(new.mean()), 6),
        "changed_to_correct": int((~old & new).sum()),
        "changed_to_wrong": int((old & ~new).sum()),
        "net": int(delta.sum()),
        "by_subject_net": [int(delta[people == i].sum()) for i in range(9)],
    }


def example_rows(y, people, logits, parts):
    output = []
    for index, positive, negative, name in EXAMPLES:
        full_margin = float(logits[index, positive] - logits[index, negative])
        removed = []
        for window in range(parts.shape[1]):
            altered = logits[index] - parts[index, window]
            margin = float(altered[positive] - altered[negative])
            removed.append({
                "window": window,
                "prediction": int(altered.argmax()),
                "margin_after": round(margin, 8),
                "margin_change": round(margin - full_margin, 8),
            })
        local = index % 288
        output.append({
            "global_index": index,
            "subject": SUBJ[people[index]],
            "trial_0based": local,
            "trial_1based": local + 1,
            "label": int(y[index]),
            "full_prediction": int(logits[index].argmax()),
            "pair": [positive, negative],
            "pair_name": name,
            "full_margin": round(full_margin, 8),
            "remove_window": removed,
        })
    return output


def run_day(day, features, all_labels, validation, center, directions, scale,
            weights, layout, examples=False):
    rows = validation if day == "T" else np.arange(2592)
    people = PEOPLE[rows]
    y = all_labels[rows]
    matched, stage, band, terms = load_blocks(day, rows)
    np.testing.assert_array_equal(y, matched["labels"])

    # split each 840-dimensional E2R score into four 210-dimensional terms.
    residual = features[rows] - center[people]
    standardized = residual / scale[people, None]
    standardized = standardized.reshape(len(rows), 4, 210)
    # directions retain [trial, class, window, coordinate] order.
    own = directions["own"][people].reshape(len(rows), 4, 4, 210)
    parts = weights[1] * np.einsum("nwd,ncwd->nwc", standardized, own)
    np.testing.assert_allclose(parts.sum(1), weights[1] * stage["e2r_own"],
                               atol=1e-10, rtol=0)

    base = weights[0] * np.log(matched["shared"].clip(1e-12))
    for j, coefficient in enumerate(weights[2:]):
        base += coefficient * np.log(band[f"own_{j}"].clip(1e-12))
    logits = base + parts.sum(1)
    probabilities = softmax(logits, axis=1)
    np.testing.assert_allclose(probabilities, terms["own_own"], atol=1e-7, rtol=0)
    np.testing.assert_array_equal(probabilities.argmax(1), terms["own_own"].argmax(1))

    ablations = logits[:, None, :] - parts
    original_nll = float(-np.log(probabilities[np.arange(len(y)), y]).mean())
    summary = {
        "n": len(y),
        "original": {
            "correct": int((probabilities.argmax(1) == y).sum()),
            "accuracy_pct": round(100 * float((probabilities.argmax(1) == y).mean()), 6),
            "nll": round(original_nll, 8),
        },
        "replay": {
            "parts_sum_equals_window_score_max_abs": float(
                np.max(np.abs(parts.sum(1) - weights[1] * stage["e2r_own"]))),
            "logits_equals_base_plus_parts_max_abs": float(
                np.max(np.abs(logits - base - parts.sum(1)))),
            "probability_vs_personal_terms_own_own_max_abs": float(
                np.max(np.abs(probabilities - terms["own_own"]))),
        },
        "remove_one_window": [
            {"window": window, **difference(y, people, probabilities, ablations[:, window])}
            for window in range(4)
        ],
    }
    if examples:
        summary["examples"] = example_rows(y, people, logits, parts)

    local = rows % 288
    with (OUT / f"{day}.npz").open("xb") as file:
        np.savez_compressed(
            file,
            index=rows,
            labels=y,
            subjects=people,
            local_index=local,
            parts=parts,
            base=base,
            logits=logits,
            probabilities=probabilities,
            abl_logits=ablations,
            weights=weights,
            window_starts=layout["conv2_output_starts"],
            nominal_input_support=layout["nominal_input_support"],
            window_order=np.arange(4),
        )
    print(day, summary["original"], summary["remove_one_window"], flush=True)
    return summary


def main(seed):
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(4)
    model, bundle, manifest = load_ckpt()
    layout = inspect_windows(model)
    split = np.load(OLD / "T_validation.npz")
    train, validation = split["train"], split["validation"]
    np.testing.assert_array_equal(
        np.r_[validation, train], np.random.default_rng(seed).permutation(2592))
    assert (len(train), len(validation)) == (2204, 388)

    weights = np.asarray(read(CAL / "selection.json")["shared_calibration"]["bank"],
                         dtype=np.float64)
    assert weights.shape == (9,)
    t_features, t_labels, t_hashes = extract_day(model, bundle, manifest, "T")
    e_features, e_labels, e_hashes = extract_day(model, bundle, manifest, "E")
    _, center, directions, scale = fit_feature(t_features, t_labels, train)

    source_paths = [
        Path(__file__),
        OLD / "T_validation.npz",
        OLD / "T_shared_weights.pt",
        STAGE / "selection.json",
        STAGE / "T.npz",
        STAGE / "E.npz",
        CAL / "selection.json",
        MATCHED / "T.npz",
        MATCHED / "E.npz",
        BAND / "T.npz",
        BAND / "E.npz",
        TERMS / "T.npz",
        TERMS / "E.npz",
        Path(__file__).with_name("audit_window_subspace.py"),
        Path(__file__).with_name("audit_stage_transfer.py"),
        Path(__file__).with_name("audit_personal_terms.py"),
        Path(__file__).with_name("audit_shared_training_day.py"),
        Path(__file__).with_name("reproduce_shared_fusion.py"),
        Path(__file__).with_name("exp_mixopt_d12.py"),
        ROOT / "MAtt_baseline/mAtt/mAtt.py",
        ROOT / "preprocess/alignment.py",
    ]
    sources = {str(path.relative_to(ROOT)): source_hash(path) for path in source_paths}
    sources.update({
        str((DATA / name).relative_to(ROOT)): digest
        for name, digest in {**t_hashes, **e_hashes}.items()
    })

    layout_for_npz = {
        **layout,
        "conv2_output_starts": [row["conv2_output_start"] for row in layout["windows"]],
        "nominal_input_support": [
            [row["nominal_conv_support_start"], row["nominal_conv_support_end_exclusive"]]
            for row in layout["windows"]
        ],
    }
    report = {
        "seed": seed,
        "scope": (
            "Deterministic replay of the frozen seed-42 D12 E2R correction on existing IV-2a "
            "development data. No model training, model selection, new LOSO, or E-based choice."
        ),
        "classes": CLASSES,
        "weights": weights.tolist(),
        "window_layout": layout,
        "sources": sources,
        "T": run_day("T", t_features, t_labels, validation, center, directions,
                     scale, weights, layout_for_npz),
        "E": run_day("E", e_features, e_labels, validation, center, directions,
                     scale, weights, layout_for_npz, examples=True),
        "script": source_hash(Path(__file__)),
        "script_arguments": ["--seed", str(seed)],
    }
    write(OUT / "results.json", report)
    print("window layout", json.dumps(layout, ensure_ascii=False), flush=True)
    print("examples", report["E"]["examples"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=[42], required=True)
    main(parser.parse_args().seed)
