"""Apply the fixed measurement readout to the ZJU-MI-EEG MI4 calibration recordings."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import struct

import numpy as np
from scipy.io import loadmat

from audit_mounting_sites import BCI2A_CHANNELS, CLASSES
import exp_erd_measurement_contribution as experiment


OUT = experiment.OUT
PARTICIPANTS = list(range(1, 16))
FS = 256
N_TRIALS = 80
AUTHORIZED_TRIALS = 240
EEG_OFFSET = 200


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def calibration_path(folder, person, day):
    return folder / f"s{person:02d}_d{day}.prefix"


def task_labels(path):
    with path.open("rb") as stream:
        matlab_header = stream.read(128)
    suffix = path.with_suffix(".labels").read_bytes()
    assert len(suffix) == 1024
    labels = loadmat(io.BytesIO(matlab_header + suffix), variable_names=["labels"])["labels"].ravel().astype(int) - 1
    np.testing.assert_array_equal(np.bincount(labels, minlength=4), [60] * 4)
    selected = labels[:N_TRIALS]
    assert (np.bincount(selected, minlength=4) > 1).all()
    # Release order: left hand, right hand, tongue, feet.
    return np.array([0, 1, 3, 2])[selected]


def measured(path, picks, labelled):
    with path.open("rb") as stream:
        header = stream.read(EEG_OFFSET)
    n_values = 62 * 1280 * N_TRIALS
    assert len(header) == EEG_OFFSET and header[126:128] == b"IM"
    assert header[184:192] == b"EEG_data"
    assert struct.unpack_from("<3I", header, 160) == (62, 1280, AUTHORIZED_TRIALS)
    assert struct.unpack_from("<2I", header, 192) == (7, 62 * 1280 * AUTHORIZED_TRIALS * 4)
    assert path.stat().st_size == EEG_OFFSET + n_values * 4
    signal = np.fromfile(path, dtype="<f4", count=n_values, offset=EEG_OFFSET)
    assert np.isfinite(signal).all() and np.max(np.abs(signal)) < 1e6, path
    signal = signal.reshape((62, 1280, N_TRIALS), order="F")
    signal = signal[picks].transpose(2, 0, 1).astype(np.float64)
    # The archived epochs start one second before the visual cue.
    pre, power, correlation = experiment.band_measurements(
        signal[..., :FS], signal[..., 3 * FS // 2:9 * FS // 2], FS)
    record = {"pre": pre, "power": power, "correlation": correlation,
              "clean": np.ones(N_TRIALS, dtype=bool)}
    if labelled:
        record["labels"] = task_labels(path)
    return record


def predict(folder):
    assert not (OUT / "zju_predictions.npz").exists()
    channel_names = [
        line.split()[1].upper()
        for line in (folder / "62channels_gNautilus.ced").read_text().splitlines()[1:] if line.strip()
    ]
    assert len(channel_names) == len(set(channel_names)) == 62
    picks = [channel_names.index(name.upper()) for name in BCI2A_CHANNELS]
    source = Path(experiment.__file__)
    dependencies = {name: digest(source.with_name(name)) for name in (
        "audit_mounting_sites.py", "audit_erd_template_decoder.py", "finalize_measurement_decoder.py")}
    manifest = {
        "dataset": "Jiaheng-Wang/ZJU-MI-EEG MI4, calibration only",
        "paper_doi": "10.1109/TNSRE.2025.3591254",
        "participants": PARTICIPANTS, "channels": BCI2A_CHANNELS, "classes": CLASSES,
        "time_from_cue_seconds": {"baseline": [-1, 0], "task": [0.5, 3.5]},
        "trial_selection": "first 80 calibration trials per day per person, fixed before outcome review",
        "fit": "day 1 labelled, all 15 subjects",
        "evaluation": "day 2, fixed scores before official label suffix was fetched, all 15 subjects",
        "readout_sha256": digest(source), "external_source_sha256": digest(Path(__file__)),
        "dependencies_sha256": dependencies,
        "montage_sha256": digest(folder / "62channels_gNautilus.ced"),
        "iv2a_results_sha256": digest(OUT / "iv2a_results.json"),
        "day1_label_suffix_sha256": {},
        "input_sha256": {},
    }
    train, held = [], []
    for person in PARTICIPANTS:
        for day, recipient in ((1, train), (2, held)):
            path = calibration_path(folder, person, day)
            manifest["input_sha256"][path.name] = digest(path)
            if day == 1:
                label_file = path.with_suffix(".labels")
                manifest["day1_label_suffix_sha256"][label_file.name] = digest(label_file)
            recipient.append(measured(path, picks, labelled=(day == 1)))
        print(f"Measured participant {person:02d}", flush=True)
    scores = experiment.evaluate(train, held)
    path = OUT / "zju_predictions.npz"
    experiment.save_scores(path, scores)
    manifest["prediction_sha256"] = digest(path)
    experiment.write_json(OUT / "zju_prediction_manifest.json", manifest)
    print("Frozen all day-2 scores.", flush=True)


def evaluate(folder, seed):
    manifest = json.loads((OUT / "zju_prediction_manifest.json").read_text())
    path = OUT / "zju_predictions.npz"
    assert digest(path) == manifest["prediction_sha256"]
    assert digest(Path(experiment.__file__)) == manifest["readout_sha256"]
    assert digest(Path(__file__)) == manifest["external_source_sha256"]
    labels = []
    suffix_hashes = {}
    for person in PARTICIPANTS:
        source = calibration_path(folder, person, 2)
        assert digest(source) == manifest["input_sha256"][source.name]
        suffix = source.with_suffix(".labels")
        suffix_hashes[suffix.name] = digest(suffix)
        labels.append(task_labels(source))
    with np.load(path) as scores:
        stats = experiment.report(dict(scores), labels, seed)
    experiment.write_json(OUT / "zju_results.json", {"prediction_sha256": manifest["prediction_sha256"],
                                                   "day2_label_suffix_sha256": suffix_hashes, **stats})
    for mode, row in stats["with_scores"].items():
        if mode.endswith("__own"):
            print(mode, f"{row['average_recall']:.2%}", row["correct"])
    for contrast, row in stats["paired"].items():
        print(contrast, f"{row['average_recall_change']:+.2%}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=("predict", "evaluate"))
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=[42], required=True)
    args = parser.parse_args()
    if args.stage == "predict":
        predict(args.folder)
    else:
        evaluate(args.folder, args.seed)
