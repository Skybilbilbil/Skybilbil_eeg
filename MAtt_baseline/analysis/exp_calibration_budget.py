"""Same direct readout on IV-2a and MI4. Post hoc cross-day comparisons only."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import mne
import numpy as np
from scipy.signal import butter, sosfiltfilt
from threadpoolctl import threadpool_limits

from audit_mounting_sites import BCI2A_CHANNELS, SITES, load_record
from audit_trial_covariance_coordinates import direct_coordinates
from finalize_measurement_decoder import (OUT as REF, fit, measure_distance, predict_runs,
                                          source_hash, covariance_view)
from verify_erd_measurement_zju import task_labels, calibration_path

ROOT = Path(__file__).resolve().parents[2]
OUT = REF.parent / "calibration_budget"
RAW = REF.parent / "erd_measurement_contribution"
MONTAGE = {"core": list(SITES), "sagittal": [*SITES, "FC3", "FC4", "CP3", "CP4"],
           "lateral": [*SITES, "C1", "C2", "C5", "C6"], "all": list(BCI2A_CHANNELS)}
REPEATS = 32


def read(path):
    return json.loads(path.read_text())


def write(name, data):
    with (OUT/name).open("x") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)


def iv_data(archive, labels):
    hashes = read(RAW/"iv2a_results.json")["config"]["inputs"]
    for day in ("T", "E"):
        cohort = []
        with TemporaryDirectory() as folder, ZipFile(archive) as files, ZipFile(labels) as truth:
            for i in range(1, 10):
                path = Path(files.extract(f"A{i:02d}{day}.gdf", folder))
                rec, digest = load_record(Path(folder), i, day, truth)
                assert digest == hashes[day][f"S{i:02d}"]
                if day == "E":
                    raw = mne.io.read_raw_gdf(path, verbose="ERROR")
                    events, codes = mne.events_from_annotations(raw, verbose="ERROR")
                    start = events[events[:, 2] == codes["768"], 0]
                    rec["task"] = raw.get_data(picks=np.arange(22))[:, start[:, None]+np.arange(625,1375)].transpose(1,0,2)
                good = rec["clean"]
                cohort.append(tuple(rec[k][good] for k in ("task", "labels", "runs")))
        yield cohort


def mi_data():
    folder = ROOT/"saved_data/zju_mi4"
    manifest = read(RAW/"zju_prediction_manifest.json")
    montage = folder/"62channels_gNautilus.ced"
    assert source_hash(montage) == manifest["montage_sha256"]
    names = [s.split()[1].upper() for s in montage.read_text().splitlines()[1:] if s.strip()]
    picks = [names.index(c.upper()) for c in BCI2A_CHANNELS]
    for day in (1,2):
        cohort = []
        hashes = (manifest if day == 1 else read(RAW/"zju_results.json"))[f"day{day}_label_suffix_sha256"]
        for s in range(1,16):
            path = calibration_path(folder, s, day)
            lab = path.with_suffix(".labels")
            assert source_hash(path) == manifest["input_sha256"][path.name]
            assert source_hash(lab) == hashes[lab.name]
            signal = np.fromfile(path, dtype="<f4", offset=200).reshape((62,1280,80), order="F")
            task = signal[picks,384:1152].transpose(2,0,1).astype(float)
            y = task_labels(path)
            np.testing.assert_array_equal(np.bincount(y), [20]*4)
            cohort.append((task, y, None))
        yield cohort


def coordinates(task, picks, fs):
    if fs == 250:
        return covariance_view(task, picks, "ordered_two")
    # Same windows in seconds at the native MI4 sampling frequency.
    x = sosfiltfilt(butter(4, [8,30], btype="bandpass", fs=fs, output="sos"),task[:,picks],axis=-1)
    z = np.stack(np.split(x,2,axis=-1),axis=1)
    z -= z.mean(-1, keepdims=True)
    c = z@z.swapaxes(-1,-2)
    n = len(picks)
    c = .95*c/np.trace(c, axis1=-1, axis2=-2)[...,None,None]+.05*np.eye(n)/n
    w,u = np.linalg.eigh(c)
    log = (u*np.log(w)[...,None,:])@u.swapaxes(-1,-2)
    a,b = np.triu_indices(n)
    return (log[...,a,b]*np.where(a==b,1,np.sqrt(2))).reshape(len(x),-1)


def decode(train, y, held, compare=False):
    b, own, v, factor = fit(train,y,"shrink_half")
    if not compare:
        return np.concatenate([measure_distance(x,bb,d,vv,factor)[0]
                               for x,bb,d,vv in zip(held,b,own,v)])
    # Personal deviation from the equal-weight group. Subtract the expected
    # estimation noise of four centered class means (independent trials,
    # equal within-class variance), then account for inclusion in the group.
    n = len(y)
    avg = own.mean(0)
    spread = np.square(own-avg).mean()
    noise = np.mean([3/16*np.sum(1/np.bincount(a))*vv.mean() for a,vv in zip(y,v)])
    weight = np.clip(1-(1-1/n)*noise/spread,0,1)
    templates = {"group":np.broadcast_to(avg,own.shape), "own":own, "half":(own+avg)/2,
                 "estimated":avg+weight*(own-avg), "mismatch":avg+weight*(np.roll(own,-1,axis=0)-avg)}
    result = []
    for i,x in enumerate(held):
        d = np.concatenate([a[i] for a in templates.values()])
        dist = measure_distance(x,b[i],d,v[i],factor)[0]
        result.append(dist.reshape(len(x),len(templates),4))
    return dict(zip(templates,np.concatenate(result).transpose(1,0,2))), weight


def metrics(labels, people, predictions, seed, old):
    # Average repeated subsamples *within* each person before resampling people.
    a, b = np.atleast_2d(old)==labels, np.atleast_2d(predictions)==labels
    def recall(hit, mask):
        return np.mean([hit[:,mask & (labels==c)].mean() for c in range(4)])
    subjects = np.unique(people)
    per = lambda hit: np.array([recall(hit,people==i) for i in subjects])
    score = per(b)
    delta = score-per(a)
    boot = np.random.default_rng(seed).choice(delta,size=(10000,len(delta))).mean(1)
    def changes(m):
        return [float(h[:,m].sum(1).mean()) for h in (b & ~a, a & ~b)]
    return {"pooled_recall":recall(b,people>=0),"mean":score.mean(),"by_subject":score.tolist(),
            "delta":delta.mean(),"ci":np.quantile(boot,[.025,.975]).tolist(),
            "delta_by_subject":delta.tolist(),"up":int((delta>1e-10).sum()),
            "corrected_new":changes(people>=0),"by_class":[changes(labels==c) for c in range(4)]}


def experiment(name, days, fs, seed):
    t,e = days
    y, y2 = [r[1] for r in t], [r[1] for r in e]
    labels = np.concatenate(y2)
    people = np.repeat(np.arange(len(e)),list(map(len,y2)))
    archive = {"subject":people, "labels":labels, "train_labels":np.concatenate(y),
               "train_counts":np.array(list(map(len,y)))}
    rows = {}
    for montage,channels in MONTAGE.items():
        picks = [BCI2A_CHANNELS.index(c) for c in channels]
        tr,te = [[coordinates(r[0],picks,fs) for r in day] for day in (t,e)]
        if name=="IV" and montage in ("core","all"):
            saved = np.load(REF/"T_predictions.npz")
            runs = [r[2] for r in t]
            key = "ordered_two_4_diagonal" if montage=="core" else "ordered_two_shrink_half"
            own = predict_runs(tr,y,runs,"diagonal" if montage=="core" else "shrink_half")["own"]
            np.testing.assert_allclose(np.concatenate(own),saved[key+"__own"],atol=1e-9)
            np.testing.assert_array_equal(np.concatenate(y),saved["labels"])
        archive[montage] = decode(tr,y,te)
        rows[montage] = metrics(labels,people,archive[montage].argmin(1),seed,archive["core"].argmin(1))
    raw_coords = [[direct_coordinates(x,22) for x in group] for group in (tr,te)]
    archive["direct"] = decode(raw_coords[0],y,raw_coords[1])
    rows["log_vs_direct"] = metrics(labels,people,archive["all"].argmin(1),seed,archive["direct"].argmin(1))
    rows["eight_paired"] = metrics(labels,people,archive["sagittal"].argmin(1),seed,archive["lateral"].argmin(1))
    full,alpha = decode(tr,y,te,True)
    np.testing.assert_allclose(full["own"],archive["all"],atol=1e-10)
    rows["full_alpha"] = float(alpha)
    for arm,d in full.items():
        archive["full_"+arm] = d
        rows["full_"+arm] = metrics(labels,people,d.argmin(1),seed,full["group"].argmin(1))
    with (OUT/f"{name}_full.npz").open("xb") as fp:
        np.savez_compressed(fp,**archive)
    for k,row in rows.items():
        if isinstance(row,dict):
            print(name,k,round(row["mean"]*100,2),row["corrected_new"],np.round(np.array(row["ci"])*100,2),flush=True)
    rng = np.random.default_rng(seed)
    counts = [4,8,12,16,20]
    if name=="IV":
        counts += [40]
    assert min(min(np.bincount(a)) for a in y)>=max(counts)
    draws = np.array([[[rng.permutation(np.where(a==c)[0])[:max(counts)] for c in range(4)]
                       for a in y] for _ in range(REPEATS)])
    for m in counts:
        # Same nested trial indices in all arms. Refit all nuisance parameters.
        scores = []
        weights = []
        n_rep = 1 if name=="MI4" and m==20 else REPEATS
        for indices in draws[:n_rep,:,:,:m]:
            train = [x[ix.flatten()] for x,ix in zip(tr,indices)]
            tags = [a[ix.flatten()] for a,ix in zip(y,indices)]
            d,weight = decode(train,tags,te,True)
            scores.append({k:z.argmin(1) for k,z in d.items()})
            weights.append(weight)
        pred = {k:np.stack([s[k] for s in scores]).astype(np.int8) for k in scores[0]}
        if n_rep==1:
            for k,z in pred.items():
                np.testing.assert_array_equal(z[0],full[k].argmin(1))
        with (OUT/f"{name}_{m}.npz").open("xb") as fp:
            np.savez_compressed(fp,indices=draws[:n_rep,:,:,:m],weights=weights,**pred)
        summary = {k:metrics(labels,people,z,seed,pred["group"]) for k,z in pred.items()}
        for other in ("own","half","mismatch"):
            summary["estimated_vs_"+other] = metrics(labels,people,pred["estimated"],seed,pred[other])
        summary["alpha"] = np.mean(weights)
        rows[str(m)] = summary
        print(name,m,round(summary["alpha"],3),{k:round(summary[k]["mean"]*100,2) for k in pred},flush=True)
    write(name+".json",rows)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,required=True,choices=[42])
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    data = ROOT.parent/"EEG_Data/BCI_IIa/BCICIV_2a_gdf.zip"
    labels = REF.parent/"erd_same_session_fit/true_labels.zip"
    write("config.json",dict(scope="post hoc development, no independent evaluation",seed=args.seed,
          repeats=REPEATS, montage=MONTAGE, gdf=source_hash(data), labels=source_hash(labels),
          scripts={s:source_hash(Path(__file__).with_name(s)) for s in
                   (Path(__file__).name,"finalize_measurement_decoder.py","audit_mounting_sites.py",
                    "audit_trial_covariance_coordinates.py","audit_erd_template_decoder.py","verify_erd_measurement_zju.py")}))
    with threadpool_limits(limits=1):
        experiment("IV",iv_data(data,labels),250,args.seed)
        experiment("MI4",mi_data(),256,args.seed)
