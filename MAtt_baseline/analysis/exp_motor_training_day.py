"""Re-estimate the display model's motor branch using the original T training rows only."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.io import loadmat

from consistent_shared_model import KEPT, align_motor_channels
from exp_consistent_shared_fusion import train_members, predict
from exp_direct_stage_fusion import DATA, OLD, STAGE, SUBJECTS, read, labels, source_hash

OUT = STAGE.parent / "motor_training_day"


def inputs(day, train, refs):
    key = "x_train" if day == "T" else "x_test"
    result = []
    for i, person in enumerate(SUBJECTS):
        path = DATA / f"BCIC_{person}_{day}.mat"
        assert source_hash(path) == read(STAGE/"selection.json")["inputs"][path.name]
        raw = loadmat(path, variable_names=[key])[key].astype(float)
        x = raw[:,KEPT]
        x -= x.mean(-1, keepdims=True)
        if day == "T":
            rows = train[train//288 == i] % 288
            a = x[rows].transpose(1,0,2).reshape(KEPT.sum(),-1)
            cov = a @ a.T / a.shape[1]
            scale = np.trace(cov)
            w, u = np.linalg.eigh(cov/scale)
            refs.append((u*(scale*w.clip(1e-10))**-0.5) @ u.T)
        aligned = np.zeros_like(raw, dtype=np.float32)
        aligned[:,KEPT] = np.einsum("ij,bjt->bit",refs[i],x)
        if day == "T":
            np.testing.assert_allclose(aligned[rows], align_motor_channels(raw[rows]), atol=1e-6)
        result.append(aligned)
    return torch.from_numpy(np.concatenate(result))


def main(seed):
    torch.set_num_threads(2)
    assert torch.cuda.is_available()
    OUT.mkdir(exist_ok=True)
    model = OUT/"T_weights.pt"
    assert not model.exists()
    ref = OLD/"T_shared_weights.pt"
    assert source_hash(ref) == read(STAGE/"selection.json")["checkpoint"]
    old = torch.load(ref,map_location="cpu",weights_only=False)["bundle"]
    split = np.load(OLD/"T_validation.npz")
    val,train = split["validation"],split["train"]
    np.testing.assert_array_equal(np.r_[val, train],np.random.default_rng(seed).permutation(2592))
    refs = []
    x = inputs("T",train,refs)
    y = labels("T")
    pc = np.zeros((len(y),4))
    pc[val] = split["classic"]
    bundle, summary = train_members(seed,x,y,pc,old,"cuda")
    with model.open("xb") as fp:
        torch.save(dict(bundle=bundle, reference=torch.from_numpy(np.stack(refs))),fp)
    summary.update(seed=seed, checkpoint=source_hash(model), baseline=source_hash(ref),
                   stage=source_hash(STAGE/"selection.json"), script=source_hash(Path(__file__)),
                   scope="development only, motor EA and weights from T training, T validation selection")
    with (OUT/"selection.json").open("x") as fp:
        json.dump(summary,fp,indent=2,allow_nan=False)
    frozen = torch.load(model,map_location="cpu",weights_only=True)
    for day in ("T","E"):
        batch = x[val] if day=="T" else inputs("E",train,frozen["reference"].numpy())
        stage = np.load(STAGE/f"{day}.npz")
        pred = predict(frozen["bundle"],batch,stage["classic"],"cuda")
        with (OUT/f"{day}.npz").open("xb") as fp:
            np.savez_compressed(fp,index=stage["index"],**pred)
    print(summary["members"],summary["weight"], flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,required=True,choices=[42])
    main(parser.parse_args().seed)
