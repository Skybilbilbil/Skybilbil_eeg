"""Check the provenance of archival shared scores without using them for selection."""
import argparse
import json
from pathlib import Path

import numpy as np

from analyze_bci_crosssession_grid import CK, PKL, load_preprocessed_dataset, session_index
from utils.dataset import split_train_valid_test
from finalize_measurement_decoder import source_hash

RESULTS = Path(__file__).resolve().parents[1]/"results"
OUT = RESULTS/"shared_history"


def main(seed):
    OUT.mkdir(exist_ok=True)
    data,_ = load_preprocessed_dataset(str(PKL))
    y = np.concatenate([pair[1] for pair in data])
    day = np.concatenate([session_index(pair[1]) for pair in data])
    train,_,val,_,test,_ = split_train_valid_test(np.arange(len(y)),y,.70,.15,random_state=seed)
    np.testing.assert_array_equal([len(train),len(val),len(test)],[3628,778,778])
    counts = [int(day[idx].sum()) for idx in (train,val,test)]
    assert sum(counts)==2592 and counts[0]>0
    audit = {"day2_by_samepool_split":counts,"weights":{}, "seed":seed,
             "scope":"legacy pkl day-2 grid reuses samepool training trials"}
    for path in CK:
        log = path.parent/"pair_training.json"
        assert json.loads(log.read_text())["config"]["split"]=="samepool"
        audit["weights"][path.name] = dict(checkpoint=source_hash(path),log=source_hash(log))
    print("second-day counts by train/validation/test",counts)
    p = np.load(RESULTS/"shared_model_display/E_predictions.npz")
    # The 0.70 diagnostic swap and the 0.65 selected model share the same two members.
    audit["joint_EA"] = {}
    for weight,n in ((.65,1701),(.70,1706)):
        prob = (1-weight)*p["classic"] + .5*weight*(p["d12"]+p["d18"])
        if weight==.65:
            np.testing.assert_allclose(prob,p["shared"],atol=1e-6)
        k = int(np.sum(prob.argmax(1)==p["labels"].ravel()))
        print(weight,k,k/2592)
        assert k==n
        audit["joint_EA"][weight] = k
    with (OUT/"results.json").open("x") as fp:
        json.dump(audit,fp,indent=2)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,required=True,choices=[42])
    main(parser.parse_args().seed)
