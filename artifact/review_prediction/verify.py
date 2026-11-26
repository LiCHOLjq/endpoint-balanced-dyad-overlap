"""Independent replay of all archived fold counts, time boundaries, and hit counts."""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, diags


def score_once(u, v, x, test):
    train = csr_matrix((x, (u,v)), shape=(int(u.max())+1, int(v.max())+1))
    truth = csr_matrix((test, (u,v)), shape=train.shape)
    send_degree = np.bincount(u, weights=x)
    recv_degree = np.bincount(v, weights=x)
    # Construct recipient-recipient affinity from common training senders.
    affinity = train.T @ diags(1/np.maximum(1,send_degree)) @ train
    affinity = diags(1/np.maximum(1,recv_degree)) @ affinity
    scores = (train @ affinity).toarray() / np.maximum(1,send_degree[:,None])
    # Ranking is a stable sort on top of recipient popularity and original-ID order.
    tie_order = np.argsort(-recv_degree, kind="stable")
    def hits(matrix):
        indices = np.argsort(-matrix[:,tie_order], axis=1, kind="stable")[:, :10]
        return int(np.take_along_axis(truth.toarray(), tie_order[indices], axis=1).sum())
    return np.array([hits(train.toarray()), hits(np.round(scores,12)), int(truth[:,tie_order[:10]].sum())])


def check(stem, artifact, results, sidecar):
    record = json.loads((results/f"{stem}.json").read_text())
    full = json.loads((artifact/"results"/f"{stem}.json").read_text())
    input_path = artifact/"inputs"/f"{stem}.txt.gz"
    assert hashlib.sha256(input_path.read_bytes()).hexdigest() == full["sha256"] == record["source_sha256"]
    data = np.loadtxt(input_path, dtype=np.int64)
    if data.shape[1] == 2:
        times = np.loadtxt(sidecar)
        assert hashlib.sha256(sidecar.read_bytes()).hexdigest() == record["timestamp_sidecar_sha256"]
    else:
        times = data[:,2]
    pairs, inv, w = np.unique(data[:,:2], axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    events = w[inv] == 2
    subject = pairs[w == 2]
    pointer = np.cumsum(w == 2)[inv[events]]-1
    with gzip.open(results/f"{stem}_allocations.csv.gz", "rt") as f:
        rows = list(csv.DictReader(f))
    assert np.array_equal(subject, np.asarray([(int(r["sender"]),int(r["recipient"])) for r in rows]))
    _, u = np.unique(subject[:,0], return_inverse=True)
    _, v = np.unique(subject[:,1], return_inverse=True)
    intervals = np.unique(times[events], return_counts=True)
    split = np.argmin(np.abs(np.cumsum(intervals[1])[:-1] - len(u)))
    lower_time, upper_time = intervals[0][split:split+2]
    chronological = np.bincount(pointer[times[events] <= lower_time], minlength=len(u))
    assert np.max(times[events][times[events]<=lower_time]) < np.min(times[events][times[events]>=upper_time])
    for key, row in record["measures"].items():
        x = np.asarray([int(r[key]) for r in rows])
        assert x.min()>=0 and x.max()<=2
        assert int(np.count_nonzero(x == 1)) == row["shared"]
        assert x.sum() == row["fold_a_events"]
        assert row["unbalanced_senders"] == int(np.count_nonzero(np.bincount(u,weights=x-1)))
        assert row["unbalanced_recipients"] == int(np.count_nonzero(np.bincount(v,weights=x-1)))
        total = score_once(u,v,x,2-x)
        if key == "temporal":
            assert np.array_equal(chronological,x)
            assert (lower_time,upper_time) == (row["last_train_time"],row["first_test_time"])
        else:
            total += score_once(u,v,2-x,x)
        assert total.tolist() == [row[k] for k in ("pair_hits","walk_hits","popular_hits")]
    return {"dataset":stem, "allocations_checked":len(record["measures"]),
            "score_numerators_checked":3*len(record["measures"]), "time_boundary_checked":True}


if __name__ == "__main__":
    path = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact",type=Path,default=path.parent)
    parser.add_argument("--results",type=Path,default=path/"results")
    args = parser.parse_args()
    audit = [check(stem,args.artifact,args.results,path/"mooc_timestamps.txt.gz") for stem in
             ("CollegeMsg","email-Eu-core-temporal","sx-mathoverflow-a2q","jodie-mooc")]
    (args.results/"verification.json").write_text(json.dumps(audit,indent=2)+"\n")
    print(json.dumps(audit))
