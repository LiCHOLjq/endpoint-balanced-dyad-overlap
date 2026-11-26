"""Export the three equal-quota baseline assignments for independent scoring."""
import csv,gzip,sys
import numpy as np
from experiment import flow, SEEDS
with gzip.open(sys.argv[1],"rt") as f:
    pairs=np.asarray([(int(r["sender"]),int(r["recipient"])) for r in csv.DictReader(f) if r["twice_A"]!=""])
_,u=np.unique(pairs[:,0],return_inverse=True)
_,v=np.unique(pairs[:,1],return_inverse=True)
w=np.full(len(u),2,dtype=int)
folds=[flow(u,v,w,np.random.default_rng(seed).integers(-999,1000,len(u))) for seed in SEEDS]
with gzip.open(sys.argv[2],"wt",newline="") as f:
    out=csv.writer(f)
    out.writerow(["sender","recipient",*SEEDS])
    out.writerows(np.column_stack([pairs,*folds]))
