# segdec/calibrate_lanl.py  ingest LANL auth.txt.gz -> degree stats
# auth.txt columns: 3=src_computer, 4=dst_computer
import gzip,collections,sys
def stats(path):
    deg=collections.Counter();edges=collections.Counter()
    with gzip.open(path,"rt") as f:
        for line in f:
            p=line.strip().split(",")
            if len(p)<9: continue
            src,dst=p[3],p[4]
            deg[src]+=1;deg[dst]+=1;edges[(src,dst)]+=1
    import numpy as np
    d=np.array(list(deg.values()));print("mean deg",d.mean(),"p95",np.percentile(d,95))
if __name__=="__main__": stats(sys.argv[1])
