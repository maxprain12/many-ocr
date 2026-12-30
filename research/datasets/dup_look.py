"""Receipts that appear in two splits, by exact image and by exact text. Writes the SROIE test pages that are also training pages: page_exam.py leaves them out."""
import hashlib, json, pyarrow.parquet as pq
from collections import Counter
def h(f):
    o=[]
    for b in pq.ParquetFile("data/real/"+f).iter_batches(16):
        for r in b.to_pylist():
            w=" ".join(r["words"]) if "words" in r else " ".join(k["text"] for l in json.loads(r["ground_truth"])["valid_line"] for k in l["words"])
            o.append((hashlib.md5(r["image"]["bytes"]).hexdigest(), w))
    return o
S={k:h(k) for k in ("sroie/train.parquet","sroie/test.parquet","cord/validation.parquet","cord/test.parquet")}; big=[x for k in range(4) for x in h(f"cord/train{k}.parquet")]
for n,a,b in (("sroie test/train",S["sroie/test.parquet"],S["sroie/train.parquet"]),("cord test/big",S["cord/test.parquet"],big),("cord val/big",S["cord/validation.parquet"],big)):
    for i,k in ((0,"image"),(1,"text")): t={x[i] for x in b}; print(n,k,sum(x[i] in t for x in a),"of",len(a))
for n,a in (("sroie test",S["sroie/test.parquet"]),("big",big)): print(n,"distinct images",len({x[0] for x in a}),"texts",len({x[1] for x in a}),"of",len(a))
t={x[0] for x in S["sroie/train.parquet"]}; k=[i for i,x in enumerate(S["sroie/test.parquet"]) if x[0] in t]; open("results/sroie_test_in_train.json","w").write(json.dumps(k)); print("left out",k)
tr=S["sroie/train.parquet"]; v={x[0] for x in tr[-60:]}; print("sroie val pages seen in training",sum(x[0] in v for x in tr[:-60]))
