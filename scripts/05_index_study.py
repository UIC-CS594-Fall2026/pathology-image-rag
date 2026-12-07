import json, re, time
import numpy as np
import pandas as pd
import faiss
import matplotlib.pyplot as plt

faiss.omp_set_num_threads(1) 

def norm(s):
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", str(s).lower()).split())

def hit(answers, docs):
    blob = " " + norm(" ".join(docs)) + " "
    return np.mean([(" " + norm(a) + " ") in blob for a in answers])

recs = [json.loads(l) for l in open("data/records.jsonl")]
E = np.load("data/emb_plip.npy").astype("float32")
train = [i for i, r in enumerate(recs) if r["split"] == "train"]
test = [i for i, r in enumerate(recs) if r["split"] == "test"
        and r["near_dup_of"] is None and len(r["splits_seen"]) == 1]
xb = np.ascontiguousarray(E[train])
xq = np.ascontiguousarray(E[test])
docs = [recs[i]["doc"] for i in train]
answers = [[x["a"] for x in recs[i]["qa"] if str(x["a"]).lower() not in ("yes", "no")] for i in test]
d = xb.shape[1]
print(f"database: {len(xb)} train vectors, queries: {len(xq)} test vectors, dim {d}")

def run(index):
    index.search(xq[:1], 10)                  
    out = np.zeros((len(xq), 10), dtype="int64")
    t = time.perf_counter()
    for j in range(len(xq)):                    
        _, I = index.search(xq[j:j + 1], 10)
        out[j] = I[0]
    return out, (time.perf_counter() - t) / len(xq) * 1e6

def hit5(I):
    return float(np.mean([hit(a, [docs[k] for k in I[j, :5]]) for j, a in enumerate(answers) if a]))

def size_mb(index):
    return faiss.serialize_index(index).nbytes / 1e6

rows = []

flat = faiss.IndexFlatIP(d)
t = time.perf_counter(); flat.add(xb); build = time.perf_counter() - t
GT, lat = run(flat)
rows.append(dict(index="exact", params="-", build_s=build, size_mb=size_mb(flat),
                 latency_us=lat, recall10=1.0, answer_hit5=hit5(GT)))

def recall(I):
    return float(np.mean([len(set(I[j]) & set(GT[j])) / 10 for j in range(len(GT))]))

for M in [4, 8, 16, 32]:
    idx = faiss.IndexHNSWFlat(d, M, faiss.METRIC_INNER_PRODUCT)
    idx.hnsw.efConstruction = 100
    t = time.perf_counter(); idx.add(xb); build = time.perf_counter() - t
    for ef in [4, 8, 16, 32, 64, 128]:
        idx.hnsw.efSearch = ef
        I, lat = run(idx)
        rows.append(dict(index="hnsw", params=f"M={M}, ef={ef}", build_s=build, size_mb=size_mb(idx),
                         latency_us=lat, recall10=recall(I), answer_hit5=hit5(I)))


for nlist in [16, 32, 64]:
    q = faiss.IndexFlatIP(d)
    idx = faiss.IndexIVFFlat(q, d, nlist, faiss.METRIC_INNER_PRODUCT)
    t = time.perf_counter(); idx.train(xb); idx.add(xb); build = time.perf_counter() - t
    for nprobe in [1, 2, 4, 8, 16]:
        if nprobe > nlist:
            continue
        idx.nprobe = nprobe
        I, lat = run(idx)
        rows.append(dict(index="ivf", params=f"nlist={nlist}, nprobe={nprobe}", build_s=build,
                         size_mb=size_mb(idx), latency_us=lat, recall10=recall(I), answer_hit5=hit5(I)))

df = pd.DataFrame(rows)
pd.set_option("display.width", 200)
print(df.round({"build_s": 4, "size_mb": 2, "latency_us": 1, "recall10": 3, "answer_hit5": 3}).to_string(index=False))

import os
os.makedirs("results", exist_ok=True)
df.to_csv("results/index_study.csv", index=False)

fig, ax = plt.subplots(figsize=(7, 4.5))
for name, marker in [("hnsw", "o"), ("ivf", "s")]:
    s = df[df["index"] == name]
    ax.scatter(s["latency_us"], s["recall10"], label=name.upper(), marker=marker, alpha=0.8)
e = df[df["index"] == "exact"].iloc[0]
ax.scatter([e["latency_us"]], [1.0], label="exact", marker="*", s=200, color="black")
ax.set_xlabel("query latency (microseconds, single thread)")
ax.set_ylabel("recall@10 vs exact search")
ax.set_title(f"Index comparison on {len(xb)} PLIP vectors")
ax.legend()
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("results/index_recall_latency.png", dpi=130)
print("\nsaved -> results/index_study.csv, results/index_recall_latency.png")