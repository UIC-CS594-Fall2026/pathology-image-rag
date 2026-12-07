import json, random, re
import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue

STOP = set("the a an of in and or with to is are on for by at from as this that these those be its it".split())

def norm(s):
    return re.sub(r"[^a-z0-9 ]", " ", str(s).lower())

def words(s):
    return [w for w in norm(s).split() if w not in STOP]

def score(answers, docs):
    blob = " " + " ".join(norm(" ".join(docs)).split()) + " "
    blob_words = set(blob.split())
    exact = [(" " + " ".join(norm(a).split()) + " ") in blob for a in answers]
    rec = []
    for a in answers:
        w = words(a)
        if w:
            rec.append(sum(x in blob_words for x in w) / len(w))
    return np.mean(exact), (np.mean(rec) if rec else 0.0)

recs = [json.loads(l) for l in open("data/records.jsonl")]
test = [(i, r) for i, r in enumerate(recs)
        if r["split"] == "test" and r["near_dup_of"] is None and len(r["splits_seen"]) == 1]
train_docs = [r["doc"] for r in recs if r["split"] == "train"]
print("clean test images:", len(test))

client = QdrantClient(path="data/qdrant")
train_only = Filter(must=[FieldCondition(key="split", match=MatchValue(value="train"))])
E = {"pathvqa_plip": np.load("data/emb_plip.npy"),
     "pathvqa_clip": np.load("data/emb_clip-vit-base-patch32.npy")}

KS = [1, 3, 5, 10]
rng = random.Random(0)
results = {}

for setup in ["pathvqa_plip", "pathvqa_clip", "random"]:
    rows = {k: [] for k in KS}
    for i, r in test:
        answers = [x["a"] for x in r["qa"] if str(x["a"]).lower() not in ("yes", "no")]
        if not answers:
            continue
        if setup == "random":
            docs = rng.sample(train_docs, 10)
        else:
            hits = client.query_points(setup, query=E[setup][i].tolist(),
                                       query_filter=train_only, limit=10).points
            docs = [h.payload["doc"] for h in hits]
        for k in KS:
            rows[k].append(score(answers, docs[:k]))
    results[setup] = {}
    for k in KS:
        arr = np.array(rows[k])
        results[setup][k] = {"exact_hit": float(arr[:, 0].mean()), "word_recall": float(arr[:, 1].mean())}

print(f"\n{'setup':<14}{'k':>4}{'exact hit':>12}{'word recall':>14}")
for setup, byk in results.items():
    for k, m in byk.items():
        print(f"{setup:<14}{k:>4}{m['exact_hit']:>12.1%}{m['word_recall']:>14.1%}")

json.dump(results, open("data/results_retrieval.json", "w"), indent=2)
print("\nsaved -> data/results_retrieval.json")
client.close()