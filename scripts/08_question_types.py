import json, os, random, re
from collections import Counter
import numpy as np
from dotenv import load_dotenv

def norm(s):
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", str(s).lower()).split())

recs = [json.loads(l) for l in open("data/records.jsonl")]
E = np.load("data/emb_plip.npy")
train = [i for i, r in enumerate(recs) if r["split"] == "train"]
test = [(i, r) for i, r in enumerate(recs) if r["split"] == "test"
        and r["near_dup_of"] is None and len(r["splits_seen"]) == 1]

qcount = Counter(norm(x["q"]) for i in train for x in recs[i]["qa"])
GENERIC_MIN = 20
def qtype(q):
    return "generic" if qcount[norm(q)] >= GENERIC_MIN else "descriptive"

print("most common generic questions in train:")
for q, c in qcount.most_common(8):
    print(f"  {c:>5}x  {q}")

rng = random.Random(0)
stats = {t: {"plip_k1": [], "plip_k5": [], "random_k5": []} for t in ["generic", "descriptive"]}
for i, r in test:
    order = np.argsort(-(E[train] @ E[i]))
    top1 = " " + norm(recs[train[order[0]]]["doc"]) + " "
    top5 = " " + norm(" ".join(recs[train[k]]["doc"] for k in order[:5])) + " "
    rnd5 = " " + norm(" ".join(recs[train[k]]["doc"] for k in rng.sample(range(len(train)), 5))) + " "
    for x in r["qa"]:
        gold = norm(x["a"])
        if gold in ("yes", "no") or not gold:
            continue
        t = qtype(x["q"])
        g = f" {gold} "
        stats[t]["plip_k1"].append(g in top1)
        stats[t]["plip_k5"].append(g in top5)
        stats[t]["random_k5"].append(g in rnd5)

print(f"\nRETRIEVAL, open questions, all {len(test)} clean test images (answer present in retrieved notes)")
print(f"{'type':<13}{'n':>6}{'PLIP k=1':>11}{'PLIP k=5':>11}{'random k=5':>12}")
out = {"generic_min_count": GENERIC_MIN, "retrieval": {}, "rag": {}}
for t, s in stats.items():
    n = len(s["plip_k5"])
    row = {k: float(np.mean(v)) for k, v in s.items()}
    out["retrieval"][t] = {"n": n, **row}
    print(f"{t:<13}{n:>6}{row['plip_k1']:>11.1%}{row['plip_k5']:>11.1%}{row['random_k5']:>12.1%}")

load_dotenv()
tag = re.sub(r"[^a-zA-Z0-9.-]", "_", os.environ["LLM_MODEL"])
cache = {}
for l in open(f"data/llm_cache_{tag}.jsonl"):
    c = json.loads(l)
    cache[c["key"]] = c["res"]
sample = random.Random(0).sample(test, 50)

print("\nRAG, open questions, 50-image pilot (open exact accuracy)")
setups = ["pathvqa_plip", "pathvqa_clip", "random", "no_context"]
print(f"{'type':<13}{'n':>6}" + "".join(f"{s.replace('pathvqa_', ''):>12}" for s in setups))
for t in ["generic", "descriptive"]:
    acc = {}
    n = 0
    for s in setups:
        hits = []
        for i, r in sample:
            preds = cache[f"{s}|{r['id']}"]["answers"]
            for j, x in enumerate(r["qa"]):
                gold = norm(x["a"])
                if gold in ("yes", "no") or not gold or qtype(x["q"]) != t:
                    continue
                pred = norm(preds[j]) if j < len(preds) else ""
                hits.append(f" {gold} " in f" {pred} ")
        acc[s] = float(np.mean(hits)) if hits else 0.0
        n = len(hits)
    out["rag"][t] = {"n": n, **acc}
    print(f"{t:<13}{n:>6}" + "".join(f"{acc[s]:>12.1%}" for s in setups))

os.makedirs("results", exist_ok=True)
json.dump(out, open("results/question_types.json", "w"), indent=2)
print("\nsaved -> results/question_types.json")