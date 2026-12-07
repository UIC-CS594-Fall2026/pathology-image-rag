import json, math, os, random, re
import numpy as np
from dotenv import load_dotenv

load_dotenv()
tag = re.sub(r"[^a-zA-Z0-9.-]", "_", os.environ["LLM_MODEL"])
SETUPS = ["pathvqa_plip", "pathvqa_clip", "random", "no_context",
          "pathvqa_plip_ranked", "pathvqa_plip_k1"]

def norm(s):
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", str(s).lower()).split())

cache = {}
for l in open(f"data/llm_cache_{tag}.jsonl"):
    c = json.loads(l)
    cache[c["key"]] = c["res"]

recs = [json.loads(l) for l in open("data/records.jsonl")]
test = [(i, r) for i, r in enumerate(recs)
        if r["split"] == "test" and r["near_dup_of"] is None and len(r["splits_seen"]) == 1]
sample = random.Random(0).sample(test, 50)

yn, op = {s: [] for s in SETUPS}, {s: [] for s in SETUPS}
for s in SETUPS:
    for i, r in sample:
        preds = cache[f"{s}|{r['id']}"]["answers"]
        for j, x in enumerate(r["qa"]):
            gold = norm(x["a"])
            pred = norm(preds[j]) if j < len(preds) else ""
            if gold in ("yes", "no"):
                yn[s].append(pred.split()[:1] == [gold])
            else:
                op[s].append(f" {gold} " in f" {pred} ")

def mcnemar(a, b):
    b_ = sum(x and not y for x, y in zip(a, b))  
    c_ = sum(y and not x for x, y in zip(a, b)) 
    n = b_ + c_
    if n == 0:
        return 1.0, b_, c_
    k = min(b_, c_)
    p = 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(p, 1.0), b_, c_

print(f"questions in the 50-image sample: {len(yn['pathvqa_plip'])} yes/no, {len(op['pathvqa_plip'])} open\n")
print("McNemar exact test, PLIP (top 5) vs each condition")
print(f"{'vs':<22}{'yes/no diff':>12}{'p':>8}{'open diff':>12}{'p':>8}")
sig = {}
for s in SETUPS[1:]:
    p1, _, _ = mcnemar(yn["pathvqa_plip"], yn[s])
    p2, _, _ = mcnemar(op["pathvqa_plip"], op[s])
    d1 = np.mean(yn["pathvqa_plip"]) - np.mean(yn[s])
    d2 = np.mean(op["pathvqa_plip"]) - np.mean(op[s])
    sig[s] = {"yes_no_diff": d1, "yes_no_p": p1, "open_diff": d2, "open_p": p2}
    print(f"{s:<22}{d1:>+12.1%}{p1:>8.3f}{d2:>+12.1%}{p2:>8.3f}")

E = np.load("data/emb_plip.npy")
train = [i for i, r in enumerate(recs) if r["split"] == "train"]
in_ctx, correct = [], []
for i, r in sample:
    top = np.argsort(-(E[train] @ E[i]))[:5]
    blob = " " + norm(" ".join(recs[train[t]]["doc"] for t in top)) + " "
    preds = cache[f"pathvqa_plip|{r['id']}"]["answers"]
    for j, x in enumerate(r["qa"]):
        gold = norm(x["a"])
        if gold in ("yes", "no"):
            continue
        pred = norm(preds[j]) if j < len(preds) else ""
        in_ctx.append(f" {gold} " in blob)
        correct.append(f" {gold} " in f" {pred} ")
in_ctx, correct = np.array(in_ctx), np.array(correct)
print(f"\nPLIP top 5, open questions: answer present in retrieved notes for {in_ctx.mean():.1%}")
print(f"  LLM correct when answer IS in the notes:     {correct[in_ctx].mean():.1%}  (n={in_ctx.sum()})")
print(f"  LLM correct when answer is NOT in the notes: {correct[~in_ctx].mean():.1%}  (n={(~in_ctx).sum()})")

os.makedirs("results", exist_ok=True)
json.dump({"mcnemar_vs_plip": sig,
           "answer_in_context_rate": float(in_ctx.mean()),
           "acc_when_in_context": float(correct[in_ctx].mean()),
           "acc_when_not_in_context": float(correct[~in_ctx].mean()) if (~in_ctx).any() else None},
          open("results/analysis.json", "w"), indent=2)
print("\nsaved -> results/analysis.json")