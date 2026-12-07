import json, os, random, re, sys, time
import numpy as np
from dotenv import load_dotenv
from openai import OpenAI
from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue
from tqdm import tqdm

load_dotenv()
PROVIDER = os.environ["LLM_PROVIDER"]
MODEL = os.environ["LLM_MODEL"]
SLEEP = float(os.getenv("LLM_SLEEP", "0"))
BASE_URLS = {
    "openai": None,
    "groq": "https://api.groq.com/openai/v1",
    "gemini": "https://generativelanguage.googleapis.com/v1beta/openai/",
    "anthropic": "https://api.anthropic.com/v1/",
}
llm = OpenAI(api_key=os.environ[f"{PROVIDER.upper()}_API_KEY"], base_url=BASE_URLS[PROVIDER])
print("LLM:", PROVIDER, MODEL)

N = int(sys.argv[1]) if len(sys.argv) > 1 else 50  
K = 5
SETUPS = ["pathvqa_plip", "pathvqa_clip", "random", "no_context",
          "pathvqa_plip_ranked", "pathvqa_plip_k1"]

PROMPT = """You are helping describe a pathology image that you cannot see.
Below are notes from {k} visually similar images, retrieved from a reference collection.

{context}

Using only what these notes support:
1. Write a 2 to 4 sentence description of what the new image most likely shows.
2. Answer each question below as briefly as possible (a few words, or yes/no). If the notes give no basis, make your best guess.

Questions:
{questions}

Reply with JSON only, in this format: {{"description": "...", "answers": ["...", "..."]}}"""

RANK_NOTE = ("The notes are ordered from most to least similar. Trust the most similar "
             "image most, and do not treat agreement among less similar images as "
             "stronger evidence than the top match.\n\n")

STOP = set("the a an of in and or with to is are on for by at from as this that these those be its it".split())

def norm(s):
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", str(s).lower()).split())

def words(s):
    return [w for w in norm(s).split() if w not in STOP]

class DailyLimit(Exception):
    pass

def ask(prompt):
    err = None
    for attempt in range(3):
        try:
            resp = llm.chat.completions.create(model=MODEL,
                                               messages=[{"role": "user", "content": prompt}])
            text = resp.choices[0].message.content
            time.sleep(SLEEP)
            return json.loads(text[text.find("{"): text.rfind("}") + 1])
        except Exception as e:
            if "per day" in str(e):
                raise DailyLimit(str(e)[:250])
            err = e
            time.sleep(5 * (attempt + 1))
    print("failed:", err)
    return None

recs = [json.loads(l) for l in open("data/records.jsonl")]
test = [(i, r) for i, r in enumerate(recs)
        if r["split"] == "test" and r["near_dup_of"] is None and len(r["splits_seen"]) == 1]
base = random.Random(0).sample(test, min(50, len(test)))  
base_ids = {r["id"] for _, r in base}
rest = [t for t in test if t[1]["id"] not in base_ids]
random.Random(1).shuffle(rest)
sample = (base + rest)[:N]
train_docs = [r["doc"] for r in recs if r["split"] == "train"]

tag = re.sub(r"[^a-zA-Z0-9.-]", "_", MODEL)
CACHE = f"data/llm_cache_{tag}.jsonl"
cache = {}
if os.path.exists(CACHE):
    for l in open(CACHE):
        c = json.loads(l)
        cache[c["key"]] = c["res"]
cache_f = open(CACHE, "a")

def save(key, res):
    cache[key] = res
    cache_f.write(json.dumps({"key": key, "res": res}) + "\n")
    cache_f.flush()

for setup in SETUPS:
    old = f"data/rag_outputs_{tag}_{setup}.jsonl"
    if os.path.exists(old):
        for l in open(old):
            o = json.loads(l)
            key = f"{setup}|{o['image_id']}"
            if o.get("preds") and key not in cache:
                save(key, {"description": o["description"], "answers": o["preds"]})

client = QdrantClient(path="data/qdrant")
train_only = Filter(must=[FieldCondition(key="split", match=MatchValue(value="train"))])
E = {"pathvqa_plip": np.load("data/emb_plip.npy"),
     "pathvqa_clip": np.load("data/emb_clip-vit-base-patch32.npy")}

try:
    for setup in SETUPS:
        todo = [(i, r) for i, r in sample if f"{setup}|{r['id']}" not in cache]
        for i, r in tqdm(todo, desc=f"{setup} ({len(todo)} left)"):
            k = 1 if setup.endswith("_k1") else K
            if setup == "no_context":
                context = "(no notes available)"
            elif setup == "random":
                docs = random.Random(r["id"]).sample(train_docs, K)
                context = "\n\n".join(f"Similar image {j + 1}:\n{d}" for j, d in enumerate(docs))
            else:
                coll = "pathvqa_clip" if setup == "pathvqa_clip" else "pathvqa_plip"
                hits = client.query_points(coll, query=E[coll][i].tolist(),
                                           query_filter=train_only, limit=k).points
                if setup.endswith("_ranked"):
                    context = RANK_NOTE + "\n\n".join(
                        f"Similar image {j + 1} (similarity {h.score:.3f}):\n{h.payload['doc']}"
                        for j, h in enumerate(hits))
                else:
                    context = "\n\n".join(f"Similar image {j + 1}:\n{h.payload['doc']}"
                                          for j, h in enumerate(hits))
            questions = "\n".join(f"{j + 1}. {x['q']}" for j, x in enumerate(r["qa"]))
            res = ask(PROMPT.format(k=k, context=context, questions=questions))
            if res and res.get("answers"):
                save(f"{setup}|{r['id']}", res)
except DailyLimit as e:
    print("\nHit the daily token limit. Everything so far is saved.")
    print("Rerun the same command later and it will continue where it stopped.\n")
    print(e)
    client.close()
    sys.exit()
client.close()

summary = {"provider": PROVIDER, "model": MODEL, "n_images": len(sample), "k": K, "results": {}}
for setup in SETUPS:
    yn_correct, yn_total, open_exact, open_recall, missing = 0, 0, [], [], 0
    out = open(f"data/rag_outputs_{tag}_{setup}.jsonl", "w")
    for i, r in sample:
        res = cache.get(f"{setup}|{r['id']}")
        if not res:
            missing += 1
            continue
        preds = res.get("answers", [])
        for j, x in enumerate(r["qa"]):
            gold = norm(x["a"])
            pred = norm(preds[j]) if j < len(preds) else ""
            if gold in ("yes", "no"):
                yn_total += 1
                yn_correct += pred.split()[:1] == [gold]
            else:
                open_exact.append(f" {gold} " in f" {pred} ")
                gw = words(gold)
                if gw:
                    open_recall.append(sum(w in pred.split() for w in gw) / len(gw))
        out.write(json.dumps({"image_id": r["id"], "path": r["path"],
                              "description": res.get("description", ""),
                              "qa": r["qa"], "preds": preds}) + "\n")
    out.close()
    summary["results"][setup] = {"yes_no_acc": yn_correct / max(yn_total, 1),
                                 "open_exact": float(np.mean(open_exact)) if open_exact else 0.0,
                                 "open_word_recall": float(np.mean(open_recall)) if open_recall else 0.0,
                                 "missing": missing}

print(f"\n{'setup':<22}{'yes/no acc':>12}{'open exact':>12}{'open recall':>13}{'missing':>9}")
for s, m in summary["results"].items():
    print(f"{s:<22}{m['yes_no_acc']:>12.1%}{m['open_exact']:>12.1%}"
          f"{m['open_word_recall']:>13.1%}{m['missing']:>9}")
json.dump(summary, open(f"data/results_rag_{tag}_n{N}.json", "w"), indent=2)