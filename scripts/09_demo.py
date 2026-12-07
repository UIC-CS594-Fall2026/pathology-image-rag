import json, os, random, sys
import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor
from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue
from dotenv import load_dotenv
from openai import OpenAI
import matplotlib.pyplot as plt

K = 5

recs = [json.loads(l) for l in open("data/records.jsonl")]
by_id = {r["id"]: r for r in recs}
arg = sys.argv[1] if len(sys.argv) > 1 else None

if arg and os.path.isfile(arg):        
    query_path, query_rec = arg, None
elif arg in by_id:                       
    query_rec = by_id[arg]
    query_path = query_rec["path"]
else:                                    
    clean = [r for r in recs if r["split"] == "test" and r["near_dup_of"] is None
             and len(r["splits_seen"]) == 1]
    query_rec = random.choice(clean)
    query_path = query_rec["path"]
print("query image:", query_path)

device = "mps" if torch.backends.mps.is_available() else "cpu"
model = CLIPModel.from_pretrained("vinid/plip").to(device).eval()
proc = CLIPProcessor.from_pretrained("vinid/plip")
img = Image.open(query_path).convert("RGB")
with torch.no_grad():
    v = model.get_image_features(**proc(images=[img], return_tensors="pt").to(device))
    if not torch.is_tensor(v):
        v = v.image_embeds if hasattr(v, "image_embeds") else v.pooler_output
    v = (v / v.norm(dim=-1, keepdim=True))[0].cpu().numpy()

client = QdrantClient(path="data/qdrant")
train_only = Filter(must=[FieldCondition(key="split", match=MatchValue(value="train"))])
hits = client.query_points("pathvqa_plip", query=v.tolist(),
                           query_filter=train_only, limit=K).points
client.close()

print(f"\ntop {K} similar train images:")
for n, h in enumerate(hits, 1):
    print(f"  #{n}  score {h.score:.3f}  {h.payload['doc'].splitlines()[0][:100]}")

load_dotenv()
provider = os.environ["LLM_PROVIDER"]
base_urls = {"openai": None, "groq": "https://api.groq.com/openai/v1",
             "gemini": "https://generativelanguage.googleapis.com/v1beta/openai/",
             "anthropic": "https://api.anthropic.com/v1/"}
llm = OpenAI(api_key=os.environ[f"{provider.upper()}_API_KEY"], base_url=base_urls[provider])

context = "\n\n".join(f"Similar image {n}:\n{h.payload['doc']}" for n, h in enumerate(hits, 1))
prompt = f"""You are helping describe a pathology image that you cannot see.
Below are notes from {K} visually similar images, retrieved from a reference collection.

{context}

Using only what these notes support, write a 2 to 4 sentence description of what the new image
most likely shows."""

resp = llm.chat.completions.create(model=os.environ["LLM_MODEL"],
                                   messages=[{"role": "user", "content": prompt}])
print("\ngenerated description:\n" + resp.choices[0].message.content.strip())

if query_rec:
    print(f"\nactual Q&As for this image ({query_rec['split']} split):")
    for x in query_rec["qa"][:6]:
        print(f"  Q: {x['q']}  A: {x['a']}")

fig, axes = plt.subplots(1, K + 1, figsize=(3 * (K + 1), 3.4))
axes[0].imshow(img)
axes[0].set_title("query", fontsize=11, fontweight="bold")
for ax, (n, h) in zip(axes[1:], enumerate(hits, 1)):
    ax.imshow(Image.open(h.payload["path"]).convert("RGB"))
    ax.set_title(f"#{n}  sim {h.score:.2f}", fontsize=10)
for ax in axes:
    ax.axis("off")
plt.tight_layout()
name = query_rec["id"] if query_rec else os.path.splitext(os.path.basename(query_path))[0]
out = f"data/demo_{name}.png"
plt.savefig(out, dpi=120)
print("\nsaved picture ->", out)