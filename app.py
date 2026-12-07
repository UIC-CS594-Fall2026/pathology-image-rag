"""Streamlit demo: same pipeline as scripts/09_demo.py, in a browser.

Run from the project folder:  streamlit run app.py
"""
import json, os, random
import torch
import streamlit as st
from PIL import Image
from transformers import CLIPModel, CLIPProcessor
from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue
from dotenv import load_dotenv
from openai import OpenAI

EXAMPLES = {
    "Cervix slide (6591396f956b4b74)": "6591396f956b4b74",
    "Stomach photo (96dccd6578d8475b)": "96dccd6578d8475b",
    "DNA/histone diagram (7d79ff4fbd5324ef)": "7d79ff4fbd5324ef",
    "Autopsy burn case (787dd3c400c75143)": "787dd3c400c75143",
}
BASE_URLS = {"openai": None, "groq": "https://api.groq.com/openai/v1",
             "gemini": "https://generativelanguage.googleapis.com/v1beta/openai/",
             "anthropic": "https://api.anthropic.com/v1/"}

st.set_page_config(page_title="Pathology Image RAG", layout="wide")


@st.cache_resource
def load_records():
    recs = [json.loads(l) for l in open("data/records.jsonl")]
    clean = [r for r in recs if r["split"] == "test" and r["near_dup_of"] is None
             and len(r["splits_seen"]) == 1]
    return {r["id"]: r for r in recs}, clean


@st.cache_resource
def load_plip():
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = CLIPModel.from_pretrained("vinid/plip").to(device).eval()
    proc = CLIPProcessor.from_pretrained("vinid/plip")
    return model, proc, device


@st.cache_resource
def load_qdrant():
    return QdrantClient(path="data/qdrant")


@st.cache_resource
def load_llm():
    load_dotenv()
    provider = os.environ["LLM_PROVIDER"]
    client = OpenAI(api_key=os.environ[f"{provider.upper()}_API_KEY"],
                    base_url=BASE_URLS[provider])
    return client, os.environ["LLM_MODEL"]


def embed(img):
    model, proc, device = load_plip()
    with torch.no_grad():
        v = model.get_image_features(**proc(images=[img], return_tensors="pt").to(device))
        if not torch.is_tensor(v):
            v = v.image_embeds if hasattr(v, "image_embeds") else v.pooler_output
        v = (v / v.norm(dim=-1, keepdim=True))[0].cpu().numpy()
    return v


def search(v, k):
    train_only = Filter(must=[FieldCondition(key="split", match=MatchValue(value="train"))])
    return load_qdrant().query_points("pathvqa_plip", query=v.tolist(),
                                      query_filter=train_only, limit=k).points


def describe(hits):
    llm, model_name = load_llm()
    context = "\n\n".join(f"Similar image {n}:\n{h.payload['doc']}" for n, h in enumerate(hits, 1))
    prompt = f"""You are helping describe a pathology image that you cannot see.
Below are notes from {len(hits)} visually similar images, retrieved from a reference collection.

{context}

Using only what these notes support, write a 2 to 4 sentence description of what the new image
most likely shows."""
    resp = llm.chat.completions.create(model=model_name,
                                       messages=[{"role": "user", "content": prompt}])
    return resp.choices[0].message.content.strip()


by_id, clean = load_records()

# ---------- sidebar: pick a query ----------
st.sidebar.title("Query image")
source = st.sidebar.radio("Source", ["Example", "Random test image", "Upload"])
query_rec, img = None, None

if source == "Example":
    query_rec = by_id[EXAMPLES[st.sidebar.selectbox("Example", list(EXAMPLES))]]
elif source == "Random test image":
    if st.sidebar.button("Pick another") or "rand_id" not in st.session_state:
        st.session_state.rand_id = random.choice(clean)["id"]
    query_rec = by_id[st.session_state.rand_id]
else:
    up = st.sidebar.file_uploader("Image file", type=["jpg", "jpeg", "png"])
    if up:
        img = Image.open(up).convert("RGB")

k = st.sidebar.slider("Neighbors (k)", 1, 10, 5)
st.sidebar.caption("Search runs on the Qdrant collection `pathvqa_plip`, "
                   "filtered to train images only.")

st.title("Pathology Image RAG")
st.write("PLIP embedding → Qdrant top-k search (train only) → LLM description from the neighbors' notes. "
         "The LLM never sees the image.")

if query_rec:
    img = Image.open(query_rec["path"]).convert("RGB")
if img is None:
    st.info("Upload an image in the sidebar to start.")
    st.stop()

# ---------- query + retrieval ----------
left, right = st.columns([1, 3])
with left:
    st.subheader("Query")
    st.image(img, width="stretch")
    if query_rec:
        st.caption(f"id {query_rec['id']} ({query_rec['split']} split)")

with st.spinner("Embedding with PLIP and searching Qdrant..."):
    hits = search(embed(img), k)

with right:
    st.subheader(f"Top {k} similar train images")
    cols = st.columns(min(k, 5))
    for n, h in enumerate(hits, 1):
        with cols[(n - 1) % len(cols)]:
            st.image(h.payload["path"], width="stretch")
            st.markdown(f"**#{n}** similarity {h.score:.3f}")
            with st.expander("notes"):
                st.text(h.payload["doc"])

# ---------- RAG ----------
st.subheader("Generated description")
key = (query_rec["id"] if query_rec else "upload", k)
if st.button("Generate with LLM"):
    with st.spinner("Asking the LLM..."):
        st.session_state.desc = (key, describe(hits))
if st.session_state.get("desc", (None,))[0] == key:
    st.success(st.session_state.desc[1])

if query_rec:
    st.subheader("Real Q&As for this image (held out, for comparison)")
    for x in query_rec["qa"][:8]:
        st.markdown(f"- **Q:** {x['q']}  \n  **A:** {x['a']}")
