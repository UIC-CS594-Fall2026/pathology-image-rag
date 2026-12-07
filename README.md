# Pathology Image RAG

CS 594: Vector Databases, Fall 2026, UIC (Prof. A. Asudeh)

**Video demo:** https://youtu.be/N14Llq519Xg

## 1. Team

**Dhwani Auvnish Chande**

Responsibilities:

- Data preparation: loading PathVQA, grouping Q&As per image, near-duplicate detection
- Embeddings with PLIP and CLIP
- Vector database setup in Qdrant
- Retrieval, index and RAG evaluation, significance tests, question-type analysis
- Command-line demo and Streamlit app
- Documentation and video

## 2. Project description

Pathology images carry a lot of visual information, but most of them come with little or no descriptive text. The question this project tries to answer is: if we have a collection of pathology images that *do* have text attached, can we take a new image with no text, find the most similar images in the collection using vector search, and use their text to produce a useful description of the new image?

The system does three things:

1. Embeds every pathology image into a vector using an image model (PLIP, and plain CLIP for comparison)
2. Stores the vectors in a vector database (Qdrant) along with each image's text and metadata
3. For a new image, retrieves the top k most similar images and gives their text to an LLM, which writes a description of the new image and answers questions about it

The LLM does not directly see the new image. It uses the retrieved text, the given question, and its existing knowledge to generate answers. Comparing the results with and without retrieved text helps measure how useful retrieval is.

### Key results

- **Retrieval works.** PLIP's nearest neighbor contains the right open-ended answer 36.8% of the time, about 15 times more often than a random image (2.4%).
- **RAG depends on retrieval.** With the PLIP top 5 notes, the LLM gets 48.7% of open-ended answers exactly right, against 9.6% with no notes. All comparisons are significant (McNemar, p < 0.05).
- **It finds the organ, not the details.** Generic questions ("what organ is this?") work well (63.6% retrieval hit at k = 5), but questions about specific findings in one image mostly fail (14.5%).
- **Approximate search improves speed.** HNSW is about 9 times faster than exact search while maintaining a similar answer hit@5 when recall@10 is around 0.95 or higher.

## 3. Dataset and system functionality

### PathVQA

I used [PathVQA](https://huggingface.co/datasets/flaviagiammarino/path-vqa), which pairs pathology images with question/answer pairs. The images come from pathology textbooks and the PEIR digital library.

The dataset card says about 5,000 images, but the rows are one question each, so the same image repeats many times. I grouped rows by an MD5 hash of the image bytes and found **4,288 unique images**:

| split | images | Q&A pairs | yes/no answers |
|---|---|---|---|
| train | 2,599 | 19,660 | 50% |
| validation | 831 | 6,253 | 50% |
| test | 858 | 6,719 | 50% |

For each image, I joined all of its Q&As into one text document. That document is what gets retrieved and shown to the LLM.

### Assumptions and cleaning

- **Train is the knowledge base, test is the "new images."** Only train images are ever retrieved. Test images play the role of images with no text, and their real Q&As are held back for scoring.
- **Near-duplicate removal.** I computed a perceptual hash (pHash) for every image and flagged any validation/test image within Hamming distance 6 of a train image. That flagged 21 validation and 28 test images. One image also appeared in more than one split. All of these are excluded from evaluation, which leaves **830 clean test images**. This reduces the chance of retrieving copies or near-duplicates of the test images during evaluation.
- **Images are not all microscope slides.** PathVQA mixes H&E stained slides, gross photos of whole organs, fluorescence images and textbook diagrams. This turned out to matter a lot (see Evaluation).

### What the system can do

- Given any image (a PathVQA image id or an image file), find its k most similar train images with similarity scores
- Generate a short text description of the image from the retrieved notes
- Show the query, its neighbors, the description and the real Q&As side by side, either in the terminal (`09_demo.py`, which also saves a picture) or in a browser (`app.py`, a Streamlit app with image upload and a k slider)
- Run batch evaluation of retrieval quality, index types and the full RAG pipeline against several baselines

## 4. System architecture

```mermaid
flowchart TB
    subgraph Indexing [Indexing, runs once]
        A[PathVQA parquet files] --> B[01 prepare data<br/>group Q&As per image<br/>near-dup check]
        B --> C[02 embed images<br/>PLIP and CLIP]
        C --> D[(03 Qdrant<br/>vectors + text + split metadata)]
    end
    subgraph Query [Query, per new image]
        E[New image] --> F[PLIP embedding]
        F --> G[Top-k search<br/>filter: split = train]
        D --> G
        G --> H[Notes from k similar images]
        H --> I[LLM]
        I --> J[Description + answers]
    end
```

**Embedding generation.** Each image goes through the image encoder of PLIP (`vinid/plip`), a CLIP model fine-tuned on pathology image/text pairs. Vectors are 512-dimensional and L2-normalized, so cosine similarity is just a dot product. I also embedded everything with `openai/clip-vit-base-patch32` to check whether the pathology-specific model actually helps.

**Vector storage and retrieval.** Vectors go into Qdrant, one collection per embedding model (`pathvqa_plip`, `pathvqa_clip`). Each point stores a payload with the image id, split, file path, its Q&A document, and the near-duplicate flags. At query time I search with a payload filter `split = train`, so test images can never retrieve themselves or other test images. This uses the database's filtering instead of keeping separate indexes per split.

**RAG.** The k retrieved documents are put into a prompt that tells the LLM it cannot see the image, gives it the notes from similar images, and asks for a short description plus answers to the test image's questions in JSON. The LLM is `openai/gpt-oss-120b` served through Groq's API.

## 5. Implementation details

| component | choice | why |
|---|---|---|
| Vector DB | Qdrant (`qdrant-client`, local mode) | Runs inside Python with no server, supports payload filtering, which I needed for train-only search |
| Image embeddings | PLIP (`vinid/plip`), CLIP ViT-B/32 as baseline | PLIP was suggested and is trained on pathology; CLIP shows whether domain training matters |
| Distance | Cosine | Standard for CLIP-style embeddings |
| LLM | `openai/gpt-oss-120b` via Groq | Free tier, OpenAI-compatible API |
| Near-duplicate check | pHash (`imagehash`), Hamming distance at most 6 | Cheap and catches resized or re-encoded copies |
| Index study | FAISS (`faiss-cpu`): `IndexFlatIP`, `IndexHNSWFlat`, `IndexIVFFlat` | Lets me compare exact, graph-based and cluster-based search on the same vectors |
| Significance tests | Exact McNemar test (paired, per question) | The conditions answer the same questions, so a paired test is the right one |
| Demo UI | Streamlit | A browser view of the same pipeline for the video |
| Other libraries | `pandas`, `numpy`, `torch`, `transformers`, `huggingface_hub`, `openai`, `python-dotenv`, `matplotlib`, `pillow`, `tqdm` | |

Some design decisions worth explaining:

- **Exact search in the main pipeline.** Qdrant's local mode does exact nearest-neighbor search. A Qdrant server would use HNSW instead, so I tested what that would change with FAISS (section 8.3): at this size, exact search takes about 100 microseconds per query, and a well-tuned HNSW index gives the same answer quality about 9 times faster.
- **k = 5.** I selected k = 5 as a balance between retrieval coverage and the amount of context passed to the LLM. Although retrieval improves at k = 10, including more documents could introduce irrelevant information and increase token usage.
- **LLM provider is configurable.** The provider and model come from `.env`, and the code uses the OpenAI client, which works with Groq, OpenAI, Gemini and Anthropic.
- **Caching.** Groq's free tier allows 200,000 tokens per day, which I hit during the first run. Every LLM answer is cached in `data/llm_cache_<model>.jsonl`, so reruns only call the API for missing results, and the script stops cleanly when the daily limit is hit.

## 6. Installation and dependencies

**Requirements**

- Tested on macOS (MacBook Pro 13-inch 2022, Apple M2, 8 GB RAM) with Python 3.13. Embeddings ran on the Apple GPU through PyTorch's `mps` backend; on other machines they fall back to CPU.
- About 3 GB of free disk space (dataset, images, models)
- A Groq API key (free) for the LLM. Any OpenAI-compatible provider works by changing `.env`.
- Python packages are listed in `requirements.txt`.

**Setup**

```bash
git clone https://github.com/UIC-CS594-Fall2026/pathology-image-rag.git
cd pathology-image-rag
python3 -m venv ~/venvs/pathrag
source ~/venvs/pathrag/bin/activate
pip install -r requirements.txt
cp .env.example .env        # then put your Groq API key in .env
```

I keep the virtual environment outside the project folder (`~/venvs/pathrag`). My Desktop is synced with iCloud, and when the disk filled up, iCloud offloaded files from a `.venv` inside the project, which made `import transformers` hang. Keeping the environment out of synced folders avoids this.

**Configuration (`.env`)**

| variable | example | meaning |
|---|---|---|
| `LLM_PROVIDER` | `groq` | `groq`, `openai`, `gemini` or `anthropic` |
| `LLM_MODEL` | `openai/gpt-oss-120b` | model name at that provider |
| `LLM_SLEEP` | `2` | seconds between calls, to stay under rate limits |
| `GROQ_API_KEY` | | key for the chosen provider (`<PROVIDER>_API_KEY`) |

## 7. Running the system

Run every command from the project folder, in this order. Scripts 01 to 03 build the system, 04 to 08 evaluate it, and 09 plus `app.py` are the demos.

| step | command | what it does | output |
|---|---|---|---|
| 01 | `python3 scripts/01_prepare_data.py` | downloads PathVQA, groups Q&As per image, near-duplicate check | `data/records.jsonl`, `data/images/` |
| 02 | `python3 scripts/02_embed_images.py` | PLIP embeddings | `data/emb_plip.npy` |
| 02 | `python3 scripts/02_embed_images.py openai/clip-vit-base-patch32` | CLIP embeddings | `data/emb_clip-vit-base-patch32.npy` |
| 03 | `python3 scripts/03_build_index.py plip` | Qdrant collection for PLIP | `data/qdrant/` |
| 03 | `python3 scripts/03_build_index.py clip-vit-base-patch32` | Qdrant collection for CLIP | `data/qdrant/` |
| 04 | `python3 scripts/04_eval_retrieval.py` | retrieval evaluation, all 830 clean test images | `data/results_retrieval.json` |
| 05 | `python3 scripts/05_index_study.py` | exact vs HNSW vs IVF with FAISS | `results/index_study.csv`, `results/index_recall_latency.png` |
| 06 | `python3 scripts/06_rag_eval.py 50` | RAG evaluation on 50 test images, 6 conditions (calls the LLM) | `data/results_rag_<model>_n50.json` |
| 07 | `python3 scripts/07_analysis.py` | McNemar tests and answer-in-context analysis | `results/analysis.json` |
| 08 | `python3 scripts/08_question_types.py` | generic vs descriptive questions | `results/question_types.json` |

The result files from my runs are copied into `results/`, and the demo pictures are in `docs/images/`.

**Demo in the terminal** (prints the neighbors, the description and the real Q&As, and saves `data/demo_<id>.png`):

```bash
python3 scripts/09_demo.py                     # random clean test image
python3 scripts/09_demo.py 6591396f956b4b74    # a specific PathVQA image id
python3 scripts/09_demo.py path/to/image.jpg   # any image file
```

**Demo in the browser** (Streamlit):

```bash
python3 -m streamlit run app.py
```

It opens at `http://localhost:8501`. Pick one of the example images, a random test image, or upload your own, then press "Generate with LLM". Use `python3 -m streamlit` from the activated environment rather than a bare `streamlit` command, which may belong to a different Python install. Qdrant local mode lets only one program open `data/qdrant` at a time, so stop the app before running `09_demo.py`.

## 8. Evaluation

### 8.1 Setup and metrics

- **Knowledge base:** the 2,599 train images. **Queries:** the 830 clean test images.
- **Main metric:** for each test image, its **open-ended** answers are checked against the text of the retrieved neighbors (retrieval) or against the LLM's answers (RAG). Yes/no answers are reported separately, since "yes" appears in almost every document.
  - **Exact hit:** the full answer phrase appears (after lowercasing and removing punctuation)
  - **Word recall:** fraction of the answer's content words that appear
- **Baselines:** CLIP instead of PLIP, k random train documents, and (for RAG) no documents at all.
- **RAG sample:** a fixed random sample of 50 clean test images (197 yes/no and 187 open-ended questions), because of the LLM API's daily token limit.

### 8.2 Retrieval (all 830 clean test images)

| setup | k=1 | k=3 | k=5 | k=10 |
|---|---|---|---|---|
| PLIP exact hit | **36.8%** | **47.4%** | **51.5%** | **56.6%** |
| CLIP exact hit | 30.7% | 42.1% | 46.7% | 52.8% |
| random exact hit | 2.4% | 6.1% | 9.9% | 19.1% |
| PLIP word recall | **40.5%** | **53.5%** | **59.3%** | **66.8%** |
| CLIP word recall | 34.3% | 47.9% | 54.1% | 62.7% |
| random word recall | 3.2% | 8.3% | 13.7% | 25.8% |

Retrieval clearly works: at k=1, PLIP's nearest neighbor contains the exact answer about 15 times more often than a random image. PLIP beats CLIP at every k, but only by 4 to 6 points, so domain-specific training helps less than I expected. A likely reason is that PathVQA is mostly textbook figures, while PLIP was trained on pathology images shared on social media.

### 8.3 Index study: exact vs HNSW vs IVF

The main pipeline uses exact search, so I wanted to know what approximate indexes would change. Using FAISS on the same 2,599 PLIP train vectors and 830 clean test queries, I compared:

- **Exact** (`IndexFlatIP`): checks every vector, used as ground truth
- **HNSW** (`IndexHNSWFlat`): M = 4, 8, 16, 32 with efConstruction 100, and efSearch from 4 to 128
- **IVF** (`IndexIVFFlat`): nlist = 16, 32, 64, and nprobe from 1 to 16

For each setting I measured recall@10 against exact search, query latency (one query at a time, single thread), build time and index size. I also measured **answer hit@5**, the share of open-ended answers that still appear in the top 5 retrieved documents. That shows whether an index's mistakes actually hurt the RAG task, not just whether it returns different neighbors.

![recall vs latency](results/index_recall_latency.png)

Selected settings (full table in `results/index_study.csv`):

| index | setting | build | latency | recall@10 | answer hit@5 |
|---|---|---|---|---|---|
| exact | | 0.5 ms | 102 µs | 1.000 | 0.515 |
| HNSW | M=16, ef=8 | 127 ms | **10 µs** | 0.929 | 0.516 |
| HNSW | M=8, ef=16 | 127 ms | 12 µs | 0.963 | 0.512 |
| HNSW | M=16, ef=32 | 127 ms | 21 µs | 0.998 | 0.515 |
| IVF | nlist=32, nprobe=4 | 4 ms | 20 µs | 0.954 | 0.510 |
| IVF | nlist=64, nprobe=8 | 6 ms | 21 µs | 0.977 | 0.513 |
| HNSW | M=4, ef=8 (too low) | 113 ms | 8 µs | 0.756 | 0.461 |
| HNSW | M=4, ef=4 (too low) | 113 ms | 6 µs | 0.586 | 0.412 |

What I found:

- **Approximate search is much faster, even at this size.** HNSW reaches 0.96 recall at 12 µs, about 9 times faster than exact search.
- **HNSW beat IVF on speed at every recall level,** but IVF builds about 25 times faster (4 to 6 ms vs about 125 ms).
- **Answer quality holds until recall drops below about 0.95.** Above that, answer hit@5 stays within one point of exact search (0.51). Below, it falls quickly: 0.46 at recall 0.76, 0.41 at 0.59.
- **Index size hardly differs** (5.3 to 6.0 MB).

### 8.4 RAG (50-image sample)

I ran the full pipeline on the 50 sampled test images under six conditions, scoring the LLM's answers against each image's real Q&As:

| condition | yes/no accuracy | open exact | open word recall |
|---|---|---|---|
| **PLIP, top 5** | **85.3%** | **48.7%** | **55.4%** |
| CLIP, top 5 | 78.2% | 34.2% | 39.7% |
| 5 random documents | 65.5% | 20.3% | 26.2% |
| no documents | 75.6% | 9.6% | 17.0% |
| PLIP, top 5, with ranks and scores | 70.6% | 36.4% | 41.2% |
| PLIP, top 1 only | 66.5% | 31.6% | 34.6% |

Since every condition answers the same questions, I compared PLIP (top 5) against each other condition with an exact McNemar test:

| PLIP top 5 vs | yes/no difference | p | open exact difference | p |
|---|---|---|---|---|
| CLIP top 5 | +7.1 pts | 0.020 | +14.4 pts | < 0.001 |
| random documents | +19.8 pts | < 0.001 | +28.3 pts | < 0.001 |
| no documents | +9.6 pts | 0.007 | +39.0 pts | < 0.001 |
| ranked + scores | +14.7 pts | < 0.001 | +12.3 pts | < 0.001 |
| top 1 only | +18.8 pts | < 0.001 | +17.1 pts | < 0.001 |

Every difference is significant at p < 0.05, so even with only 50 images, PLIP top 5 is better than all other conditions and the gaps are not noise.

What this shows:

- **Retrieval is what makes it work.** Open-ended: 48.7% with PLIP notes vs 9.6% with none.
- **The LLM mostly copies from retrieval.** The answer was in the PLIP top 5 notes for 51.9% of open questions. When it was there, the LLM was right 76.3% of the time; when not, 18.9%.
- **Wrong context is worse than no context.** On yes/no, random notes (65.5%) lose to no notes (75.6%).
- **Yes/no is a leaky metric.** PathVQA questions often contain their own answer ("does this image show X, Y and Z?"), so the LLM gets 75.6% blind. Open-ended accuracy is the more honest number.

### 8.5 Generic vs descriptive questions

Looking at the questions, many open-ended ones are asked in exactly the same words about many images ("what organ is present?", "what does this image show?"), while others are about one specific image ("what is the arrow pointing to?"). I split them by counting how often each question's wording appears in the train set:

- **Generic:** the same wording is asked about 20 or more train images. 2,370 of the 3,217 open test questions (74%).
- **Descriptive:** everything else. 847 questions (26%).

Retrieval, all 830 test images (exact hit):

| question type | n | PLIP k=1 | PLIP k=5 | random k=5 |
|---|---|---|---|---|
| generic | 2,370 | 45.1% | **63.6%** | 15.1% |
| descriptive | 847 | 9.0% | 14.5% | 2.0% |

RAG, 50-image sample (open exact):

| question type | n | PLIP | CLIP | random | none |
|---|---|---|---|---|---|
| generic | 140 | **55.7%** | 37.1% | 18.6% | 5.7% |
| descriptive | 47 | 27.7% | 25.5% | 25.5% | 21.3% |

Almost all of the system's success comes from generic questions. For those, PLIP RAG is about 10 times better than no context. For descriptive questions, retrieval still beats random (14.5% vs 2.0%), but the absolute numbers are low, and in RAG the conditions are within a few points of each other. Since there are only 47 descriptive questions in the RAG sample, it is difficult to draw strong conclusions from these differences. The main message: **the system identifies the organ or body system well, but it cannot recover the specific findings of a particular image.**

### 8.6 A hypothesis that failed

The demo examples (below) suggested the LLM was ignoring the best match and going with whatever most neighbors agreed on. So I tested two fixes: telling the LLM the ranks and similarity scores and to trust the top match, and giving it only the top 1. **Both were worse** (36.4% and 31.6% vs 48.7%). Top 1 alone simply has the answer less often (36.8% vs 51.5%), and "trust the top match" made the LLM behave like k=1. On average, agreement among several neighbors is more useful than the single closest one, even though it fails on specific examples.

### 8.7 Qualitative examples

**Success at retrieval, failure at description (cervix, H&E slide).** The nearest neighbor is exactly right (cervix, squamous metaplasia) and all neighbors are visually similar H&E tissue, but they come from four different organs. The LLM went with the majority (two lung neighbors) and described lung tissue with CMV infection, even inventing visual details it never saw.

![cervix example](docs/images/demo_6591396f956b4b74.png)

**Retrieval by photo style (stomach, gross specimen).** All neighbors are gross organ photos on the same blue background with a ruler, from different organs. Neighbor #2 is actually the same specimen, a different crop that pHash did not catch.

![stomach example](docs/images/demo_96dccd6578d8475b.png)

**Nothing relevant to find (DNA/histone diagram).** The query is a 3D molecular rendering. The neighbors are other non-slide figures: fluorescence images and textbook drawings of the liver. The LLM confidently described liver tissue with chronic hepatitis, because two drawings were of liver and the text does not say they are drawings.

![diagram example](docs/images/demo_7d79ff4fbd5324ef.png)

### 8.8 What worked and what didn't

**Worked:** PLIP retrieval finds the right answer far above chance, RAG turns that into much better answers than the LLM alone (all significant), Qdrant's payload filter kept the evaluation clean, and HNSW/IVF give large speedups with no loss in answer quality.

**Didn't work:** the LLM can't tell a strong match from a weak one. Its confidence follows how much the neighbors agree, and it was most confident on the diagram, where retrieval was weakest. The ranked-prompt fix did not help, and specific findings are mostly not recovered.

## 9. Known limitations

- **Descriptive questions are not solved.** The system names the organ but rarely the specific finding (section 8.5).
- **Small RAG evaluation.** 50 test images, because of Groq's free-tier limit of 200,000 tokens per day. The ordering of conditions is clear, but the exact percentages would move with more images.
- **Leakage remains.** pHash misses crops and re-shots of the same specimen (like the stomach example), so some retrieval success comes from same-case pairs.
- **Embeddings group by image type before content.** Gross photos match gross photos and diagrams match diagrams, often regardless of organ. The text doesn't say what kind of image it describes, so the LLM can't tell either.
- **Metrics are based on string matching.** Correct answers written differently may be counted as incorrect, while incorrect answers containing the expected words may be counted as correct.
- **Small index study.** 2,599 vectors on one laptop. The HNSW vs IVF ranking can change at millions of vectors.
- **Possible pretraining overlap.** PLIP and CLIP may have seen some of these images during their own training.

## 10. AI usage

See [`AI_USAGE.md`](AI_USAGE.md).
