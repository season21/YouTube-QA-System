# ▶ YouTube Q&A System — Hybrid RAG

A production-ready question-answering system for YouTube videos using
**Hybrid Retrieval** (FAISS semantic search + BM25 keyword search) and
**flan-t5-base** for answer generation. Built with Streamlit.

---

## Architecture

```
YouTube URL
     │
     ▼
youtube-transcript-api  →  raw segments [{text, start, duration}]
     │
     ▼
utils.chunk_transcript()  →  overlapping chunks with timestamps
     │
     ├──► HybridRetriever._build_faiss()  →  FAISS IndexFlatIP (cosine)
     │         all-MiniLM-L6-v2 embeddings
     │
     └──► HybridRetriever._build_bm25()   →  BM25Okapi index
     │
     ▼  (at query time)
HybridRetriever.retrieve()
     │  1. Over-fetch candidates from FAISS + BM25
     │  2. Union candidate sets
     │  3. Normalise scores to [0,1]
     │  4. Blend:  score = α·faiss + (1-α)·bm25
     │  5. Return top-k
     ▼
QAPipeline.answer()
     │  Prompt:  "[mm:ss] chunk1\n\n[mm:ss] chunk2\n\nQuestion: …"
     ▼
google/flan-t5-base  →  answer text
     │
     ▼
Streamlit UI  →  Answer + Clickable timestamps
```

---

## Quick Start

### 1. Clone / copy the project

```bash
git clone <your-repo-url>
cd yt-qa-system
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv .venv
source .venv/bin/activate        # Linux/macOS
.venv\Scripts\activate           # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

> **CPU-only PyTorch** (smaller download):
> ```bash
> pip install torch --index-url https://download.pytorch.org/whl/cpu
> pip install -r requirements.txt
> ```

### 4. Run the app

```bash
streamlit run app.py
```

Open **http://localhost:8501** in your browser.

---

## Docker

```bash
# Build (pre-downloads models — ~3 GB image)
docker build -t yt-qa .

# Run
docker run -p 8501:8501 yt-qa
```

---

## Usage

1. Paste a YouTube URL (must have captions/auto-captions).
2. Click **▶ Process Video** — transcripts are fetched, chunked, and indexed.
3. Type a question and click **◎ Get Answer**.
4. Click the timestamp chips to jump to the relevant moment in the video.

---

## Configuration (sidebar)

| Setting | Description |
|---------|-------------|
| **Hybrid Weight α** | 1.0 = pure FAISS, 0.0 = pure BM25, 0.5 = balanced |
| **Top-K Results** | Number of chunks retrieved as context |
| **Show retrieved chunks** | Display the raw context given to the model |
| **Show relevance scores** | Show FAISS + BM25 + combined scores per chunk |

---

## Evaluation

```bash
# Run on the sample dataset (3Blue1Brown neural network video)
python -m backend.evaluate

# With custom settings
python -m backend.evaluate --top_k 5 --alpha 0.7
```

Metrics: **Recall@K**, **Precision@K**, **MRR** (keyword-proximity as proxy for relevance).

---

## Project Structure

```
yt-qa-system/
├── app.py                  # Streamlit UI
├── backend/
│   ├── __init__.py
│   ├── pipeline.py         # QAPipeline: load_video() + answer()
│   ├── retriever.py        # HybridRetriever: FAISS + BM25
│   ├── utils.py            # URL parsing, chunking, formatting
│   └── evaluate.py         # Recall@K, MRR evaluation
├── requirements.txt
├── Dockerfile
└── README.md
```

---

## Models Used

| Model | Purpose | Size |
|-------|---------|------|
| `all-MiniLM-L6-v2` | Chunk & query embeddings | ~90 MB |
| `google/flan-t5-base` | Answer generation | ~990 MB |

Both run entirely on **CPU** with no GPU required.

---

## Limitations & Tips

- Videos **must have captions** (manual or auto-generated). Live streams, age-restricted, or very new videos may not have transcripts.
- For technical/factual videos, **higher α** (more semantic) works better. For videos with unique jargon/names, **lower α** (more BM25) is often better.
- `flan-t5-base` is a small model; answers are concise. Swap in `flan-t5-large` or `flan-t5-xl` for higher quality (requires more RAM).
- First run downloads models (~1 GB total); subsequent runs are fast.