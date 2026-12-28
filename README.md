# 🩺 Clinical Information Retrieval Assistant (`v2` — Phase 2 Retrieval & Evaluation)

A local-first **Retrieval-Augmented Generation (RAG)** prototype built with **ChromaDB**, **Streamlit**, and the **Google Gemini Interactions API** to answer medical questions strictly grounded in the **MedQuAD** dataset—with inline source citations, `qtype` metadata filtering, distance-based out-of-domain refusal, automatic multi-model API failover, and an offline Dense vs. Hybrid RRF evaluation suite.

> **Medical Disclaimer:** This repository is an **educational engineering prototype** and is **not** a substitute for professional medical advice, diagnosis, or treatment. Always consult a qualified healthcare professional for medical decisions. Never submit real patient information or protected health data (PHI); Gemini API Free Tier requests may be used by Google to improve its services.

---

## Key Features

- **Local Vector Retrieval (`medical_docs_v2`):** Persists embeddings on disk using ChromaDB (`PersistentClient` at `./chroma_db`) with default `all-MiniLM-L6-v2` (384-dim) sentence embeddings. The sidebar lets you toggle between `medical_docs_v2` (**12,368** chunks) and the frozen `v1.0` `medical_docs` collection (**879** chunks).
- **Dynamic `qtype` Metadata Filtering:** Filter live retrieval by MedQuAD question type (e.g., `information`, `symptoms`, `treatment`, `prevention`, `exams and tests`, `inheritance`, `stages`) directly from the Streamlit sidebar via ChromaDB `where={"qtype": ...}` clauses.
- **Two-Layer Hallucination & Out-of-Domain Guardrail:**
  1. **Pre-LLM Distance Gating:** Filters retrieved chunks using `DEFAULT_DISTANCE_THRESHOLD = 1.2` (adjustable in the sidebar from `0.6` to `1.8`) on ChromaDB's default **squared L2 distance** ($d = 2(1 - \cos\theta)$, equivalent to a minimum cosine similarity of $\cos\theta = 0.400$ for L2-normalized vectors). If no chunks pass, the app refuses immediately **without calling the Gemini API**.
  2. **Strict Grounding System Prompt:** Instructs Gemini to answer solely from the retrieved context, emit bracketed citations (`[MedQuAD (<qtype>) - ...]`), and fall back to `"I do not have enough information in my database to answer this."` when context is insufficient.
- **Offline Evaluation & Hybrid Ablation Harness:**
  - `eval.py` measures **Hit@1 / Hit@3 / Hit@5**, **MRR**, per-`query_type` breakdowns, latency, and a squared-L2 refusal threshold sweep (`0.8`–`1.4`).
  - `eval_hybrid.py` benchmarks **BM25 (`rank-bm25`) + ChromaDB Dense** fused via **Reciprocal Rank Fusion ($k = 60$)** with toggles for source/title indexing (`--include-source`) and asymmetric weights (`--dense-weight`, `--bm25-weight`).
- **Resilient Multi-Model API Failover:** Uses the `google-genai` Interactions API (`client.interactions.create`) with `HttpRetryOptions(attempts=1)` to fail over rapidly across models on transient `503` / `429` / `500` / `504` / timeout errors—while halting immediately on non-retryable auth or configuration errors.
- **Low-Latency & Privacy Defaults:** Sets `generation_config={"thinking_level": "minimal"}` for grounded extraction and `store=False` to opt out of default server-side interaction storage.
- **Transparent Debugging UI:** Displays live retrieval vs. generation timing in `st.status`, the model and collection used, and an expandable inspector showing raw retrieved chunks, `qtype` badges, distance scores, pass/filter status, and fallback notes.

---

## Architecture

```mermaid
flowchart LR
    A[User Query] --> B[Streamlit Sidebar\nCollection + qtype Filter + Top-K]
    B --> C[ChromaDB Dense Search\nmedical_docs_v2 · 12,368 chunks\nall-MiniLM-L6-v2 · 384-dim]
    C --> D{Squared L2 <= 1.2?}
    D -- No --> E[Refuse Immediately\n0 API Calls]
    D -- Yes --> F[Grounded Prompt +\nBracketed Citation Rules]
    F --> G[Gemini Interactions API\ngemini-3.6-flash → helium → 3.5-flash-lite]
    G --> H[Cited Report +\nSource / qtype / Distance Inspector]
```

*(Note: Hybrid BM25 + RRF retrieval is currently benchmarked offline in `eval_hybrid.py`; live `app.py` stays Dense-only until Phase 2 Point 4 evaluates Cross-Encoder reranking on top of the high-recall hybrid pool.)*

**Model Fallback Order (`MODEL_FALLBACK_ORDER` in `app.py`):**
1. `gemini-3.6-flash` *(primary — fastest verified direct baseline)*
2. `gemini-helium` *(secondary fallback; explicitly overridden to `minimal` thinking)*
3. `gemini-3.5-flash-lite` *(tertiary low-latency fallback)*

---

## Tech Stack

| Component | Version / Detail | Role |
|---|---|---|
| **Python** | 3.x (`venv`) | Local runtime |
| **Vector Store** | `chromadb==1.5.9` | Persistent local HNSW index (`./chroma_db`, `medical_docs_v2` + frozen `medical_docs`, default `l2` metric) |
| **Embeddings** | `all-MiniLM-L6-v2` (384-dim) | Default ChromaDB ONNX embedding model |
| **Sparse Retrieval** | `rank-bm25==0.2.2` | Okapi BM25 index fused with Dense via RRF (`k=60`) in `eval_hybrid.py` |
| **LLM SDK** | `google-genai==3.11.1` | Interactions API (`interactions.create` + `output_text`) |
| **UI** | `streamlit==1.68.0` | Cached resources (`@st.cache_resource` / `@st.cache_data`) and interactive web UI |
| **Dataset Loader** | `datasets==5.2.0` | Loads `keivalya/MedQuad-MedicalQnADataset` |
| **Tokenizer Pin** | `tokenizers==0.23.3` | Kept below `1.0.0` to avoid ChromaDB embedding compatibility errors |
| **Env Config** | `python-dotenv==1.2.4` | Loads `GEMINI_API_KEY` from `.env` |

---

## Dataset (`v2` Scaled Corpus vs. `v1.0` Baseline)

- **Source:** [`keivalya/MedQuad-MedicalQnADataset`](https://huggingface.co/datasets/keivalya/MedQuad-MedicalQnADataset) on Hugging Face (16,407 total Q&A pairs).

| Collection | Sampling | Indexed Q&As / Chunks | Key Ingestion Upgrades |
|---|---|---:|---|
| **`medical_docs_v2`** *(default)* | Shuffled (`seed=42`), 5,000-row cap | **4,995 Q&As → 12,368 chunks** | Blank-title filter, full untruncated `source` headers, lowercased `qtype` metadata, dynamic chunk budget (&lt;140 words to stay inside MiniLM's 256-token window), deterministic SHA-1 `upsert()` IDs |
| **`medical_docs`** *(frozen `v1.0`)* | First 500 unshuffled rows (~3%) | 500 Q&As → 879 chunks | Preserved read-only for baseline comparison (concentrated in early infectious/parasitic disease topics) |

---

## Project Structure

```text
medical-rag/
├── app.py                        # Streamlit UI, collection toggle, qtype filter, threshold gate, Gemini failover
├── ingest.py                     # v2 ingestion: shuffled MedQuAD, compact chunks, SHA-1 upsert() IDs
├── eval.py                       # Offline Dense retrieval + threshold-sweep evaluator
├── eval_hybrid.py                # Offline BM25 + Dense RRF (k=60) ablation evaluator
├── eval_set_v2.json              # Auto-extracted v2 title-matching sanity set (40 in / 8 OOC)
├── eval_set_v2_hard.json         # Hand-crafted v2 hard set (paraphrased, synonym, abbreviation, locus_code)
├── eval_v2_dense_auto.json       # v2 Dense upper-bound report
├── eval_v2_dense_hard.json       # v2 Dense hard baseline report
├── eval_v2_hybrid_doc_hard.json  # v2 Hybrid RRF doc-only (1.0/1.0) report
├── eval_v2_hybrid_src_hard.json  # v2 Hybrid RRF + source (1.0/1.0) report
├── eval_v2_hybrid_w73_hard.json  # v2 Hybrid RRF + source (0.7/0.3) report
├── eval_set*.json / eval_v1_*.json  # Frozen v1.0 (879-chunk) evaluation sets and reports
├── requirements.txt              # Direct Python dependencies (UTF-8, no BOM)
├── .env.example                  # Template for GEMINI_API_KEY
├── .gitignore                    # Excludes .env, venv/, __pycache__/, chroma_db/, *.sqlite3*, .vscode/
├── LICENSE                       # MIT License
└── README.md
```

---

## Quickstart (Windows PowerShell)

### 1. Clone the repository & activate a virtual environment
```powershell
git clone [https://github.com/](https://github.com/)<your-username>/<your-repo-name>.git
cd <your-repo-name>
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

*(macOS/Linux: use `source venv/bin/activate` instead.)*

### 2. Configure your Gemini API key
Create a `.env` file in the project root (never commit this file):

```env
GEMINI_API_KEY=your_gemini_api_key_here
```

### 3. Build the local vector database (`medical_docs_v2`)
```powershell
python ingest.py --max-rows 5000 --reset
```

This downloads MedQuAD from Hugging Face and populates `./chroma_db` (`medical_docs_v2`, **12,368** chunks; ~6.5 minutes on CPU). Omitting `--reset` safely re-upserts identical deterministic SHA-1 IDs without creating duplicates. An unauthenticated `HF_TOKEN` notice from Hugging Face is harmless and can be ignored.

### 4. Run the Streamlit app
```powershell
python -m streamlit run app.py
```

Confirm the subtitle displays **`Collection: medical_docs_v2 | Indexed chunks: 12,368`**, then try:
- **In-corpus test:** `genetic changes in 16p11.2 deletion syndrome`
- **Metadata filter test:** Select `treatment` in the sidebar and query `Factor 5 clotting deficiency`
- **Out-of-corpus refusal test:** `how to bake sourdough bread` (blocked immediately with 0 Gemini calls)

### 5. Reproduce the `v2` offline benchmarks
```powershell
# Dense baselines (auto-extracted sanity check + 40-query hard set)
python eval.py --collection medical_docs_v2 --eval-set eval_set_v2.json --out eval_v2_dense_auto.json --n-samples 40
python eval.py --collection medical_docs_v2 --eval-set eval_set_v2_hard.json --out eval_v2_dense_hard.json

# Hybrid RRF (k=60) ablations
python eval_hybrid.py --collection medical_docs_v2 --eval-set eval_set_v2_hard.json --compare eval_v2_dense_hard.json --out eval_v2_hybrid_doc_hard.json
python eval_hybrid.py --collection medical_docs_v2 --eval-set eval_set_v2_hard.json --compare eval_v2_dense_hard.json --include-source --out eval_v2_hybrid_src_hard.json
python eval_hybrid.py --collection medical_docs_v2 --eval-set eval_set_v2_hard.json --compare eval_v2_dense_hard.json --include-source --dense-weight 0.7 --bm25-weight 0.3 --out eval_v2_hybrid_w73_hard.json
```

---

## Verified `v2` Benchmark Results (`medical_docs_v2`, 12,368 Chunks)

Evaluated offline with zero Gemini API calls on **40 in-corpus** queries and **8 out-of-corpus** queries (`rrf_k = 60`, `candidate_k = 20`, stopwords ON):

### Dense vs. Hybrid RRF Ablation

| Mode | Eval Set | Hit@1 | Hit@3 | Hit@5 | MRR | Pool Recall@20 | Avg / p95 Latency\* | Gate @ `1.2` (Bal. Acc) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Dense-Only | Auto *(upper bound)* | 95.0% | 100.0% | 100.0% | 0.9750 | 100.0% (40/40) | 391.9 / 452.8 ms | 100.0% |
| **Dense-Only** | **Hard (40)** | **67.5%** | **82.5%** | 85.0% | **0.7342** | 92.5% (37/40) | 411.8 / 444.7 ms | 100.0% |
| Hybrid Doc-Only (`1.0 / 1.0`) | Hard (40) | 57.5% | 80.0% | 85.0% | 0.6750 | **95.0% (38/40)** | 421.2 / 475.9 ms | 100.0% |
| Hybrid + Source (`1.0 / 1.0`) | Hard (40) | 60.0% | 80.0% | **87.5%** | 0.6967 | **95.0% (38/40)** | 263.8 / 415.9 ms | 100.0% |
| Hybrid + Source (`0.7 / 0.3`) | Hard (40) | 65.0% | 80.0% | 85.0% | 0.7292 | **95.0% (38/40)** | 221.5 / 288.2 ms | 100.0% |

\* *Latency differences across runs (`421.2 ms` down to `221.5 ms`) reflect local CPU/OS-cache warmup variance during sequential runs, not an RRF speedup. Pool Recall@20 counts whether the expected source appeared in the combined top-20 Dense + top-20 BM25 candidate pool.*

### Breakdown by `query_type` (40 Hard Queries)

| Query Type (N) | Dense-Only (H@1 / H@3 / H@5 / MRR) | Hybrid Doc-Only `1.0/1.0` | Hybrid + Source `1.0/1.0` | Hybrid + Source `0.7/0.3` |
|---|---|---|---|---|
| **`locus_code` (6)** | 83.3% / 100.0% / 100.0% / 0.889 | **100.0% / 100.0% / 100.0% / 1.000** | **100.0% / 100.0% / 100.0% / 1.000** | **100.0% / 100.0% / 100.0% / 1.000** |
| **`abbreviation` (8)** | 50.0% / 62.5% / 62.5% / 0.542 | 37.5% / 62.5% / **75.0%** / 0.490 | 37.5% / 62.5% / **75.0%** / 0.490 | **50.0%** / 62.5% / **75.0%** / **0.573** |
| **`paraphrased` (16)** | **87.5%** / 87.5% / 87.5% / **0.875** | 68.8% / 87.5% / 87.5% / 0.760 | 75.0% / 87.5% / **93.8%** / 0.815 | 81.3% / 87.5% / 87.5% / 0.844 |
| **`synonym` (10)** | **40.0% / 80.0% / 90.0% / 0.570** | 30.0% / 70.0% / 80.0% / 0.492 | 30.0% / 70.0% / 80.0% / 0.492 | 30.0% / 70.0% / 80.0% / 0.508 |

### Key `v2` Findings (Why Reranking Is Next)
- **Dense-Only stays the top single-stage ranker (`67.5%` H@1 / `82.5%` H@3 / `0.7342` MRR)**, while **Hybrid + Source (`0.7 / 0.3`)** comes within one query overall (`65.0%` H@1 / `0.7292` MRR) and wins on technical lookups: **+16.7 pp Hit@1 on `locus_code` (`100%`)** and **+0.0312 MRR / +12.5 pp Hit@5 on `abbreviation`**.
- **Adding `--include-source` to BM25 strictly improved or tied doc-only Hybrid** across every metric (`+2.5 pp` Hit@1, `+2.5 pp` Hit@5 to **87.5%**, `+0.0217` MRR) by promoting exact `qtype`/title matches (e.g., *Childhood Ependymoma* `stages` rose from outside Top-5 to rank 5).
- **Clear reranker headroom (6 of 8 misses are already in the pool):** Only `Adoption` and `PLC` (`exams and tests`) missed both top-20 pools entirely. The remaining 6—including BM25-only rescue `dyspepsia → Indigestion` (BM25 rank 3, Dense absent) and right-disease/wrong-`qtype` pairs (`HPP`, `Ependymoma`)—are already recoverable inside **95.0% union Recall@20**.
- **Pool-slicing note for Cross-Encoder reranking:** Under `0.7 / 0.3` RRF ($k = 60$), Dense rank 20 (`0.00875`) outscores BM25 rank 1 (`0.00492`), so slicing Top-20 from `0.7 / 0.3` would drop BM25-only rescues. Feed either the **deduplicated Dense + BM25 (`+source`) union** or **equal-weight `1.0 / 1.0` Hybrid + Source** into the Cross-Encoder.
- **Refusal gate `1.2` still holds at 14× scale:** On the 40 hard queries, max in-corpus distance is **`1.139`** (mean `0.648`) vs. min OOC distance **`1.391`** (mean `1.548`) — a **`0.252`** separation gap with **100.0% balanced accuracy** and **0 false accepts** at both `1.2` and `1.3` (`1.1` drops to `97.5%` in-pass; `1.4` drops to `87.5%` OOC refusal). *(On the auto-extracted set, separation widens to `0.746` vs. `1.391`.)*

*(Caveat: Auto-extracted queries mirror indexed titles and serve only as a sanity upper bound—treat the 40-query hard set as the real benchmark. Do not compare `v1.0` and `v2` percentages directly as algorithmic deltas since both the corpus and evaluation sets changed.)*

---

## Verified `v1.0` Baseline Results (`medical_docs`, 879 Chunks)

Recorded locally on Windows (December 24, 2026) using the 879-chunk `medical_docs` collection on the Gemini API **Free Tier**:

| Query / Test | Top-3 Squared L2 Distances | Outcome | Retrieval | Gemini Call |
|---|---|---|---|---|
| `jaundice` *(out of corpus)* | `1.306`, `1.356`, `1.361` | Blocked at threshold (0 API calls)\* | `1.62s` *(cold start)* | `0.00s` *(skipped)* |
| `What is Parasites - Schistosomiasis?` *(pre-fallback single model)* | `0.356`, `0.601`, `0.645` | Failed — HTTP `503 service_unavailable` on `gemini-4-hydrogen` | `0.89s` | Error |
| `What is Parasites - Schistosomiasis?` *(`gemini-helium` first, direct)* | `0.356`, `0.601`, `0.645` | Cited report (selective grounding on `information` chunk only) | `0.85s` | `31.98s` |
| In-corpus query *(`gemini-3.6-flash` first, direct)* | — | Completed directly via `gemini-3.6-flash` (no fallback triggered) | **`0.82s`** | **`10.24s`** |

\* *Initial benchmark logs were captured while `DISTANCE_THRESHOLD` was set to `1.3`; tightening to `1.2` produces the same pass/block outcome for every chunk above (`0.645 ≤ 1.2` passes; `1.306 > 1.2` is rejected).*

---

## Engineering Log & Resolved Issues

1. **Silent empty-DB mismatch (`./chroma.db` vs. `./chroma_db`):** Fixed a dot-vs-underscore directory typo, removed the stray locked SQLite directory, and guarded empty retrieval branches against `NameError`.
2. **Upstream `503` overload & retry bug:** Added `MODEL_FALLBACK_ORDER` and fixed `HttpRetryOptions(attempts=3)` → **`attempts=1`** in `app.py` so overloaded models fail over immediately without burning Free Tier quota on hidden retries.
3. **SDK validation & attribute fixes:** Corrected `types.HttpResponse(attempts=3)` → `types.HttpRetryOptions(attempts=1)` and `client.interaction.create` → `client.interactions.create`.
4. **Latency optimization:** Placed `gemini-3.6-flash` first with `thinking_level: "minimal"`, cutting observed direct LLM latency from `31.98s` to **`10.24s`**.
5. **Tighter refusal cutoff:** Lowered default distance threshold from `1.3` ($\cos\theta \approx 0.350$) to **`1.2`** ($\cos\theta = 0.400$) — later confirmed at **100.0% balanced accuracy** on `medical_docs_v2`.
6. **Ingestion `v2` hygiene:** Eliminated unshuffled topic skew, silent 256-token truncation, truncated titles, and duplicate IDs via shuffled sampling (`seed=42`), blank-title filtering, dynamic chunk budgets, full headers, and SHA-1 `upsert()` IDs.

---

## Known Limitations

- **Partial MedQuAD coverage:** `medical_docs_v2` indexes 5,000 shuffled rows (~30% of 16,407 Q&As); run `python ingest.py --max-rows 0 --reset` (~22 min CPU) to index the full dataset.
- **Live app still uses Dense-only retrieval:** Hybrid RRF is benchmarked offline; production integration waits on Phase 2 Point 4 (Cross-Encoder reranking).
- **Small hard eval set:** 40 in-corpus + 8 OOC queries give clear directional signals, not narrow confidence intervals (each query shifts Hit@K by `2.5 pp`).
- **Single-turn & Free Tier variance:** No multi-turn query rewriting yet; Gemini Free Tier latency fluctuates under shared load.

---

## Roadmap

### Phase 2 — Advanced RAG & Quantitative Evaluation
- [x] Add **`eval.py`** measuring offline **Hit@1 / Hit@3 / Hit@5**, **MRR**, and threshold separation across labeled test sets
- [x] Scale and shuffle **`ingest.py`** across 5,000 MedQuAD rows (**12,368** chunks) with compact chunks (&lt;256 tokens), full contextual headers, and deterministic SHA-1 `upsert()` IDs *(optional: `--max-rows 0` for all 16,407)*
- [x] Add **Hybrid Search** (`rank-bm25` + ChromaDB dense fused via **Reciprocal Rank Fusion**, $k = 60$) and publish Dense vs. Hybrid metrics
- [ ] Add **Cross-Encoder reranking** (`cross-encoder/ms-marco-MiniLM-L6-v2`) on top-20 union / hybrid candidates before passing top-3/5 to Gemini
- [x] Add metadata filtering on `qtype` (dynamic sidebar dropdown over `medical_docs_v2`)

### Phase 3 — UX, Safety & Deployment
- [ ] Upgrade to multi-turn chat (`st.chat_message` / `st.chat_input`) with standalone query rewriting
- [ ] Stream answers (`stream=True`) and adopt structured JSON citations via `response_format`
- [ ] Add deterministic red-flag symptom triage banners prior to LLM generation
- [ ] Add **Ragas** or **DeepEval** faithfulness / answer-relevancy checks
- [ ] Deploy public demo on Streamlit Community Cloud

---

## License

This project is licensed under the [MIT License](LICENSE).