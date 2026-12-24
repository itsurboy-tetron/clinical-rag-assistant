# 🩺 Clinical Information Retrieval Assistant (`v1.0`)

A local-first **Retrieval-Augmented Generation (RAG)** prototype built with **ChromaDB**, **Streamlit**, and the **Google Gemini Interactions API** to answer medical questions strictly grounded in the **MedQuAD** dataset—with inline source citations, distance-based out-of-domain refusal, and automatic multi-model API failover.

> **Medical Disclaimer:** This repository is an **educational engineering prototype** and is **not** a substitute for professional medical advice, diagnosis, or treatment. Always consult a qualified healthcare professional for medical decisions. Never submit real patient information or protected health data (PHI); Gemini API Free Tier requests may be used by Google to improve its services.

---

## Key Features (`v1.0`)

- **Local Vector Retrieval:** Persists embeddings on disk using ChromaDB (`PersistentClient` at `./chroma_db`) with default `all-MiniLM-L6-v2` (384-dim) sentence embeddings.
- **Two-Layer Hallucination & Out-of-Domain Guardrail:**
  1. **Pre-LLM Distance Gating:** Filters retrieved chunks using `DISTANCE_THRESHOLD = 1.2` on ChromaDB's default **squared L2 distance** ($d = 2(1 - \cos\theta)$, equivalent to a minimum cosine similarity of $\cos\theta = 0.400$ for L2-normalized vectors). If no chunks pass, the app refuses immediately **without calling the Gemini API**.
  2. **Strict Grounding System Prompt:** Instructs Gemini to answer solely from the retrieved context, emit bracketed citations (`[MedQuAD (<qtype>) - ...]`), and fall back to `"I do not have enough information in my database to answer this."` when context is insufficient.
- **Resilient Multi-Model API Failover:** Uses the `google-genai` Interactions API (`client.interactions.create`) with `HttpRetryOptions(attempts=1)` to fail over rapidly across models on transient `503` / `429` / `500` / `504` / timeout errors—while halting immediately on non-retryable auth or configuration errors.
- **Low-Latency & Privacy Defaults:** Sets `generation_config={"thinking_level": "minimal"}` for grounded extraction and `store=False` to opt out of default server-side interaction storage.
- **Transparent Debugging UI:** Displays live retrieval vs. generation timing in `st.status`, the model that answered, and an expandable inspector showing raw retrieved chunks, distance scores, and pass/filter status.

---

## Architecture

```mermaid
flowchart LR
    A[User Query] --> B[ChromaDB Top-3 Search\nall-MiniLM-L6-v2 · 384-dim]
    B --> C{Squared L2 <= 1.2?}
    C -- No --> D[Refuse Immediately\n0 API Calls]
    C -- Yes --> E[Grounded Prompt +\nBracketed Citation Rules]
    E --> F[Gemini Interactions API\ngemini-3.6-flash → 3.5-flash-lite → helium]
    F --> G[Cited Report +\nSource Distance Inspector]
```

**Model Fallback Order (`MODEL_FALLBACK_ORDER`):**
1. `gemini-3.6-flash` *(primary — fastest verified direct baseline)*
2. `gemini-3.5-flash-lite` *(low-latency fallback)*
3. `gemini-helium` *(secondary fallback; explicitly overridden to `minimal` thinking)*

---

## Tech Stack

| Component | Version / Detail | Role |
|---|---|---|
| **Python** | 3.x (`venv`) | Local runtime |
| **Vector Store** | `chromadb==1.5.9` | Persistent local HNSW index (`./chroma_db`, collection `medical_docs`, default `l2` metric) |
| **Embeddings** | `all-MiniLM-L6-v2` (384-dim) | Default ChromaDB ONNX embedding model |
| **LLM SDK** | `google-genai==3.11.1` | Interactions API (`interactions.create` + `output_text`) |
| **UI** | `streamlit==1.68.0` | Cached client/collection resources (`@st.cache_resource`) and interactive web UI |
| **Dataset Loader** | `datasets==5.2.0` | Loads `keivalya/MedQuad-MedicalQnADataset` |
| **Tokenizer Pin** | `tokenizers==0.23.3` | Kept below `1.0.0` to avoid ChromaDB embedding compatibility errors |
| **Env Config** | `python-dotenv==1.2.4` | Loads `GEMINI_API_KEY` from `.env` |

---

## Dataset (`v1.0` Baseline)

- **Source:** [`keivalya/MedQuad-MedicalQnADataset`](https://huggingface.co/datasets/keivalya/MedQuad-MedicalQnADataset) on Hugging Face (16,407 total Q&A pairs).
- **Indexed Subset:** First **500** Q&A rows → **879** chunks persisted locally inside `./chroma_db`.
- **Metadata Stored:** `source` label formatted with MedQuAD question type (e.g., `MedQuAD (information) - What is (are) Parasites - Schistosomiasis ?`).

*(Note: Because `v1.0` indexes only the first ~3% of MedQuAD unshuffled, coverage is concentrated in early infectious/parasitic disease topics.)*

---

## Project Structure

```text
medical-rag/
├── app.py              # Streamlit UI, ChromaDB retrieval, threshold gate, Gemini fallback loop
├── ingest.py           # Loads MedQuAD subset, chunks text, writes vectors to ./chroma_db
├── requirements.txt    # Python dependencies (UTF-8)
├── .env.example        # Template for GEMINI_API_KEY (create locally if not committed yet)
├── .gitignore          # Excludes .env, venv/, __pycache__/, chroma_db/, *.sqlite3*, .vscode/
├── LICENSE             # MIT License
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

### 3. Build the local vector database
```powershell
python ingest.py
```

This downloads the MedQuAD subset from Hugging Face and populates `./chroma_db` (`medical_docs`, **879** chunks). An unauthenticated `HF_TOKEN` notice from Hugging Face is harmless and can be ignored.

### 4. Run the Streamlit app
```powershell
python -m streamlit run app.py
```

Confirm the subtitle displays **`Indexed chunks: 879`**, then try:
- **In-corpus test:** `What is Parasites - Schistosomiasis?`
- **Out-of-corpus refusal test:** `jaundice`

---

## Verified `v1.0` Benchmark Results

Recorded locally on Windows (December 24, 2026) using the 879-chunk `medical_docs` collection on the Gemini API **Free Tier**:

| Query / Test | Top-3 Squared L2 Distances | Outcome | Retrieval | Gemini Call |
|---|---|---|---|---|
| `jaundice` *(out of corpus)* | `1.306`, `1.356`, `1.361` | Blocked at threshold (0 API calls)\* | `1.62s` *(cold start)* | `0.00s` *(skipped)* |
| `What is Parasites - Schistosomiasis?` *(pre-fallback single model)* | `0.356`, `0.601`, `0.645` | Failed — HTTP `503 service_unavailable` on `gemini-4-hydrogen` | `0.89s` | Error |
| `What is Parasites - Schistosomiasis?` *(`gemini-helium` first, direct)* | `0.356`, `0.601`, `0.645` | Cited report (selective grounding on `information` chunk only) | `0.85s` | `31.98s` |
| In-corpus query *(`gemini-3.6-flash` first, direct)* | — | Completed directly via `gemini-3.6-flash` (no fallback triggered) | **`0.82s`** | **`10.24s`** |

\* *Initial benchmark logs were captured while `DISTANCE_THRESHOLD` was set to `1.3`; tightening `v1.0` to `1.2` produces the same pass/block outcome for every chunk above (`0.645 ≤ 1.2` passes; `1.306 > 1.2` is rejected).*

### Key Observations from Testing
- **Clean distance separation:** On verified runs, the worst passing Schistosomiasis chunk (`0.645`) sits **0.555** below the `1.2` cutoff and **0.661** below the closest rejected `jaundice` chunk (`1.306`, **0.106** above the cutoff), preventing Gemini from citing an alarmist Marburg hemorrhagic fever chunk (`1.361`) for a general `jaundice` query.
- **Proof that Hybrid Search is needed next:** The Marburg hemorrhagic fever chunk literally contains the word `"jaundice"`, yet dense vector search ranked it **#3** (`1.361`) behind two chunks that do not mention `"jaundice"` at all—showing classic keyword dilution in long symptom paragraphs.
- **Selective citation grounding:** When answering `"What is Parasites - Schistosomiasis?"`, `gemini-helium` used only the `information` chunk (`0.356`) and omitted the unrelated `prevention` (`0.601`) and `exams and tests` (`0.645`) chunks that also passed the threshold.

---

## Engineering Log & Resolved Issues (`v1.0`)

1. **Silent empty-DB mismatch (`./chroma.db` vs. `./chroma_db`):** Fixed a dot-vs-underscore directory typo that spun up an empty database, removed the stray locked SQLite directory, and indented the `else:` branch in `app.py` to prevent `NameError: name 'context' is not defined` on zero-match queries.
2. **Upstream `503` overload on `gemini-4-hydrogen`:** Added `MODEL_FALLBACK_ORDER` with `types.HttpRetryOptions(attempts=1)` so overloaded models fail over immediately without burning Free Tier quota on hidden retries.
3. **SDK validation & attribute fixes:** Corrected `types.HttpResponse(attempts=3)` → `types.HttpRetryOptions(attempts=1)` (Pydantic `extra_forbidden`) and `client.interaction.create` → `client.interactions.create`.
4. **Latency optimization:** Moved `gemini-3.6-flash` ahead of `gemini-helium` (default `high` thinking) and set `thinking_level: "minimal"`, cutting observed direct LLM latency from `31.98s` to **`10.24s`**.
5. **Tighter refusal cutoff:** Lowered `DISTANCE_THRESHOLD` from `1.3` ($\cos\theta \approx 0.350$) to **`1.2`** ($\cos\theta = 0.400$) for stricter pre-LLM filtering.

---

## Known Limitations (`v1.0`)

- **Narrow corpus coverage:** Only the first 500 unshuffled MedQuAD rows (~3% of 16,407) are indexed.
- **Dense-only retrieval:** Exact medical keywords buried inside long paragraphs can be diluted (as observed with `"jaundice"`).
- **256-token silent truncation:** ChromaDB's default ONNX `all-MiniLM-L6-v2` truncates inputs longer than 256 tokens during embedding.
- **Single-turn & un-evaluated:** No automated retrieval/generation benchmark script (`eval.py`) or multi-turn query rewriting yet.
- **Free Tier latency variance:** Response times fluctuate under shared Google AI Studio Free Tier load.

---

## Roadmap

### Phase 2 — Advanced RAG & Quantitative Evaluation
- [ ] Add **`eval.py`** measuring offline **Hit@3**, **MRR**, and threshold separation across a labeled test set
- [ ] Scale and shuffle **`ingest.py`** across 5,000–16,407 MedQuAD rows with compact chunks (<256 tokens), contextual disease/type headers, and deterministic `upsert()` IDs
- [ ] Add **Hybrid Search** (`rank-bm25` + ChromaDB dense fused via **Reciprocal Rank Fusion**, $k = 60$) and publish Dense vs. Hybrid metrics
- [ ] Add **Cross-Encoder reranking** (`cross-encoder/ms-marco-MiniLM-L-6-v2`) on top-15/20 hybrid candidates before passing top-3/5 to Gemini
- [ ] Add metadata filtering on `qtype` (`information`, `symptoms`, `treatment`, `prevention`, `exams and tests`)

### Phase 3 — UX, Safety & Deployment
- [ ] Upgrade to multi-turn chat (`st.chat_message` / `st.chat_input`) with standalone query rewriting
- [ ] Stream answers (`stream=True`) and adopt structured JSON citations via `response_format`
- [ ] Add deterministic red-flag symptom triage banners prior to LLM generation
- [ ] Add **Ragas** or **DeepEval** faithfulness / answer-relevancy checks
- [ ] Deploy public demo on Streamlit Community Cloud

---

## License

This project is licensed under the [MIT License](LICENSE).