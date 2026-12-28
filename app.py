import time
from collections import Counter

import chromadb
import streamlit as st
from dotenv import load_dotenv
from google import genai
from google.genai import types

# 1. Load Gemini API key from .env
load_dotenv()

DB_PATH = "./chroma_db"
DEFAULT_COLLECTION = "medical_docs_v2"
DEFAULT_DISTANCE_THRESHOLD = 1.2  # Squared L2 (lower = closer match)
DEFAULT_TOP_K = 3

# Free-tier fallback order
MODEL_FALLBACK_ORDER = [
   
     "gemini-helium",
     "gemini-3.5-flash-lite",
     "gemini-3.6-flash",
   
  
]

SYSTEM_INSTRUCTION = """You are a clinical information retrieval assistant.
Answer the user's query using ONLY the provided context.
If the context does not contain enough information, respond exactly with: "I do not have enough information in my database to answer this."
Always cite the source name in brackets (e.g., [MedQuAD (information) - ...]).
"""


# 2. Cache clients so Streamlit reuses them across reruns
@st.cache_resource
def get_ai_client() -> genai.Client:
    # Cap SDK retries at 1 attempt per model so 503s fail over fast and preserve free-tier quota
    return genai.Client(
        http_options=types.HttpOptions(
            retry_options=types.HttpRetryOptions(attempts=1)
        )
    )


@st.cache_resource
def get_db_client() -> chromadb.PersistentClient:
    return chromadb.PersistentClient(path=DB_PATH)


@st.cache_resource
def get_collection(collection_name: str):
    return get_db_client().get_collection(name=collection_name)


@st.cache_data(show_spinner=False)
def get_qtype_counts(collection_name: str) -> dict[str, int]:
    """Read distinct qtype counts once per collection for the sidebar filter."""
    col = get_collection(collection_name)
    metadatas = col.get(include=["metadatas"]).get("metadatas") or []
    counts = Counter((m or {}).get("qtype", "general") for m in metadatas)
    return dict(sorted(counts.items()))


def list_collection_names() -> list[str]:
    names = [
        c.name if hasattr(c, "name") else str(c)
        for c in get_db_client().list_collections()
    ]
    return sorted(names, key=lambda n: (0 if n == DEFAULT_COLLECTION else 1, n))


def generate_with_fallback(client: genai.Client, prompt: str):
    """Try each fallback model once; return (text, model_name, attempt_notes)."""
    errors = []
    for model in MODEL_FALLBACK_ORDER:
        try:
            interaction = client.interactions.create(
                model=model,
                system_instruction=SYSTEM_INSTRUCTION,
                input=prompt,
                generation_config={"thinking_level": "minimal"},
                store=False,
            )
            if interaction.output_text:
                return interaction.output_text, model, errors
            errors.append(f"{model}: empty response")

        except Exception as e:
            err_text = str(e)
            errors.append(f"{model}: {err_text}")
            # Move to the next model on temporary overload / rate limits / unavailable errors
            if any(
                code in err_text.lower()
                for code in ("503", "service_unavailable", "unavailable", "429", "500", "504", "timeout")
            ):
                time.sleep(0.5)
                continue
            # Non-retryable error (e.g., invalid API key / 401 / 403) — stop immediately
            raise RuntimeError(" | ".join(errors)) from e
    raise RuntimeError("All fallback models failed --> " + " | ".join(errors))


# 3. Initialize clients & sidebar controls
ai_client = get_ai_client()
available_collections = list_collection_names()

st.title("🩺 Clinical Information Retrieval Assistant")

if not available_collections:
    st.warning(
        f"No ChromaDB collections found in `{DB_PATH}`. Run `python ingest.py` in your terminal first."
    )
    st.stop()

with st.sidebar:
    st.header("Retrieval Settings")
    selected_collection = st.selectbox(
        "Collection",
        options=available_collections,
        index=0,
        help="Switch between medical_docs_v2 (12,368 chunks) and frozen v1.0 medical_docs.",
    )

    collection = get_collection(selected_collection)
    total_chunks = collection.count()
    qtype_counts = get_qtype_counts(selected_collection) if total_chunks > 0 else {}

    qtype_options = ["all"] + list(qtype_counts.keys())
    selected_qtype = st.selectbox(
        "Filter by question type (qtype)",
        options=qtype_options,
        format_func=lambda qt: (
            f"all ({total_chunks:,})" if qt == "all" else f"{qt} ({qtype_counts[qt]:,})"
        ),
    )

    top_k = st.slider("Top-K retrieved chunks", min_value=1, max_value=8, value=DEFAULT_TOP_K)
    distance_threshold = st.slider(
        "Distance threshold (squared L2)",
        min_value=0.6,
        max_value=1.8,
        value=DEFAULT_DISTANCE_THRESHOLD,
        step=0.05,
        help="Lower = stricter match. 1.2 is the validated v1.0 cutoff; tune after v2 benchmarks.",
    )

    st.caption(f"Active DB: `{selected_collection}` ({total_chunks:,} chunks)")

filter_label = f"Filter: `{selected_qtype}`" if selected_qtype != "all" else "Filter: `all`"
st.caption(
    f"Educational prototype — not a substitute for professional medical advice. "
    f"Collection: `{selected_collection}` | Indexed chunks: {total_chunks:,} | {filter_label}"
)

if total_chunks == 0:
    st.warning(
        f"Collection `{selected_collection}` is empty. Run `python ingest.py` in your terminal first."
    )
    st.stop()

query = st.text_input("Enter symptoms or a medical question:")

if query:
    report_text = None
    used_model = None
    fallback_notes = []

    available_count = total_chunks if selected_qtype == "all" else qtype_counts.get(selected_qtype, 0)
    n_results = min(top_k, available_count)

    retrieved_docs = []
    retrieved_sources = []
    retrieved_qtypes = []
    retrieved_distances = []

    t0 = time.perf_counter()
    with st.status("Running RAG pipeline...", expanded=True) as status:
        if n_results == 0:
            t_retrieval = time.perf_counter() - t0
            status.update(label="No chunks match the selected qtype filter", state="complete")
            report_text = "I do not have enough information in my database to answer this."
        else:
            st.write(f"Searching `{selected_collection}` ({filter_label})...")
            query_kwargs = {
                "query_texts": [query],
                "n_results": n_results,
                "include": ["documents", "metadatas", "distances"],
            }
            if selected_qtype != "all":
                query_kwargs["where"] = {"qtype": selected_qtype}

            results = collection.query(**query_kwargs)
            retrieved_docs = results["documents"][0] if results.get("documents") else []
            retrieved_metas = results["metadatas"][0] if results.get("metadatas") else []
            retrieved_distances = (
                [float(d) for d in results["distances"][0]] if results.get("distances") else []
            )
            retrieved_sources = [(m or {}).get("source", "Unknown") for m in retrieved_metas]
            retrieved_qtypes = [(m or {}).get("qtype", "general") for m in retrieved_metas]
            t_retrieval = time.perf_counter() - t0

            relevant_chunks = [
                (src, txt, dist)
                for src, txt, dist in zip(retrieved_sources, retrieved_docs, retrieved_distances)
                if dist <= distance_threshold
            ]

            if not relevant_chunks:
                status.update(
                    label=f"No chunks passed threshold (retrieval took {t_retrieval:.2f}s)",
                    state="complete",
                )
                report_text = "I do not have enough information in my database to answer this."
            else:
                st.write(
                    f"Retrieved {len(relevant_chunks)} relevant chunk(s) in {t_retrieval:.2f}s. "
                    "Calling Gemini..."
                )
                context = "\n\n".join(
                    [f"[{src}]: {txt}" for src, txt, _ in relevant_chunks]
                )
                prompt = f"""Context:
{context}

User Query: {query}
Structured Report:"""

                t1 = time.perf_counter()
                try:
                    report_text, used_model, fallback_notes = generate_with_fallback(ai_client, prompt)
                    t_llm = time.perf_counter() - t1
                    status.update(
                        label=(
                            f"Done via {used_model} "
                            f"(retrieval: {t_retrieval:.2f}s | Gemini: {t_llm:.2f}s)"
                        ),
                        state="complete",
                    )
                except Exception as e:
                    status.update(label="Gemini API call failed", state="error")
                    st.error(f"API error: {e}")

    if report_text:
        st.subheader("Generated Report")
        st.write(report_text)
        if used_model:
            note = f"Model: `{used_model}` | Collection: `{selected_collection}`"
            if fallback_notes:
                note += f" (skipped {len(fallback_notes)} unavailable model(s))"
            st.caption(note)

    with st.expander("View Retrieved Database Sources & Distance Scores"):
        if fallback_notes:
            st.caption("Fallback attempts: " + " | ".join(fallback_notes))
            st.divider()
        if not retrieved_docs:
            st.write("No candidate chunks returned.")
        else:
            for src, qt, txt, dist in zip(
                retrieved_sources, retrieved_qtypes, retrieved_docs, retrieved_distances
            ):
                chunk_status = (
                    "✅ Passed threshold" if dist <= distance_threshold else "❌ Filtered out"
                )
                st.markdown(
                    f"**{src}** (`{qt}`) — Distance: `{dist:.3f}` ({chunk_status})"
                )
                st.write(txt)
                st.divider()