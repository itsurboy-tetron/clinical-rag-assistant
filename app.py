import time
import streamlit as st
import chromadb
from dotenv import load_dotenv
from google import genai
from google.genai import types


# 1. Load Gemini API key from .env and initialize the Gemini Client
load_dotenv()

DB_PATH = "./chroma_db"
COLLECTION_NAME = "medical_docs"
DISTANCE_THRESHOLD = 1.2  # Lower = closer match; tune after inspecting scores

#Free-tier fallback order
MODEL_FALLBACK_ORDER = [
    "gemini-3.6-flash",
    "gemini-helium",
    "gemini-3.5-flash-lite",

]

SYSTEM_INSTRUCTION = """You are a clinical information retrieval assistant.
Answer the user's query using ONLY the provided context .
If the context does not contain enough information, respond exactly with : "I do not have enough information in my database to answer this."
Always cite the source name in brackets (e.g., [MedQuAD (information) - ...]).
"""

# 2. Cache clients so Streamlit reuses them across reruns
@st.cache_resource
# Cap SDK retries at 1 attempt per model so 503s fail over fast and preserve free-tier quota
def get_ai_client():
    return genai.Client(
        http_options=types.HttpOptions(
            retry_options=types.HttpRetryOptions(attempts=3)
        )
    )


@st.cache_resource
def get_collection():
    db_client = chromadb.PersistentClient(path=DB_PATH)
    return db_client.get_or_create_collection(name=COLLECTION_NAME)

def generate_with_fallback(client: genai.Client, prompt: str):
    """Try each fallback model once; return (text, model_name, attempt_notes)."""
    errors = []
    for model in MODEL_FALLBACK_ORDER:
        try:
            interaction = client.interactions.create(
                model =model,
                system_instruction= SYSTEM_INSTRUCTION,
                input= prompt,
                generation_config ={"thinking_level": "minimal"},
                store= False,
            )
            if interaction.output_text:
                return interaction.output_text, model, errors
            errors.append(f"{model}: empty response")

        except Exception as e:
            err_text = str(e)
            errors.append(f"{model}:{err_text}")
            # Move to the next model on temporary overload / rate limits / unavailable errors
            if any(
                code in err_text.lower()
                for code in ("503", "service_unavailable", "unavailable", "429", "500", "504", "timeout")
            ):
                time.sleep(0.5)
                continue
            # Non-retryable error (e.g., invalid API key / 401 / 403) — stop immediately
            raise RuntimeError(" | ".join(errors)) from e
    raise RuntimeError("All fallback models failed --> "+"|".join(errors))



ai_client = get_ai_client()
collection = get_collection()

# 3. Streamlit UI
st.title("🩺 Clinical Information Retrieval Assistant")
st.caption(
    f"Educational prototype — not a substitute for professional medical advice. "
    f"Indexed chunks: {collection.count()}"
)

if collection.count() == 0:
    st.warning("Your local database is empty. Run `python ingest.py` in your terminal first.")
    st.stop()

query = st.text_input("Enter symptoms or a medical question:")

if query:

    report_text = None
    used_model = None
    fallback_notes = []


    t0 = time.perf_counter()
    with st.status("Running RAG pipeline...", expanded=True) as status:
        st.write("Searching local ChromaDB...")
        results = collection.query(query_texts=[query], n_results=3)
        retrieved_docs = results["documents"][0]
        retrieved_sources = [m.get("source", "Unknown") for m in results["metadatas"][0]]
        retrieved_distances = results["distances"][0]
        t_retrieval = time.perf_counter() - t0

        relevant_chunks = [
            (src, txt, dist)
            for src, txt, dist in zip(retrieved_sources, retrieved_docs, retrieved_distances)
            if dist <= DISTANCE_THRESHOLD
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
                    label=f"Done via {used_model} (retrieval: {t_retrieval:.2f}s | Gemini: {t_llm:.2f}s)",
                    state="complete",
                )
            except Exception as e:
                status.update(label="Gemini API call failed", state="error")
                st.error(f"API error: {e}")

    if report_text:
        st.subheader("Generated Report")
        st.write(report_text)
        if used_model:
            note = f"Model: `{used_model}`"
            if fallback_notes:
                note += f" (skipped {len(fallback_notes)} unavailable model(s))"
            st.caption(note)

    with st.expander("View Retrieved Database Sources & Distance Scores"):
        for src, txt, dist in zip(retrieved_sources, retrieved_docs, retrieved_distances):
            chunk_status = "✅ Passed threshold" if dist <= DISTANCE_THRESHOLD else "❌ Filtered out"
            st.markdown(f"**{src}** — Distance: `{dist:.3f}` ({chunk_status})")
            st.write(txt)
            st.divider()
