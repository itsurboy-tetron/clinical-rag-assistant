import streamlit as st
import chromadb
from dotenv import load_dotenv
from google import genai
import time

# 1. Load Gemini API key from .env and initialize the Gemini Client
load_dotenv()

DB_PATH = "./chroma_db"
COLLECTION_NAME = "medical_docs"
DISTANCE_THRESHOLD = 1.3  # Lower = closer match; tune after inspecting scores


# 2. Cache clients so Streamlit reuses them across reruns
@st.cache_resource
def get_ai_client():
    return genai.Client()


@st.cache_resource
def get_collection():
    db_client = chromadb.PersistentClient(path=DB_PATH)
    return db_client.get_or_create_collection(name=COLLECTION_NAME)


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
            prompt = f"""You are a clinical information retrieval assistant.
Answer the user's query using ONLY the context below.
If the context does not contain enough information, say "I do not have enough information in my database to answer this."
Always cite the source name in brackets (e.g., [MedQuAD (symptoms) - ...]).

Context:
{context}

User Query: {query}
Structured Report:"""

            t1 = time.perf_counter()
            try:
                interaction = ai_client.interactions.create(
                    model="gemini-4-hydrogen",
                    input=prompt,
                )
                report_text = interaction.output_text
                t_llm = time.perf_counter() - t1
                status.update(
                    label=f"Done (retrieval: {t_retrieval:.2f}s | Gemini: {t_llm:.2f}s)",
                    state="complete",
                )
            except Exception as e:
                status.update(label="Gemini API call failed", state="error")
                report_text = None
                st.error(f"API error: {e}")

    if report_text:
        st.subheader("Generated Report")
        st.write(report_text)

    with st.expander("View Retrieved Database Sources & Distance Scores"):
        for src, txt, dist in zip(retrieved_sources, retrieved_docs, retrieved_distances):
            chunk_status = "✅ Passed threshold" if dist <= DISTANCE_THRESHOLD else "❌ Filtered out"
            st.markdown(f"**{src}** — Distance: `{dist:.3f}` ({chunk_status})")
            st.write(txt)
            st.divider()
