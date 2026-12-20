import streamlit as st
import chromadb
from dotenv import load_dotenv
from google import genai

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
    with st.spinner("Searching local database and generating report..."):
        # A. Semantic search in local ChromaDB
        results = collection.query(query_texts=[query], n_results=3)
        retrieved_docs = results["documents"][0]
        retrieved_sources = [m.get("source", "Unknown") for m in results["metadatas"][0]]
        retrieved_distances = results["distances"][0]

        # B. Filter out weak matches using the distance threshold
        relevant_chunks = [
            (src, txt, dist)
            for src, txt, dist in zip(retrieved_sources, retrieved_docs, retrieved_distances)
            if dist <= DISTANCE_THRESHOLD
        ]

        if not relevant_chunks:
            st.subheader("Generated Report")
            st.write("I do not have enough information in my database to answer this.")
        else:
            # C. Build strict grounding & citation prompt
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

            # D. Generate report via Gemini 4 Hydrogen (Interactions API)
            interaction = ai_client.interactions.create(
                model="gemini-4-hydrogen",
                input=prompt
            )

            st.subheader("Generated Report")
            st.write(interaction.output_text)

    # E. Always show retrieved chunks + distance scores so you can tune the threshold
    with st.expander("View Retrieved Database Sources & Distance Scores"):
        for src, txt, dist in zip(retrieved_sources, retrieved_docs, retrieved_distances):
            status = "✅ Passed threshold" if dist <= DISTANCE_THRESHOLD else "❌ Filtered out"
            st.markdown(f"**{src}** — Distance: `{dist:.3f}` ({status})")
            st.write(txt)
            st.divider()