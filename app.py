import streamlit as st
import chromadb
from dotenv import load_dotenv
from google import genai

#1. Loading gemini api key from my .env and initializing the Gemini Client 
load_dotenv()
ai_client = genai.Client()

#2. Initialize local ChromaDB (persists data inside ./chroma_db)
db_client = chromadb.PersistentClient(path="./chroma_db")
collection = db_client.get_or_create_collection(name="medical_docs")

#3. Sample NIH- style records
SAMPLE_DOCS = [
  {  "id": "doc_1",
    "source": "NIH - Glaucoma",
    "text": "Glaucoma is a group of diseases that can damage the eye's optic nerve and result in vision loss and blindness. Early symptoms often do not appear, making regular dilated eye exams critical."
  },
  { "id": "doc_2",
    "source": "NIH - Glaucoma",
    "text": "Common symptoms of Type 2 Diabetes include increased thirst, frequent urination, unintended weight loss, fatigue, and blurred vision. Risk factors include obesity and physical inactivity."
  },
  {
        "id": "doc_3",
        "source": "NIH - Hypertension",
        "text": "High blood pressure (hypertension) usually has no warning signs or symptoms. Measuring blood pressure is the only way to know if you have hypertension."
    }

]

#4. Embed and store documents once ( runs locally on your cpu)
if collection.count() == 0:
    collection.add(
        ids=[doc["id"] for doc in SAMPLE_DOCS],
        documents=[doc["text"] for doc in SAMPLE_DOCS],
        metadatas=[{"source": doc["source"]} for doc in SAMPLE_DOCS]
    )

#5. Streamlit UI

st.title(" Clinical Information Retreival Assistant")
st.caption(" Educational Prototype - not a substitute for professional medical advice.")

query = st.text_input("Enter symptoms or a medical question:")

if query:
    with st.spinner(" Searching for local databases and generating report... "):
        #A. Semantic search in local ChromaDB
        results = collection.query(query_texts=[query], n_results=2)
        retrieved_docs = results["documents"][0]
        retrieved_sources = [m["source"] for m in results["metadatas"][0]]

      # B. Build strict grounding & citation prompt
        context = "\n\n".join(
            [f"[{src}]: {txt}" for src, txt in zip(retrieved_sources, retrieved_docs)]
        )
        prompt = f"""You are a clinical information retrieval assistant.
Answer the user's query using ONLY the context below.
If the context does not contain enough information, say "I do not have enough information in my database to answer this."
Always cite the source name in brackets (e.g., [NIH - Type 2 Diabetes]).

Context:
{context}

User Query: {query}
Structured Report:"""

        # C. Generate report via Gemini 4 Hydrogen (Interactions API)
        interaction = ai_client.interactions.create(
            model="gemini-4-hydrogen",
            input=prompt
        )

        # D. Show report and raw retrieved chunks
        st.subheader("Generated Report")
        st.write(interaction.output_text)

        with st.expander("View Retrieved Database Sources"):
            for src, txt in zip(retrieved_sources, retrieved_docs):
                st.markdown(f"**{src}**")
                st.write(txt)