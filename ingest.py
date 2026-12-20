import chromadb
from datasets import load_dataset

#Configuration
DB_PATH= "./chroma_db"
COLLECTION_NAME = "medical_docs"
MAX_ROWS = 500          #Start with 500 Q&As
CHUNK_WORDS = 150       # good fit inside all-MiniLM-L6-v2's 256-token limit
OVERLAP_WORDS = 30
BATCH_SIZE = 100

def chunk_text( text: str, chunk_size: int = CHUNK_WORDS, overlap: int = OVERLAP_WORDS) -> list[str]:
    words = text.split()
    if len(words) <= chunk_size:
        return[text]

    chunks = []
    step = chunk_size - overlap
    for start in range(0, len(words), step):
        chunk = " ".join(words[start : start + chunk_size])
        chunks.append(chunk)
        if start + chunk_size >= len(words):
            break
    return chunks

def main():
    print("Loading cached MedQuAD dataset...")
    ds = load_dataset("keivalya/MedQuad-MedicalQnADataset", split="train")
    subset = ds.select(range(min(MAX_ROWS , len(ds))))

    db_client = chromadb.PersistentClient(path=DB_PATH)
    collection = db_client.get_or_create_collection(name=COLLECTION_NAME)

    ids, documents, metadatas = [], [], []

    for row_idx, row in enumerate(subset):
        question = (row.get("Question") or "").strip()
        answer = (row.get("Answer") or "").strip()
        qtype = (row.get("qtype") or "general").strip()

        if not question or not answer:
            continue

        for chunk_idx, chunk in enumerate(chunk_text(answer)):
            ids.append(f"medquad_{row_idx}_chunk_{chunk_idx}")
            documents.append(f"Question: {question}\nAnswer: {chunk}")
            metadatas.append({
                "source": f"MedQuAD ({qtype}) - {question[:70]}",
                "qtype": qtype,
                })
    print(f"Prepared {len(documents)} chunks from {len(subset)} Q&A pairs. Upserting in batches...")

    for i in range(0, len(documents), BATCH_SIZE):
        collection.upsert(
            ids = ids[ i : i + BATCH_SIZE],
            documents = documents[ i : i + BATCH_SIZE],
            metadatas= metadatas[ i : i + BATCH_SIZE],
        )
        done = min(i + BATCH_SIZE, len(documents))
        print(f" Upserted {done} / {len(documents)} chunks")
    print(f"\nDone! Total chunks now in '{COLLECTION_NAME}': {collection.count()}")


if __name__ == "__main__":
    main()
