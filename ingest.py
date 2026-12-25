import argparse
import hashlib
import re
import time

import chromadb
from datasets import load_dataset

DB_PATH = "./chroma_db"
DEFAULT_COLLECTION = "medical_docs_v2"
DEFAULT_MAX_ROWS = 5000     # Use 0 for all ~16,407 rows
DEFAULT_SEED = 42
DEFAULT_BATCH_SIZE = 250    # Safe under SQLite/ChromaDB limits (capped dynamically)

# Keep total embedded text comfortably inside all-MiniLM-L6-v2's 256 word-piece cap
MAX_TOTAL_WORDS = 140       # Question + labels + answer chunk combined
MAX_ANSWER_WORDS = 115
MIN_ANSWER_WORDS = 50
OVERLAP_WORDS = 25

# Catches degenerate MedQuAD titles like "What is (are)  ?" while keeping short ones like "What is TB?"
TEMPLATE_NOISE_RE = re.compile(
    r"\b(?:what is \(are\)|what is|what are|who is at risk for|how to diagnose|"
    r"how to prevent|what causes|how common is|what are the symptoms of|"
    r"what are the treatments for|what is the outlook for|"
    r"what research \(or clinical trials\) is being done for|"
    r"how can (?:i|patients|we) prevent(?: the spread of)?|"
    r"how can these diseases be treated for)\b",
    flags=re.IGNORECASE,
)
FILLER_TOKENS = {"the", "a", "an", "of", "for", "to", "in", "on", "is", "are", "and", "or", "by", "with"}


def normalize_text(text: str | None) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def is_valid_question(question: str) -> bool:
    """Reject blank or placeholder template titles with no medical subject."""
    if not question:
        return False
    remainder = TEMPLATE_NOISE_RE.sub(" ", question)
    tokens = [
        tok for tok in re.findall(r"[a-z0-9]+", remainder.lower())
        if tok not in FILLER_TOKENS
    ]
    return len("".join(tokens)) >= 2


def make_doc_id(question: str, answer: str) -> str:
    """Content-addressed ID: stable across shuffling, filtering, and scaling."""
    key = f"{question.lower()}||{answer.lower()}"
    return hashlib.sha1(key.encode("utf-8")).hexdigest()[:12]


def chunk_text(text: str, max_words: int, overlap_words: int) -> list[str]:
    words = text.split()
    max_words = max(MIN_ANSWER_WORDS, max_words)
    overlap_words = min(overlap_words, max_words // 3)

    if len(words) <= max_words:
        return [" ".join(words)]

    chunks = []
    step = max_words - overlap_words
    for start in range(0, len(words), step):
        chunks.append(" ".join(words[start : start + max_words]))
        if start + max_words >= len(words):
            break
    return chunks


def main() -> None:
    parser = argparse.ArgumentParser(description="MedQuAD ingestion pipeline (v2)")
    parser.add_argument("--db-path", default=DB_PATH)
    parser.add_argument("--collection", default=DEFAULT_COLLECTION)
    parser.add_argument("--max-rows", type=int, default=DEFAULT_MAX_ROWS, help="0 = ingest full dataset")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--reset", action="store_true", help="Delete and rebuild target collection")
    args = parser.parse_args()

    print("Loading cached MedQuAD dataset...")
    ds = load_dataset("keivalya/MedQuad-MedicalQnADataset", split="train")
    print(f"Dataset loaded: {len(ds)} total rows.")

    # Deterministic shuffle so partial subsets represent all medical topics evenly
    if args.max_rows and args.max_rows < len(ds):
        subset = ds.shuffle(seed=args.seed).select(range(args.max_rows))
    else:
        subset = ds.shuffle(seed=args.seed)

    db_client = chromadb.PersistentClient(path=args.db_path)
    if args.reset:
        try:
            db_client.delete_collection(name=args.collection)
            print(f"Deleted existing collection '{args.collection}'.")
        except Exception as exc:
            print(f"No existing collection '{args.collection}' to delete ({type(exc).__name__}).")

    collection = db_client.get_or_create_collection(name=args.collection)

    ids, documents, metadatas = [], [], []
    seen_doc_ids: set[str] = set()
    skipped_empty = 0
    skipped_bad_title: list[str] = []
    skipped_dupes = 0

    for row in subset:
        question = normalize_text(row.get("Question"))
        answer = normalize_text(row.get("Answer"))
        qtype = normalize_text(row.get("qtype") or "general").lower()

        if not question or not answer:
            skipped_empty += 1
            continue

        if not is_valid_question(question):
            skipped_bad_title.append(question)
            continue

        doc_id = make_doc_id(question, answer)
        if doc_id in seen_doc_ids:
            skipped_dupes += 1
            continue
        seen_doc_ids.add(doc_id)

        # Dynamically shrink answer chunk size when question is long
        q_words = len(question.split())
        answer_budget = max(
            MIN_ANSWER_WORDS,
            min(MAX_ANSWER_WORDS, MAX_TOTAL_WORDS - q_words - 2),
        )
        chunks = chunk_text(answer, max_words=answer_budget, overlap_words=OVERLAP_WORDS)
        total_chunks = len(chunks)

        for chunk_idx, chunk in enumerate(chunks):
            ids.append(f"medquad_{doc_id}_c{chunk_idx}")
            documents.append(f"Question: {question}\nAnswer: {chunk}")
            metadatas.append({
                "source": f"MedQuAD ({qtype}) - {question}",  # Full untruncated title
                "question": question,
                "qtype": qtype,
                "doc_id": doc_id,
                "chunk_index": chunk_idx,
                "total_chunks": total_chunks,
                "word_count": len(chunk.split()),
            })

    print(
        f"\nCleaned {len(subset)} rows -> {len(seen_doc_ids)} unique Q&As -> {len(documents)} chunks\n"
        f"  Skipped empty: {skipped_empty} | bad/blank titles: {len(skipped_bad_title)} | duplicates: {skipped_dupes}"
    )
    if skipped_bad_title:
        print(f"  Sample dropped titles: {skipped_bad_title[:5]}")

    safe_batch = min(args.batch_size, db_client.get_max_batch_size())
    print(f"\nUpserting into '{args.collection}' (batch size: {safe_batch})...")

    t0 = time.perf_counter()
    total = len(documents)
    for i in range(0, total, safe_batch):
        collection.upsert(
            ids=ids[i : i + safe_batch],
            documents=documents[i : i + safe_batch],
            metadatas=metadatas[i : i + safe_batch],
        )
        done = min(i + safe_batch, total)
        elapsed = time.perf_counter() - t0
        rate = done / elapsed if elapsed > 0 else 0.0
        eta = (total - done) / rate if rate > 0 else 0.0
        print(f"  Upserted {done:>5} / {total} chunks | {elapsed:5.1f}s elapsed | ETA {eta:5.1f}s")

    print(f"\nDone! '{args.collection}' now holds {collection.count()} chunks.")
    print(f"Collections in {args.db_path}: {[c.name for c in db_client.list_collections()]}")


if __name__ == "__main__":
    main()