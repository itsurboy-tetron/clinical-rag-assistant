import argparse
import heapq
import json
import re
import statistics
import time
from collections import defaultdict
from pathlib import Path

import chromadb
from rank_bm25 import BM25Okapi

DB_PATH = "./chroma_db"
COLLECTION_NAME = "medical_docs_v2"
DEFAULT_THRESHOLD = 1.2
TOP_K = 5
CANDIDATE_K = 20
RRF_K = 60

# Drops generic phrasing while preserving clinical intent terms (causes, symptoms, treatment, stages, etc.)
STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "if", "of", "for", "to", "in", "on",
    "at", "by", "with", "from", "as", "into", "about", "after", "before", "s",
    "is", "are", "was", "were", "be", "been", "being", "am",
    "do", "does", "did", "can", "could", "may", "might", "should", "would", "will",
    "what", "which", "who", "whom", "whose", "why", "how", "when", "where",
    "this", "that", "these", "those", "there", "their", "its", "it",
    "people", "person", "patient", "patients", "doctor", "doctors",
    "many", "much", "more", "most", "some", "any", "used", "using",
    "related", "affected", "known", "called", "also", "have", "has", "had",
}


def tokenize(text: str, use_stopwords: bool = True) -> list[str]:
    """Lowercase tokenizer preserving dotted locus codes (e.g., 16q24.3, 17q23.1q23.2)."""
    tokens = re.findall(r"[a-z0-9]+(?:\.[a-z0-9]+)*", (text or "").lower())
    if use_stopwords:
        filtered = [t for t in tokens if t not in STOPWORDS]
        return filtered if filtered else tokens
    return tokens


def build_bm25_index(collection, include_source: bool = False, use_stopwords: bool = True):
    """Load all chunks from ChromaDB and build a local BM25Okapi index."""
    data = collection.get(include=["documents", "metadatas"])
    doc_ids = data["ids"]
    documents = data["documents"] or [""] * len(doc_ids)
    metadatas = data["metadatas"] or [{}] * len(doc_ids)

    id_to_source = {}
    tokenized_corpus = []

    for cid, doc, meta in zip(doc_ids, documents, metadatas):
        meta = meta or {}
        source = meta.get("source", "")
        id_to_source[cid] = source
        if include_source:
            qtype = meta.get("qtype") or ""
            question = meta.get("question") or ""
            if qtype or question:
                # Adds explicit qtype and gives the question title a 2x BM25 boost
                text = f"{qtype} {question} {doc or ''}"
            else:
                # Fallback for v1.0 collection (no separate 'question' metadata)
                clean_source = re.sub(r"\bMedQuAD\b", " ", source, flags=re.IGNORECASE)
                text = f"{clean_source} {doc or ''}"
        else:
            text = doc or ""
        tokenized_corpus.append(tokenize(text, use_stopwords=use_stopwords))

    bm25 = BM25Okapi(tokenized_corpus)
    return bm25, doc_ids, id_to_source


def hybrid_retrieve(
    collection,
    bm25: BM25Okapi,
    doc_ids: list[str],
    id_to_source: dict[str, str],
    query: str,
    top_k: int,
    candidate_k: int,
    rrf_k: int,
    dense_weight: float,
    bm25_weight: float,
    use_stopwords: bool,
) -> dict:
    n_fetch = min(candidate_k, len(doc_ids))

    # 1. Dense candidates (ChromaDB squared L2; lower is better)
    dense_res = collection.query(
        query_texts=[query],
        n_results=n_fetch,
        include=["metadatas", "distances"],
    )
    dense_ids = dense_res["ids"][0]
    dense_dists = [float(d) for d in dense_res["distances"][0]]
    dense_dist_map = dict(zip(dense_ids, dense_dists))
    dense_rank_map = {cid: r for r, cid in enumerate(dense_ids, start=1)}
    gate_dist = dense_dists[0] if dense_dists else None

    # 2. BM25 candidates (keep only chunks with actual keyword overlap: score > 0)
    q_tokens = tokenize(query, use_stopwords=use_stopwords)
    bm25_rank_map = {}
    if q_tokens and bm25_weight > 0:
        bm25_scores = bm25.get_scores(q_tokens)
        top_bm25 = heapq.nlargest(
            n_fetch,
            ((float(bm25_scores[i]), i) for i in range(len(bm25_scores)) if bm25_scores[i] > 0),
        )
        bm25_rank_map = {doc_ids[idx]: r for r, (_, idx) in enumerate(top_bm25, start=1)}

    # 3. Weighted Reciprocal Rank Fusion
    rrf_scores: dict[str, float] = {}
    if dense_weight > 0:
        for cid, r in dense_rank_map.items():
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + dense_weight / (rrf_k + r)
    if bm25_weight > 0:
        for cid, r in bm25_rank_map.items():
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + bm25_weight / (rrf_k + r)

    fused_ids = sorted(
        rrf_scores.keys(),
        key=lambda cid: (
            -rrf_scores[cid],
            dense_rank_map.get(cid, 10**9),
            bm25_rank_map.get(cid, 10**9),
        ),
    )[:top_k]

    hits = [
        {
            "id": cid,
            "source": id_to_source[cid],
            "rrf_score": round(rrf_scores[cid], 6),
            "dense_rank": dense_rank_map.get(cid),
            "bm25_rank": bm25_rank_map.get(cid),
            "dense_dist": dense_dist_map.get(cid),
        }
        for cid in fused_ids
    ]

    return {
        "gate_dist": gate_dist,
        "dense_top1_source": id_to_source[dense_ids[0]] if dense_ids else "",
        "dense_rank_map": dense_rank_map,
        "bm25_rank_map": bm25_rank_map,
        "hits": hits,
    }


def compute_group_metrics(results: list[dict]) -> dict:
    groups = defaultdict(list)
    for r in results:
        groups[r.get("query_type", "unknown")].append(r)

    breakdown = {}
    for qtype, rows in sorted(groups.items()):
        n = len(rows)
        breakdown[qtype] = {
            "n": n,
            "hit_at_1": round(sum(1 for r in rows if r["rank"] == 1) / n, 4),
            "hit_at_3": round(sum(1 for r in rows if r["rank"] is not None and r["rank"] <= 3) / n, 4),
            "hit_at_5": round(sum(1 for r in rows if r["rank"] is not None and r["rank"] <= 5) / n, 4),
            "mrr": round(sum((1.0 / r["rank"]) if r["rank"] is not None else 0.0 for r in rows) / n, 4),
        }
    return breakdown


def evaluate(
    collection,
    bm25: BM25Okapi,
    doc_ids: list[str],
    id_to_source: dict[str, str],
    eval_data: dict,
    top_k: int,
    candidate_k: int,
    rrf_k: int,
    dense_weight: float,
    bm25_weight: float,
    default_threshold: float,
    include_source: bool,
    use_stopwords: bool,
) -> dict:
    in_cases = eval_data.get("in_corpus", [])
    ooc_cases = eval_data.get("out_of_corpus", [])

    hybrid_retrieve(
        collection, bm25, doc_ids, id_to_source, "warmup query",
        1, candidate_k, rrf_k, dense_weight, bm25_weight, use_stopwords,
    )

    in_results = []
    for case in in_cases:
        t0 = time.perf_counter()
        out = hybrid_retrieve(
            collection, bm25, doc_ids, id_to_source, case["query"],
            top_k=top_k, candidate_k=candidate_k, rrf_k=rrf_k,
            dense_weight=dense_weight, bm25_weight=bm25_weight,
            use_stopwords=use_stopwords,
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0

        hits = out["hits"]
        expected = case["expected_source"]
        rank = None
        matched_hit = None
        for idx, h in enumerate(hits, start=1):
            if h["source"] == expected:
                rank = idx
                matched_hit = h
                break

        best_dense_pool_rank = min(
            (r for cid, r in out["dense_rank_map"].items() if id_to_source[cid] == expected),
            default=None,
        )
        best_bm25_pool_rank = min(
            (r for cid, r in out["bm25_rank_map"].items() if id_to_source[cid] == expected),
            default=None,
        )

        in_results.append(
            {
                "query": case["query"],
                "query_type": case.get("query_type", "unknown"),
                "expected_source": expected,
                "rank": rank,
                "top1_distance": out["gate_dist"],
                "matched_dense_dist": matched_hit["dense_dist"] if matched_hit else None,
                "matched_dense_pool_rank": best_dense_pool_rank,
                "matched_bm25_pool_rank": best_bm25_pool_rank,
                "top1_source": hits[0]["source"] if hits else "",
                "top1_rrf_score": hits[0]["rrf_score"] if hits else None,
                "top1_dense_rank": hits[0]["dense_rank"] if hits else None,
                "top1_bm25_rank": hits[0]["bm25_rank"] if hits else None,
                "latency_ms": latency_ms,
            }
        )

    ooc_results = []
    for case in ooc_cases:
        t0 = time.perf_counter()
        out = hybrid_retrieve(
            collection, bm25, doc_ids, id_to_source, case["query"],
            top_k=top_k, candidate_k=candidate_k, rrf_k=rrf_k,
            dense_weight=dense_weight, bm25_weight=bm25_weight,
            use_stopwords=use_stopwords,
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0

        hits = out["hits"]
        ooc_results.append(
            {
                "query": case["query"],
                "top1_distance": out["gate_dist"],
                "top1_source": hits[0]["source"] if hits else "",
                "dense_top1_source": out["dense_top1_source"],
                "latency_ms": latency_ms,
            }
        )

    n_in = len(in_results)
    n_ooc = len(ooc_results)

    hit1 = sum(1 for r in in_results if r["rank"] == 1) / n_in if n_in else 0.0
    hit3 = sum(1 for r in in_results if r["rank"] is not None and r["rank"] <= 3) / n_in if n_in else 0.0
    hit5 = sum(1 for r in in_results if r["rank"] is not None and r["rank"] <= 5) / n_in if n_in else 0.0
    mrr = sum((1.0 / r["rank"]) if r["rank"] is not None else 0.0 for r in in_results) / n_in if n_in else 0.0

    in_d = [r["top1_distance"] for r in in_results if r["top1_distance"] is not None]
    ooc_d = [r["top1_distance"] for r in ooc_results if r["top1_distance"] is not None]
    latencies = [r["latency_ms"] for r in in_results + ooc_results]

    thresholds = [0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4]
    sweep = []
    for t in thresholds:
        in_pass = (
            sum(1 for r in in_results if r["top1_distance"] is not None and r["top1_distance"] <= t) / n_in
            if n_in
            else 0.0
        )
        # Query-level refusal gate on collection's best dense distance (RRF scores aren't calibrated)
        gated_hit3 = (
            sum(
                1
                for r in in_results
                if r["rank"] is not None
                and r["rank"] <= 3
                and r["top1_distance"] is not None
                and r["top1_distance"] <= t
            )
            / n_in
            if n_in
            else 0.0
        )
        ooc_refuse = (
            sum(1 for r in ooc_results if r["top1_distance"] is not None and r["top1_distance"] > t) / n_ooc
            if n_ooc
            else 0.0
        )
        balanced_acc = (in_pass + ooc_refuse) / 2.0
        sweep.append(
            {
                "threshold": t,
                "in_pass_rate": round(in_pass, 4),
                "gated_hit3": round(gated_hit3, 4),
                "ooc_refusal_rate": round(ooc_refuse, 4),
                "balanced_accuracy": round(balanced_acc, 4),
            }
        )

    src_tag = "with_source" if include_source else "doc_only"
    sw_tag = "sw" if use_stopwords else "raw"
    mode = f"hybrid_rrf_{src_tag}_{sw_tag}_d{dense_weight:g}_b{bm25_weight:g}"

    return {
        "mode": mode,
        "collection": collection.name,
        "indexed_chunks": len(doc_ids),
        "n_in_corpus": n_in,
        "n_out_of_corpus": n_ooc,
        "default_threshold": default_threshold,
        "rrf_k": rrf_k,
        "candidate_k": candidate_k,
        "dense_weight": dense_weight,
        "bm25_weight": bm25_weight,
        "include_source_in_bm25": include_source,
        "use_stopwords": use_stopwords,
        "metrics": {
            "hit_at_1": round(hit1, 4),
            "hit_at_3": round(hit3, 4),
            "hit_at_5": round(hit5, 4),
            "mrr": round(mrr, 4),
            "avg_latency_ms": round(statistics.mean(latencies), 2) if latencies else 0.0,
            "p95_latency_ms": (
                round(sorted(latencies)[int(0.95 * (len(latencies) - 1))], 2) if latencies else 0.0
            ),
            "in_corpus_dist_mean": round(statistics.mean(in_d), 3) if in_d else None,
            "in_corpus_dist_max": round(max(in_d), 3) if in_d else None,
            "ooc_dist_min": round(min(ooc_d), 3) if ooc_d else None,
            "ooc_dist_mean": round(statistics.mean(ooc_d), 3) if ooc_d else None,
        },
        "by_query_type": compute_group_metrics(in_results),
        "threshold_sweep": sweep,
        "misses_top3": [r for r in in_results if r["rank"] is None or r["rank"] > 3],
        "ooc_false_accepts": [
            r
            for r in ooc_results
            if r["top1_distance"] is not None and r["top1_distance"] <= default_threshold
        ],
    }


def print_report(report: dict, baseline: dict | None = None) -> None:
    m = report["metrics"]
    print(f"\n=== Retrieval Benchmark ({report['mode']}) ===")
    print(
        f"Collection: {report['collection']} | Chunks: {report['indexed_chunks']} | "
        f"RRF k={report['rrf_k']} | candidate_k={report['candidate_k']} | "
        f"weights=({report['dense_weight']:g}, {report['bm25_weight']:g})"
    )
    print(
        f"Test Cases: {report['n_in_corpus']} in-corpus | {report['n_out_of_corpus']} out-of-corpus\n"
    )

    print(
        f"Hit@1: {m['hit_at_1']*100:5.1f}% | Hit@3: {m['hit_at_3']*100:5.1f}% | "
        f"Hit@5: {m['hit_at_5']*100:5.1f}% | MRR: {m['mrr']:.4f}"
    )
    print(f"Latency (warm): avg {m['avg_latency_ms']:.1f} ms | p95 {m['p95_latency_ms']:.1f} ms")
    print(
        f"Dense Gate (Squared L2) — In-corpus: mean {m['in_corpus_dist_mean']} "
        f"(max {m['in_corpus_dist_max']}) | OOC: min {m['ooc_dist_min']} (mean {m['ooc_dist_mean']})"
    )

    if baseline:
        if baseline.get("collection") != report["collection"]:
            print(
                f"\n[WARN] Skipping delta: baseline is '{baseline.get('collection')}', "
                f"current run is '{report['collection']}'."
            )
        else:
            bm = baseline["metrics"]
            print(f"\n--- Delta vs. {baseline['mode']} ---")
            print(f"{'Metric':<14} | {'Dense':>9} | {'Hybrid':>9} | {'Delta':>10}")
            print("-" * 52)
            for label, key, is_pct in [
                ("Hit@1", "hit_at_1", True),
                ("Hit@3", "hit_at_3", True),
                ("Hit@5", "hit_at_5", True),
                ("MRR", "mrr", False),
                ("Avg Latency", "avg_latency_ms", False),
            ]:
                b_val = bm[key]
                h_val = m[key]
                diff = h_val - b_val
                if is_pct:
                    print(f"{label:<14} | {b_val*100:>8.1f}% | {h_val*100:>8.1f}% | {diff*100:>+8.1f}pp")
                elif key == "mrr":
                    print(f"{label:<14} | {b_val:>9.4f} | {h_val:>9.4f} | {diff:>+10.4f}")
                else:
                    print(f"{label:<14} | {b_val:>7.1f}ms | {h_val:>7.1f}ms | {diff:>+8.1f}ms")

    if len(report.get("by_query_type", {})) > 1:
        print("\nBreakdown by query_type:")
        print(f"{'Type':<16} | {'N':>3} | {'Hit@1':>7} | {'Hit@3':>7} | {'Hit@5':>7} | {'MRR':>6}")
        print("-" * 58)
        for qtype, g in report["by_query_type"].items():
            print(
                f"{qtype:<16} | {g['n']:>3} | {g['hit_at_1']*100:>6.1f}% | "
                f"{g['hit_at_3']*100:>6.1f}% | {g['hit_at_5']*100:>6.1f}% | {g['mrr']:>6.3f}"
            )

    print("\nThreshold Sweep (Dense Squared L2 Gate):")
    print(f"{'Thresh':>6} | {'In-Pass':>8} | {'Gated@3':>8} | {'OOC Refusal':>11} | {'Bal. Acc':>8}")
    print("-" * 52)
    for row in report["threshold_sweep"]:
        marker = "  <-- current" if row["threshold"] == report["default_threshold"] else ""
        print(
            f"{row['threshold']:>6.1f} | {row['in_pass_rate']*100:>7.1f}% | "
            f"{row['gated_hit3']*100:>7.1f}% | {row['ooc_refusal_rate']*100:>10.1f}% | "
            f"{row['balanced_accuracy']*100:>7.1f}%{marker}"
        )

    if report["misses_top3"]:
        print(f"\nTop-3 Misses ({len(report['misses_top3'])}):")
        for r in report["misses_top3"][:10]:
            print(
                f"  - [{r['query_type']}] {r['query']!r} | fused_rank={r['rank']} "
                f"(pool d={r['matched_dense_pool_rank']}, bm25={r['matched_bm25_pool_rank']})\n"
                f"    top1={r['top1_source']} (d={r['top1_dense_rank']}, bm25={r['top1_bm25_rank']})"
            )

    if report["ooc_false_accepts"]:
        print(
            f"\nOOC False Accepts at <= {report['default_threshold']} ({len(report['ooc_false_accepts'])}):"
        )
        for r in report["ooc_false_accepts"]:
            print(
                f"  - Query: {r['query']!r} | dense_top1_d={r['top1_distance']:.3f} | "
                f"top1={r['top1_source']}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline Hybrid RAG (Dense + BM25 + Weighted RRF) evaluation")
    parser.add_argument("--collection", default=COLLECTION_NAME, help="ChromaDB collection name")
    parser.add_argument("--eval-set", default="eval_set_v2_hard.json", help="Path to JSON test set")
    parser.add_argument("--out", default="eval_v2_hybrid_hard.json", help="Output report JSON path")
    parser.add_argument("--compare", default="eval_v2_dense_hard.json", help="Optional baseline JSON to diff")
    parser.add_argument("--top-k", type=int, default=TOP_K)
    parser.add_argument("--candidate-k", type=int, default=CANDIDATE_K)
    parser.add_argument("--rrf-k", type=int, default=RRF_K)
    parser.add_argument("--dense-weight", type=float, default=1.0)
    parser.add_argument("--bm25-weight", type=float, default=1.0)
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    parser.add_argument(
        "--include-source",
        action="store_true",
        help="Include explicit qtype + question title boost in BM25 index",
    )
    parser.add_argument(
        "--no-stopwords",
        action="store_true",
        help="Disable stopword filtering in BM25 tokenizer",
    )
    args = parser.parse_args()

    client = chromadb.PersistentClient(path=DB_PATH)
    collection = client.get_collection(name=args.collection)

    use_stopwords = not args.no_stopwords
    t0 = time.perf_counter()
    bm25, doc_ids, id_to_source = build_bm25_index(
        collection, include_source=args.include_source, use_stopwords=use_stopwords
    )
    print(f"Built BM25 index over {len(doc_ids)} chunks in {(time.perf_counter() - t0)*1000:.1f} ms")

    eval_data = json.loads(Path(args.eval_set).read_text(encoding="utf-8"))
    report = evaluate(
        collection, bm25, doc_ids, id_to_source, eval_data,
        top_k=args.top_k, candidate_k=args.candidate_k, rrf_k=args.rrf_k,
        dense_weight=args.dense_weight, bm25_weight=args.bm25_weight,
        default_threshold=args.threshold,
        include_source=args.include_source, use_stopwords=use_stopwords,
    )

    baseline = None
    compare_path = Path(args.compare) if args.compare else None
    if compare_path and compare_path.exists():
        baseline = json.loads(compare_path.read_text(encoding="utf-8"))

    print_report(report, baseline=baseline)

    out_path = Path(args.out)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved JSON report -> {out_path}")


if __name__ == "__main__":
    main()