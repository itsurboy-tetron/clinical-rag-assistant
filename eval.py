import argparse
import json
import re
import statistics
import time
from collections import defaultdict
from pathlib import Path

import chromadb

DB_PATH = "./chroma_db"
COLLECTION_NAME = "medical_docs_v2"
DEFAULT_THRESHOLD = 1.2
TOP_K = 5

DEFAULT_OOC = [
    {"query": "how to bake sourdough bread at home", "note": "non-medical"},
    {"query": "difference between TCP and UDP networking", "note": "non-medical"},
    {"query": "stock market price to earnings ratio", "note": "non-medical"},
    {"query": "car brake pads squeaking when stopping", "note": "non-medical"},
    {"query": "best fertilizer for tomato plants", "note": "non-medical"},
    {"query": "how to replace drywall anchors in a wall", "note": "non-medical"},
    {"query": "best hiking trails near Tokyo in autumn", "note": "non-medical"},
    {"query": "python list comprehension vs generator expression", "note": "non-medical"},
]


def clean_question_from_source(source: str) -> str:
    """Strip 'MedQuAD (<qtype>) - ' wrapper into a natural query string."""
    q = re.sub(r"^MedQuAD\s*\([^)]*\)\s*-\s*", "", source).strip()
    q = re.sub(r"\s*\(are\)\s*", " ", q)
    q = re.sub(r"\s+", " ", q).strip()
    return q


def build_default_eval_set(collection, n_in_corpus: int = 40) -> dict:
    """Create a deterministic starter eval set from indexed sources + OOC queries."""
    data = collection.get(include=["metadatas"])
    unique_sources = sorted(
        {m.get("source", "") for m in (data.get("metadatas") or []) if m and m.get("source")}
    )
    if not unique_sources:
        raise RuntimeError("Collection has no entries with 'source' metadata.")

    step = max(1, len(unique_sources) // n_in_corpus)
    sampled = unique_sources[::step][:n_in_corpus]

    in_corpus = [
        {
            "query": clean_question_from_source(src),
            "expected_source": src,
            "query_type": "auto_extracted",
        }
        for src in sampled
    ]

    return {
        "note": (
            f"Auto-extracted from '{collection.name}'. Optimistic upper bound because "
            "queries mirror source titles; use eval_set_v2_hard.json for leak-free testing."
        ),
        "in_corpus": in_corpus,
        "out_of_corpus": [dict(item) for item in DEFAULT_OOC],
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


def evaluate(collection, eval_data: dict, top_k: int, default_threshold: float) -> dict:
    in_cases = eval_data.get("in_corpus", [])
    ooc_cases = eval_data.get("out_of_corpus", [])

    # Warm up ONNX embedder + HNSW index so cold start doesn't skew latency
    collection.query(query_texts=["warmup query"], n_results=1)

    in_results = []
    for case in in_cases:
        t0 = time.perf_counter()
        res = collection.query(
            query_texts=[case["query"]],
            n_results=top_k,
            include=["metadatas", "distances"],
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0

        metas = res["metadatas"][0]
        dists = [float(d) for d in res["distances"][0]]
        sources = [(m or {}).get("source", "") for m in metas]

        rank = None
        for idx, src in enumerate(sources, start=1):
            if src == case["expected_source"]:
                rank = idx
                break

        in_results.append(
            {
                "query": case["query"],
                "query_type": case.get("query_type", "unknown"),
                "expected_source": case["expected_source"],
                "rank": rank,
                "top1_distance": dists[0] if dists else None,
                "matched_distance": dists[rank - 1] if rank is not None else None,
                "top1_source": sources[0] if sources else "",
                "latency_ms": latency_ms,
            }
        )

    ooc_results = []
    for case in ooc_cases:
        t0 = time.perf_counter()
        res = collection.query(
            query_texts=[case["query"]],
            n_results=top_k,
            include=["metadatas", "distances"],
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0

        metas = res["metadatas"][0]
        dists = [float(d) for d in res["distances"][0]]
        ooc_results.append(
            {
                "query": case["query"],
                "top1_distance": dists[0] if dists else None,
                "top1_source": (metas[0] or {}).get("source", "") if metas else "",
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
        # Chunk-level gate: matches dense app.py filtering each returned chunk by distance <= t
        gated_hit3 = (
            sum(
                1
                for r in in_results
                if r["rank"] is not None
                and r["rank"] <= 3
                and r["matched_distance"] is not None
                and r["matched_distance"] <= t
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

    return {
        "mode": "dense_only",
        "collection": collection.name,
        "indexed_chunks": collection.count(),
        "n_in_corpus": n_in,
        "n_out_of_corpus": n_ooc,
        "default_threshold": default_threshold,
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


def print_report(report: dict) -> None:
    m = report["metrics"]
    print(f"\n=== Retrieval Benchmark ({report['mode']}) ===")
    print(f"Collection: {report['collection']} | Chunks: {report['indexed_chunks']}")
    print(f"Test Cases: {report['n_in_corpus']} in-corpus | {report['n_out_of_corpus']} out-of-corpus\n")

    print(
        f"Hit@1: {m['hit_at_1']*100:5.1f}% | Hit@3: {m['hit_at_3']*100:5.1f}% | "
        f"Hit@5: {m['hit_at_5']*100:5.1f}% | MRR: {m['mrr']:.4f}"
    )
    print(f"Latency (warm): avg {m['avg_latency_ms']:.1f} ms | p95 {m['p95_latency_ms']:.1f} ms")
    print(
        f"Squared L2 — In-corpus: mean {m['in_corpus_dist_mean']} (max {m['in_corpus_dist_max']}) | "
        f"OOC: min {m['ooc_dist_min']} (mean {m['ooc_dist_mean']})\n"
    )

    if len(report.get("by_query_type", {})) > 1:
        print("Breakdown by query_type:")
        print(f"{'Type':<16} | {'N':>3} | {'Hit@1':>7} | {'Hit@3':>7} | {'Hit@5':>7} | {'MRR':>6}")
        print("-" * 58)
        for qtype, g in report["by_query_type"].items():
            print(
                f"{qtype:<16} | {g['n']:>3} | {g['hit_at_1']*100:>6.1f}% | "
                f"{g['hit_at_3']*100:>6.1f}% | {g['hit_at_5']*100:>6.1f}% | {g['mrr']:>6.3f}"
            )
        print()

    print("Threshold Sweep (Squared L2):")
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
                f"  - [{r['query_type']}] {r['query']!r} | rank={r['rank']} | "
                f"top1={r['top1_source']} (d={r['top1_distance']:.3f})"
            )

    if report["ooc_false_accepts"]:
        print(f"\nOOC False Accepts at <= {report['default_threshold']} ({len(report['ooc_false_accepts'])}):")
        for r in report["ooc_false_accepts"]:
            print(f"  - Query: {r['query']!r} | top1={r['top1_source']} (d={r['top1_distance']:.3f})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline RAG retrieval evaluation")
    parser.add_argument("--collection", default=COLLECTION_NAME, help="ChromaDB collection name")
    parser.add_argument("--eval-set", default="eval_set_v2_hard.json", help="Path to JSON test set")
    parser.add_argument("--out", default="eval_v2_dense_hard.json", help="Output report JSON path")
    parser.add_argument("--n-samples", type=int, default=40, help="Auto-extracted in-corpus count")
    parser.add_argument("--top-k", type=int, default=TOP_K)
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    args = parser.parse_args()

    client = chromadb.PersistentClient(path=DB_PATH)
    collection = client.get_collection(name=args.collection)

    eval_path = Path(args.eval_set)
    if not eval_path.exists():
        eval_data = build_default_eval_set(collection, n_in_corpus=args.n_samples)
        eval_path.write_text(json.dumps(eval_data, indent=2, ensure_ascii=False), encoding="utf-8")
        print(
            f"Created starter test set: {eval_path} "
            f"({len(eval_data['in_corpus'])} in-corpus, {len(eval_data['out_of_corpus'])} OOC)"
        )
    else:
        eval_data = json.loads(eval_path.read_text(encoding="utf-8"))

    report = evaluate(collection, eval_data, top_k=args.top_k, default_threshold=args.threshold)
    print_report(report)

    out_path = Path(args.out)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved JSON report -> {out_path}")


if __name__ == "__main__":
    main()