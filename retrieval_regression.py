"""Compare labeled source retrieval across two local document versions."""
import argparse
import json
from pathlib import Path

from demo import DOCUMENTS, DOMAIN_ALIASES
from ingestion import load_text_documents
from source_index import SourceIndex


def compare_indexes(before, after, labels, *, k=3, before_aliases=None, after_aliases=None):
    """Compare the first rank of each expected source within the top k hits."""
    if type(k) is not int or k < 1:
        raise ValueError("k must be a positive integer")
    if not isinstance(labels, dict) or not labels:
        raise ValueError("labels must be a non-empty query-to-source object")
    if any(not isinstance(q, str) or not q.strip() or
           not isinstance(s, str) or not s.strip() for q, s in labels.items()):
        raise ValueError("each label must contain a non-empty query and source")

    def rank(index, query, expected, aliases):
        hits = index.search(query, k=k, aliases=aliases)
        return next((i for i, hit in enumerate(hits, 1)
                     if hit.passage.source == expected), None)

    results = []
    for query, expected in labels.items():
        old = rank(before, query, expected, before_aliases)
        new = rank(after, query, expected, after_aliases)
        results.append({"query": query, "expected_source": expected,
                        "before_rank": old, "after_rank": new})
    lost = [r for r in results if r["before_rank"] is not None and r["after_rank"] is None]
    gained = [r for r in results if r["before_rank"] is None and r["after_rank"] is not None]
    return {
        "k": k,
        "labeled_queries": len(results),
        "before_hit_rate": sum(r["before_rank"] is not None for r in results) / len(results),
        "after_hit_rate": sum(r["after_rank"] is not None for r in results) / len(results),
        "lost_sources": lost,
        "gained_sources": gained,
        "queries": results,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", action="store_true", help="Compare two fictional fixture versions")
    parser.add_argument("--baseline-dir", type=Path)
    parser.add_argument("--candidate-dir", type=Path)
    parser.add_argument("--labels", type=Path, help="JSON object mapping questions to source IDs")
    parser.add_argument("--expand-baseline", action="store_true")
    parser.add_argument("--expand-candidate", action="store_true")
    parser.add_argument("--k", type=int, default=3)
    args = parser.parse_args(argv)
    if args.k < 1:
        parser.error("--k must be positive")
    if args.demo:
        if any((args.baseline_dir, args.candidate_dir, args.labels,
                args.expand_baseline, args.expand_candidate)):
            parser.error("--demo cannot be combined with corpus or expansion options")
        from benchmark import CASES
        before_docs = DOCUMENTS
        after_docs = {**DOCUMENTS, "wind-log.txt":
                      "The sample wind turbine log records blade RPM and oscillation."}
        labels = dict(CASES)
        before_aliases, after_aliases = None, DOMAIN_ALIASES
    else:
        if not all((args.baseline_dir, args.candidate_dir, args.labels)):
            parser.error("provide --demo or both corpus directories and --labels")
        try:
            before_docs = load_text_documents(args.baseline_dir)
            after_docs = load_text_documents(args.candidate_dir)
            labels = json.loads(args.labels.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        before_aliases = DOMAIN_ALIASES if args.expand_baseline else None
        after_aliases = DOMAIN_ALIASES if args.expand_candidate else None
    try:
        report = compare_indexes(SourceIndex(before_docs), SourceIndex(after_docs), labels,
                                 k=args.k, before_aliases=before_aliases,
                                 after_aliases=after_aliases)
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2))
    return 1 if report["lost_sources"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
