"""Measure retrieval on the demo's fictional maintenance documents."""
import argparse
import json

from demo import DOCUMENTS
from source_index import SourceIndex


CASES = (
    ("pump inlet pressure", "pump-check.txt"),
    ("rotor vibration", "wind-log.txt"),
    ("inverter status", "solar-log.txt"),
    ("bearing inspection", "pump-check.txt"),
    ("photovoltaic production", "solar-log.txt"),
)
NO_ANSWER = ("gearbox lubricant", "substation voltage")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expand", action="store_true",
                        help="Enable illustrative domain aliases")
    args = parser.parse_args()
    aliases = {"photovoltaic": ("solar",), "production": ("output",)} if args.expand else None
    index = SourceIndex(DOCUMENTS)
    ranks = []
    for query, expected in CASES:
        hits = index.search(query, k=3, aliases=aliases)
        rank = next((i for i, hit in enumerate(hits, 1)
                     if hit.passage.source == expected), None)
        ranks.append(rank)
    print(json.dumps({
        "query_expansion": args.expand,
        "labeled_queries": len(CASES),
        "hit_rate_at_3": sum(rank is not None for rank in ranks) / len(ranks),
        "mrr_at_3": sum(1 / rank for rank in ranks if rank is not None) / len(ranks),
        "missed_queries": [query for (query, _), rank in zip(CASES, ranks) if rank is None],
        "no_answer_queries": len(NO_ANSWER),
        "no_answer_queries_with_no_hits": sum(not index.search(query, aliases=aliases) for query in NO_ANSWER),
    }, indent=2))


if __name__ == "__main__":
    main()
