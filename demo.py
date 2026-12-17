"""Run a local retrieval demo with fictional energy operations documents."""
import argparse
import sys

from context import build_evidence
from source_index import SourceIndex


DOCUMENTS = {
    "pump-check.txt": "The sample pump checklist records inlet pressure and bearing temperature.",
    "wind-log.txt": "The sample wind turbine log records rotor speed and vibration.",
    "solar-log.txt": "The sample solar array log records inverter status and daily output.",
}


# Illustrative domain vocabulary used by the demo and benchmark.
DOMAIN_ALIASES = {"photovoltaic": ("solar",), "production": ("output",)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query", help="Question to search for")
    parser.add_argument("--max-chars", type=int, default=4000,
                        help="Maximum serialized evidence characters")
    parser.add_argument("--expand", action="store_true",
                        help="Enable illustrative domain aliases")
    args = parser.parse_args(argv)
    if args.max_chars < 0:
        parser.error("--max-chars must be nonnegative")
    aliases = DOMAIN_ALIASES if args.expand else None
    hits = SourceIndex(DOCUMENTS).search(args.query, aliases=aliases)
    bundle = build_evidence(hits, args.max_chars)
    if not bundle.citations:
        print("No evidence found within the budget.", file=sys.stderr)
        return 1
    print(bundle.text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
