"""Build a bounded, cited evidence bundle for a downstream RAG model."""
from dataclasses import dataclass
import json


@dataclass(frozen=True)
class EvidenceBundle:
    text: str
    citations: tuple


def build_evidence(hits, max_chars=4000):
    """Serialize complete hits into JSON lines within a character budget.

    The source and zero-based word offset identify each passage. Duplicate
    citations are omitted. Empty output signals that no evidence fits.
    The character budget is not a model token budget.
    """
    if max_chars < 0:
        raise ValueError("max_chars must be nonnegative")
    lines, citations, seen = [], [], set()
    used = 0
    for hit in hits:
        p = hit.passage
        key = (p.source, p.start_word)
        if key in seen:
            continue
        line = json.dumps({"source": p.source, "start_word": p.start_word,
                           "text": p.text}, ensure_ascii=True)
        cost = len(line) + bool(lines)
        if used + cost > max_chars:
            continue
        lines.append(line)
        used += cost
        seen.add(key)
        citations.append(key)
    return EvidenceBundle("\n".join(lines), tuple(citations))
