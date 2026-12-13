"""Match cached LLM responses to the rows in the current dataset."""

from __future__ import annotations

import json
from collections import defaultdict
from typing import Any


def evaluation_cache_key(item: dict[str, Any]) -> tuple[str, str, str]:
    # Context comes from CSV or JSONL. Serialize it consistently so nested
    # objects can be looked up regardless of their key order.
    context = json.dumps(item.get("context", ""), sort_keys=True)
    return (item["hypothesis"], item["ground_truth"], context)


def responses_needed_from_cache(
    cached_responses_map: dict[tuple[str, str, str], dict[str, Any]],
    evaluation_items: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Reuse each cache hit for every matching row, in cache-file order."""
    needed = defaultdict(list)
    for item in evaluation_items:
        needed[evaluation_cache_key(item)].append(item)

    hits = []
    for key, cached in cached_responses_map.items():
        for item in needed.get(key, ()):
            # Cache entries can come from a differently ordered dataset.
            response = {**cached.get("response", {}), "index": item["index"]}
            hits.append({**cached, "key": item, "response": response})
    return hits
