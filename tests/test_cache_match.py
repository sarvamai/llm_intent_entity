import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "cache_match",
    Path(__file__).resolve().parents[1] / "src/llm_intent_entity/cache_match.py",
)
_cache_match = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_cache_match)
evaluation_cache_key = _cache_match.evaluation_cache_key
responses_needed_from_cache = _cache_match.responses_needed_from_cache


def item(index, context=""):
    return {"index": index, "hypothesis": "h", "ground_truth": "g", "context": context}


def cache(*items):
    return {
        evaluation_cache_key(key): {
            "key": key,
            "response": {"index": key["index"], "intent_score": score},
        }
        for key, score in items
    }


def test_reordered_and_duplicate_rows_reuse_scores_at_their_current_indexes():
    cached = cache((item(0, "a"), 3), (item(1, "unused"), 7), (item(2, "b"), 9))
    items = [item(0, "b"), item(1, "a"), item(2, "b")]

    hits = responses_needed_from_cache(cached, items)

    # Hits keep cache-file order and fan out to all matching dataset rows.
    assert [hit["key"] for hit in hits] == [items[1], items[0], items[2]]
    assert [hit["response"] for hit in hits] == [
        {"index": 1, "intent_score": 3},
        {"index": 0, "intent_score": 9},
        {"index": 2, "intent_score": 9},
    ]
    assert cached[evaluation_cache_key(items[1])]["response"]["index"] == 0


def test_missing_context_matches_an_empty_cache_context():
    target = item(4)
    del target["context"]

    assert responses_needed_from_cache(cache((item(9), 3)), [target])[0]["key"] == target


def test_structured_context_matches_without_colliding_with_plain_text():
    cached = cache((item(4, {"a": ["turn 1", "turn 2"], "b": True}), 5))
    target = item(0, {"b": True, "a": ["turn 1", "turn 2"]})
    other = item(1, '{"a": ["turn 1", "turn 2"], "b": true}')

    hits = responses_needed_from_cache(cached, [target, other])

    assert [hit["key"] for hit in hits] == [target]
