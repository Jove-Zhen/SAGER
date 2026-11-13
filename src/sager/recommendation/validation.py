"""Validate model rankings against the current candidate set."""

from math import isfinite
from numbers import Integral, Real


def validate_candidate_ranking(entries, candidates, *, scored=False):
    if not isinstance(entries, list) or not entries:
        raise ValueError("Ranking must be a nonempty list")
    candidate_ids = [candidate['id'] for candidate in candidates]
    if len(entries) != len(candidate_ids):
        raise ValueError("Ranking must contain every candidate exactly once")
    expected = set(candidate_ids)
    seen = set()
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("Ranking entries must be objects")
        item_id = entry.get('item_id')
        if isinstance(item_id, bool) or not isinstance(item_id, Integral):
            raise ValueError("Ranking item IDs must be integers")
        if item_id not in expected or item_id in seen:
            raise ValueError("Ranking must contain only unique candidate IDs")
        if not isinstance(entry.get('rationale'), str):
            raise ValueError("Ranking rationales must be strings")
        seen.add(item_id)
        if scored:
            score = entry.get('score')
            if (isinstance(score, bool) or not isinstance(score, Real)
                    or not isfinite(score) or not 0 <= score <= 1):
                raise ValueError("Ranking scores must be finite numbers between zero and one")
    if seen != expected:
        raise ValueError("Ranking must contain every candidate exactly once")
