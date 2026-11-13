"""Evaluate ordered factor adjustments without changing arithmetic order."""

from dataclasses import dataclass
import operator

import numpy as np


_COMPARISONS = {
    ">": operator.gt, ">=": operator.ge,
    "<": operator.lt, "<=": operator.le, "==": operator.eq,
}
_FEATURE_DEFAULTS = (
    ("edge_weight", 0.0), ("metadata_overlap_score", 0.0),
    ("co_interaction_count", 0), ("memory_similarity_score", 0.0),
    ("recency_days", 0), ("neighbor_type", "item"),
)


@dataclass(frozen=True)
class Threshold:
    feature: str
    comparison: str
    boundary: object

    def matches(self, features):
        return _COMPARISONS[self.comparison](features[self.feature], self.boundary)


@dataclass(frozen=True)
class Adjustment:
    conditions: tuple
    changes: tuple


@dataclass(frozen=True)
class ScoringPolicy:
    name: str
    description: str
    factors: tuple
    adjustments: tuple
    reduction: tuple
    start_factor: str = ""


def _resolve(value, features):
    return value(features) if callable(value) else value


def memory_weight(coefficient):
    if coefficient == 1.0:
        return lambda features: 1.0 + features["memory_similarity_score"]
    return lambda features: 1.0 + coefficient * features["memory_similarity_score"]


def scaled_feature(feature, coefficient):
    return lambda features: coefficient * features[feature]


def decay(rate, multiplier=None):
    def evaluate(features):
        value = np.exp(-rate * features["recency_days"])
        return value if multiplier is None else value * multiplier
    return evaluate


def first_matching(cases, otherwise):
    def evaluate(features):
        for conditions, value in cases:
            if all(condition.matches(features) for condition in conditions):
                return _resolve(value, features)
        return _resolve(otherwise, features)
    return evaluate


class DomainScorer:
    def __init__(self, policy):
        self.policy = policy

    def score(self, values):
        features = {key: values.get(key, default) for key, default in _FEATURE_DEFAULTS}
        factors = {key: _resolve(value, features) for key, value in self.policy.factors}
        for adjustment in self.policy.adjustments:
            if all(condition.matches(features) for condition in adjustment.conditions):
                for name, operation, value in adjustment.changes:
                    value = _resolve(value, features)
                    factors[name] = factors[name] * value if operation == "*" else value
        score = factors[self.policy.start_factor] if self.policy.start_factor else features["edge_weight"]
        for operation, name in self.policy.reduction:
            score = score * factors[name] if operation == "*" else score + factors[name]
        return score
