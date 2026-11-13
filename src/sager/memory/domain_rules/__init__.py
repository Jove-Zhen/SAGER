"""Ordered domain policies for collaborative-neighbor scoring."""

from .scoring import (
    Adjustment, DomainScorer, ScoringPolicy, Threshold,
    decay, first_matching, memory_weight, scaled_feature,
)


POLICIES = {
    "books": ScoringPolicy(
        "books",
        "Books: Content-driven (2.5×), mild recency decay (e^-0.004), CF threshold > 3",
        (("content", 1.0), ("collaboration", 1.0), ("recency", 1.0)),
        (
            Adjustment((Threshold("metadata_overlap_score", ">", 0.6),),
                       (("content", "=", 2.5),)),
            Adjustment((Threshold("co_interaction_count", ">", 3),),
                       (("collaboration", "=", 1.8),)),
            Adjustment((Threshold("co_interaction_count", ">", 3),
                        Threshold("memory_similarity_score", ">", 0.5)),
                       (("collaboration", "*", 1.5),)),
            Adjustment((Threshold("recency_days", ">", 180),),
                       (("recency", "=", decay(0.004)),)),
            Adjustment((), (("memory", "=", first_matching(
                (((Threshold("neighbor_type", "==", "item"),), memory_weight(1.2)),),
                memory_weight(0.8))),)),
        ),
        (("*", "content"), ("*", "collaboration"), ("*", "recency"), ("*", "memory")),
    ),
    "goodreads": ScoringPolicy(
        "goodreads",
        "GoodReads: Social (2.0×) + Series (3.0×), minimal decay (e^-0.002), CF threshold > 10",
        (("edge", lambda features: features["edge_weight"]), ("social", 1.0),
         ("memory", memory_weight(1.0)), ("series", 1.0), ("recency", 1.0)),
        (
            Adjustment((Threshold("co_interaction_count", ">", 10),),
                       (("social", "=", 2.0), ("memory", "=", memory_weight(1.5)))),
            Adjustment((Threshold("metadata_overlap_score", ">", 0.8),),
                       (("series", "=", 3.0),)),
            Adjustment((Threshold("co_interaction_count", ">", 15),),
                       (("edge", "*", 0.7), ("social", "*", 1.5))),
            Adjustment((Threshold("recency_days", ">", 365),),
                       (("recency", "=", decay(0.002)),)),
        ),
        (("*", "social"), ("*", "series"), ("*", "memory"), ("*", "recency")),
        start_factor="edge",
    ),
    "movietv": ScoringPolicy(
        "movietv",
        "MovieTV: Recency-heavy (e^-0.018), metadata compensation (2.8×), CF threshold >= 3",
        (("recency", first_matching(
            (((Threshold("recency_days", "<=", 60),), 1.0),
             ((Threshold("recency_days", "<=", 180),), decay(0.018))), decay(0.025))),
         ("metadata", 1.0), ("collaboration", 1.0), ("penalty", 1.0)),
        (
            Adjustment((Threshold("co_interaction_count", "<", 3),),
                       (("metadata", "=", scaled_feature("metadata_overlap_score", 2.8)),)),
            Adjustment((), (("memory", "=", memory_weight(1.5)),)),
            Adjustment((Threshold("co_interaction_count", ">=", 3),),
                       (("collaboration", "=", 2.5), ("memory", "=", memory_weight(1.8)))),
            Adjustment((Threshold("metadata_overlap_score", ">", 0.6),),
                       (("memory", "*", 1.5),)),
            Adjustment((Threshold("recency_days", ">", 365),),
                       (("penalty", "=", 0.3),)),
        ),
        (("*", "collaboration"), ("*", "recency"), ("*", "penalty"),
         ("+", "metadata"), ("*", "memory")),
    ),
    "yelp": ScoringPolicy(
        "yelp",
        "Yelp: Categorical dominant (3.5×), very strong decay (e^-0.028), CF threshold >= 2",
        (("category", 1.0), ("recency", first_matching(
            (((Threshold("recency_days", "<=", 90),), 1.0),
             ((Threshold("recency_days", "<=", 180),), decay(0.028))), decay(0.028, 0.5))),
         ("memory", memory_weight(1.0)), ("collaboration", 0.5), ("filter", 1.0)),
        (
            Adjustment((Threshold("metadata_overlap_score", ">", 0.7),),
                       (("category", "=", 3.5),)),
            Adjustment((Threshold("metadata_overlap_score", ">", 0.85),),
                       (("category", "=", 4.5),)),
            Adjustment((Threshold("metadata_overlap_score", ">", 0.7),),
                       (("memory", "=", memory_weight(2.2)),)),
            Adjustment((Threshold("co_interaction_count", ">=", 2),),
                       (("collaboration", "=", 2.0),)),
            Adjustment((Threshold("metadata_overlap_score", "<", 0.4),),
                       (("filter", "=", 0.2),)),
        ),
        (("*", "collaboration"), ("*", "category"), ("*", "memory"),
         ("*", "recency"), ("*", "filter")),
    ),
}


def get_domain_scorer(dataset_name):
    name = dataset_name.lower().removeprefix("instructrec-")
    if name not in POLICIES:
        raise ValueError(f"Unknown pruning domain: {dataset_name}")
    return DomainScorer(POLICIES[name])
