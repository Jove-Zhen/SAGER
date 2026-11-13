"""Collect, score and mix collaborative neighborhood candidates."""

from dataclasses import dataclass

from .domain_rules import get_domain_scorer


@dataclass(frozen=True)
class NeighborCandidate:
    kind: str
    identifier: int
    edge_weight: float
    metadata_overlap: float
    co_count: int
    memory_similarity: float
    days_ago: float

    def as_dict(self):
        return {
            "type": self.kind, "id": self.identifier, "score": self.edge_weight,
            "metadata_overlap": self.metadata_overlap, "co_count": self.co_count,
            "memory_sim": self.memory_similarity, "timestamp": self.days_ago,
        }


@dataclass(frozen=True)
class ScoredNeighbor:
    score: float
    candidate: NeighborCandidate


def neighbor_features(neighbor, user_memory=None, neighbor_memory=None):
    timestamp = neighbor.get("timestamp", 0)
    return {
        "edge_weight": neighbor.get("score", 0.0),
        "neighbor_type": neighbor.get("type", "item"),
        "co_interaction_count": neighbor.get("co_count", 0),
        "recency_days": timestamp if timestamp > 0 else 0,
        "metadata_overlap_score": neighbor.get("metadata_overlap", 0.0),
        "memory_similarity_score": neighbor.get("memory_sim", 0.0)
            if user_memory and neighbor_memory else 0.0,
    }


class NeighborhoodSource:
    def collect(self, graph, user_id, dataset):
        neighborhood = graph.get_user_neighbors(user_id, max_items=100, max_users=50)
        candidates = []
        for item_id, recency in neighborhood["item_neighbors"]:
            overlap = 0.5 if dataset and hasattr(dataset, "item_metadata") else 0.0
            candidates.append(NeighborCandidate(
                "item", item_id, recency if recency else 0.5, overlap,
                0, 0.0, (1.0 - recency) * 365 if recency else 180,
            ))
        for neighbor_id, overlap in neighborhood["user_neighbors"]:
            degree = graph.get_user_degree(user_id)
            candidates.append(NeighborCandidate(
                "user", neighbor_id, overlap / degree if degree > 0 else 0.5,
                0.0, overlap, 0.0, 0,
            ))
        return candidates


class NeighborhoodMixture:
    def select(self, ranked, k, minimum_users, minimum_items):
        users = [entry for entry in ranked if entry.candidate.kind == "user"]
        items = [entry for entry in ranked if entry.candidate.kind == "item"]
        selected = [entry.candidate for entry in users[:minimum_users]]
        selected.extend(entry.candidate for entry in items[:minimum_items])
        remaining = k - len(selected)
        if remaining > 0:
            selected_ids = {(entry.kind, entry.identifier) for entry in selected}
            for entry in ranked:
                candidate = entry.candidate
                if (candidate.kind, candidate.identifier) not in selected_ids:
                    selected.append(candidate)
                    remaining -= 1
                    if remaining == 0:
                        break
        return selected[:k]


class NeighborhoodSelector:
    def __init__(self, dataset_name, k=16, dataset=None, mix_min_users=4, mix_min_items=6):
        self.dataset_name = dataset_name
        self.k = k
        self.dataset = dataset
        self.mix_min_users = mix_min_users
        self.mix_min_items = mix_min_items
        self.scorer = get_domain_scorer(dataset_name)
        self.source = NeighborhoodSource()
        self.mixture = NeighborhoodMixture()
        print(f"  NeighborhoodSelector: Using {self.scorer.policy.name} for {dataset_name}")
        print(f"  Rules: {self.scorer.policy.description}")

    def score_neighbor(self, neighbor, user_memory=None, neighbor_memory=None):
        return self.scorer.score(neighbor_features(neighbor, user_memory, neighbor_memory))

    def prune(self, user_id=None, graph=None, candidates=None,
              user_memory=None, neighbor_memories=None):
        if graph is None:
            return {"neighbors": []}
        pool = self.source.collect(graph, user_id, self.dataset)
        if not pool:
            return {"neighbors": []}
        ranked = [ScoredNeighbor(self.score_neighbor(entry.as_dict(), user_memory, None), entry)
                  for entry in pool]
        ranked.sort(key=lambda entry: entry.score, reverse=True)
        selected = self.mixture.select(ranked, self.k, self.mix_min_users, self.mix_min_items)
        return {
            "user_id": user_id, "neighbors": [entry.as_dict() for entry in selected],
            "n_items": sum(entry.kind == "item" for entry in selected),
            "n_users": sum(entry.kind == "user" for entry in selected),
        }
