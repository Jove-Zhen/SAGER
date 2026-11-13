"""Render neighborhood evidence and apply a stable greedy context budget."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ContextInputs:
    user_id: int
    neighbors: list
    candidates: object
    user_memory: str


@dataclass(frozen=True)
class NeighborSnippet:
    text: str
    tokens: int
    score: float


@dataclass(frozen=True)
class PackingBudget:
    total: int
    candidates: int
    memory: int
    output: int = 600

    @property
    def available(self):
        return self.total - self.candidates - self.memory - self.output


def estimate_tokens(text):
    return len(text) // 4


def _render_item(neighbor, dataset):
    identifier, score = neighbor["id"], neighbor["score"]
    if not dataset.item_metadata or identifier not in dataset.item_metadata:
        return f"[Item-{identifier}] (score={score:.3f})"
    metadata = dataset.item_metadata[identifier]
    title = metadata.get("title", f"Item-{identifier}")
    description = metadata.get("description", "")
    title = title[:80] if len(title) > 80 else title
    description = description[:120] if len(description) > 120 else description
    text = f"[Item-{identifier}] {title}"
    if description:
        text += f" | {description}"
    return text + f" (score={score:.3f})"


def _render_user(neighbor, dataset):
    identifier, score = neighbor["id"], neighbor["score"]
    text = f"[User-{identifier}] (overlap_score={score:.3f})"
    if not hasattr(dataset, "train_data") or identifier not in dataset.train_data:
        return text
    history = dataset.train_data[identifier]
    recent = history[-3:] if len(history) >= 3 else history
    if recent and dataset.item_metadata:
        titles = []
        for item_id in recent:
            if item_id in dataset.item_metadata:
                title = dataset.item_metadata[item_id].get("title", f"Item-{item_id}")
                titles.append(title[:40])
        if titles:
            text += f" - Recent: {', '.join(titles)}"
    return text


def render_neighbor(neighbor, dataset, max_len=200):
    render = _render_item if neighbor["type"] == "item" else _render_user
    return render(neighbor, dataset)[:max_len]


def ordered_snippets(neighbors, dataset):
    snippets = []
    for neighbor in neighbors:
        text = render_neighbor(neighbor, dataset)
        snippets.append(NeighborSnippet(text, estimate_tokens(text), neighbor["score"]))
    return sorted(snippets, key=lambda snippet: snippet.score, reverse=True)


def select_snippets(snippets, budget):
    selected, used = [], 0
    for snippet in snippets:
        if used + snippet.tokens <= budget.available:
            selected.append(snippet.text)
            used += snippet.tokens
        else:
            break
    return selected


def render_neighbors(selected):
    if not selected:
        return "**Collaborative Neighbors:** (none available)"
    return "**Collaborative Neighbors:**\n" + "\n".join(
        f"{index + 1}. {text}" for index, text in enumerate(selected)
    )


def render_candidates(candidates, dataset):
    if not candidates:
        return ""
    items = []
    for identifier in candidates[:10]:
        if dataset.item_metadata and identifier in dataset.item_metadata:
            title = dataset.item_metadata[identifier].get("title", f"Item-{identifier}")
            items.append(f"[{identifier}] {title[:60]}")
        else:
            items.append(f"[{identifier}]")
    return "**Candidates to Rank:**\n" + "\n".join(
        f"{index + 1}. {text}" for index, text in enumerate(items)
    )


def assemble_context(selected, candidates, dataset, user_memory):
    neighbors_text = render_neighbors(selected)
    candidates_text = render_candidates(candidates, dataset)
    memory_text = f"**User Memory Summary:**\n{user_memory[:200]}" if user_memory else ""
    parts = []
    if memory_text:
        parts.append(memory_text)
    parts.append(neighbors_text)
    if candidates_text:
        parts.append(candidates_text)
    text = "\n\n".join(parts)
    return {
        "context_text": text, "neighbors_text": neighbors_text,
        "candidates_text": candidates_text, "memory_text": memory_text,
        "n_neighbors": len(selected), "estimated_tokens": estimate_tokens(text),
    }


class ContextPacker:
    def __init__(self, tau=1800):
        self.tau = tau

    def pack(self, pruned_subgraph, dataset, candidates=None, user_memory_summary=""):
        neighbors = pruned_subgraph["neighbors"]
        inputs = ContextInputs(pruned_subgraph["user_id"], neighbors, candidates, user_memory_summary)
        snippets = ordered_snippets(inputs.neighbors, dataset)
        budget = PackingBudget(self.tau, 300 if inputs.candidates else 0,
                               200 if inputs.user_memory else 0)
        selected = select_snippets(snippets, budget)
        return assemble_context(selected, inputs.candidates, dataset, inputs.user_memory)
