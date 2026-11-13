"""Synthetic, credential-free end-to-end exercise. Its metrics are not results."""

import csv
from pathlib import Path
import re
import threading


def write_synthetic_dataset(directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    name = "instructrec-yelp"
    rows = [(u, (u * 3 + j) % 24, j + 1) for u in range(6) for j in range(6)]
    with (directory / f"{name}.inter").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["user_id", "item_id", "timestamp"])
        writer.writerows(rows)
    with (directory / f"{name}.meta").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["item_id", "title", "description"])
        writer.writerows((i, f"Synthetic Venue {i}",
            f"categories: Restaurants, {'Italian' if i % 2 else 'Indian'} | stars: 4.0 | city: Example City | attributes: {{'RestaurantsPriceRange2': '2'}}") for i in range(24))
    with (directory / f"{name}.instruction").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["user_id", "instruction"])
        writer.writerows((u, "Recommend a casual restaurant in Example City.") for u in range(6))
    return directory


class OfflineClient:
    """Derives rankings only from the candidate lines it receives, never from labels."""

    model = "offline-deterministic-smoke"
    api_endpoint = "offline://no-network"

    def __init__(self):
        self.total_requests = 0
        self.total_input_tokens = self.total_output_tokens = 0
        self.calls = []
        self._lock = threading.Lock()

    def generate_json(self, messages, properties, **kwargs):
        prompt = "\n".join(m.get("content", "") for m in messages)
        with self._lock:
            self.total_requests += 1
            self.calls.append({"properties": list(properties), "prompt": prompt})
        if "ranking" in properties or "scores" in properties:
            ids = list(dict.fromkeys(int(x) for x in re.findall(r"• Item (\d+)(?:\s*\([^\n]*?\))?:", prompt)))
            key = "ranking" if "ranking" in properties else "scores"
            return {key: [{"item_id": i, "score": 1 / (n + 1),
                           "rationale": "Synthetic client; candidate order only"}
                          for n, i in enumerate(ids)]}
        if "facets" in properties:
            return {"facets": [{"facet": "Casual restaurants", "confidence": 0.8,
                                 "supporting_neighbors": ["Item-0", "Item-1"]}], "support_edges": []}
        if "user_memory" in properties:
            return {"user_memory": "Prefers casual dining in Example City.",
                    "item_memory": "Synthetic restaurant feedback.", "neighbor_updates": []}
        if "incremental_update" in properties:
            return {"incremental_update": {"new_preferences": [], "reinforced": [], "weakened": []},
                    "reasoning": "Synthetic no-op update"}
        return {k: self._empty(schema) for k, schema in properties.items()}

    @classmethod
    def _empty(cls, schema):
        if "enum" in schema:
            return schema["enum"][0]
        kind = schema.get("type")
        if kind == "object":
            return {k: cls._empty(v) for k, v in schema.get("properties", {}).items()}
        return {"array": [], "string": "", "integer": 0, "number": 0.0,
                "boolean": False, "null": None}.get(kind)

    def generate(self, messages, **kwargs):
        with self._lock:
            self.total_requests += 1
        return "Synthetic offline response"


def run_smoke(output_root):
    from copy import deepcopy
    from tempfile import TemporaryDirectory
    from sager.config import DEFAULTS
    from sager.pipeline import prepare_inputs, execute
    from sager.runtime.workspace import write_json

    config = deepcopy(DEFAULTS)
    config["llm"]["model"] = OfflineClient.model
    config["train"].update(parallel_workers=1, warmup_parallel_workers=1)
    config["eval"]["n_eval_users"] = 6
    with TemporaryDirectory(prefix="sager-smoke-") as temp:
        config["dataset"]["data_dir"] = str(write_synthetic_dataset(temp))
        dataset, workspace = prepare_inputs(config, output_root)
        import shutil
        saved = workspace.root / "inputs" / "synthetic"
        shutil.copytree(temp, saved)
        write_json(workspace.root / "SMOKE_ONLY.json", {
            "synthetic_inputs": True, "real_llm": False, "benchmark_result": False,
            "retained_inputs": "inputs/synthetic"})
        client = OfflineClient()
        metrics = execute(config, dataset, workspace, client=client)
        print("OFFLINE SMOKE ONLY — synthetic data and responses; not benchmark results")
        return workspace, metrics
