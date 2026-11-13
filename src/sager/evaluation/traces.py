"""Prediction evidence and run-scoped JSON traces."""

import json
from pathlib import Path
import threading
import time


class TraceRecorder:
    def __init__(self):
        self.directory = None
        self.cases = {}
        self._lock = threading.Lock()

    def reset(self):
        self.cases = {}

    def append(self, user_id: int, record: dict) -> None:
        if not self.directory:
            return
        try:
            record['timestamp'] = time.time()
            trace_file = Path(self.directory) / f"user_{user_id}.jsonl"
            with open(trace_file, 'a', encoding='utf-8') as stream:
                stream.write(json.dumps(record, ensure_ascii=False, default=str) + '\n')
        except Exception:
            pass

    def record(self, user_id, ground_truth, candidates, ranked_items, details):
        details = details if isinstance(details, dict) else {}
        case = {
            "user_id": int(user_id),
            "ground_truth": int(ground_truth),
            "candidates": [int(iid) for iid in candidates],
            "ranked_items": [int(iid) for iid in ranked_items],
            "target_present": ground_truth in ranked_items,
            "gt_rank": ranked_items.index(ground_truth) if ground_truth in ranked_items else len(ranked_items),
            "facets": details.get("facets", []),
            "scores": details.get("scores", []),
            "injected_user_profile": details.get("injected_user_profile", ""),
        }
        with self._lock:
            if user_id in self.cases:
                raise ValueError(f"Duplicate formal prediction for user {user_id}")
            self.cases[user_id] = case

    def save(self, output_dir, users, metrics, sample_count):
        if set(self.cases) != set(users):
            raise RuntimeError("Formal predictions do not cover the requested cohort")
        if sample_count != len(users):
            raise RuntimeError("Native metric calculation dropped users; the run is incomplete")
        output = output_dir / "eval_traces.json"
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x", encoding="utf-8") as stream:
            json.dump({"summary": {"n_total": len(users), **metrics},
                       "cases": [self.cases[uid] for uid in users]},
                      stream, ensure_ascii=False, indent=2, default=str)
