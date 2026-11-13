"""Ranking metrics and optional facet-count diagnostics."""

import json
import os
from pathlib import Path
from typing import Dict, List


class RankingMetrics:
    def __init__(self):
        self.sample_count = None
        self.facet_counts = []

    def compute(
        self,
        recommendations: List[List[int]],
        ground_truths: List[int]
    ) -> Dict[str, float]:
        """Compute Hit@K and NDCG@K from ranking positions."""
        self.sample_count = len(recommendations)
        if len(recommendations) != len(ground_truths):
            raise ValueError("Rankings and targets have different lengths")
        if not recommendations:
            return {}

        import numpy as np

        positions = []
        for rec, gt in zip(recommendations, ground_truths):
            try:
                pos = rec.index(gt)
            except ValueError:
                pos = float('inf')
            positions.append(pos)

        positions = np.array(positions)
        metrics = {}

        for k in [1, 3, 5, 10]:

            metrics[f'Hit@{k}'] = float(np.mean(positions < k))

            ndcg_scores = np.where(
                positions < k,
                1.0 / np.log2(positions + 2),
                0.0
            )
            metrics[f'NDCG@{k}'] = float(np.mean(ndcg_scores))

        debug_dir = os.getenv("SAGER_DEBUG_DIR", "")
        if os.getenv("SAGER_DEBUG_PROMPTS", "") == "1" and debug_dir:
            try:
                xs = list(self.facet_counts)
                xs_sorted = sorted(xs)
                def _p(pct: float) -> float:
                    if not xs_sorted:
                        return 0.0
                    idx = int(round((len(xs_sorted) - 1) * pct))
                    return float(xs_sorted[idx])
                run_stats = {
                    "facets_count": {
                        "n": len(xs),
                        "mean": float(np.mean(xs)) if xs else 0.0,
                        "p0": _p(0.0),
                        "p50": _p(0.5),
                        "p90": _p(0.9),
                        "p100": _p(1.0)
                    }
                }
                out_path = Path(debug_dir) / "run_stats.json"
                with open(out_path, "w", encoding="utf-8") as f:
                    json.dump(run_stats, f, ensure_ascii=False, indent=2)
            except Exception:
                pass

        return metrics
