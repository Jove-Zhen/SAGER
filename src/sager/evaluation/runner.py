"""Assemble statistical initialization, warmup and formal evaluation phases."""

import logging
import os
from pathlib import Path
import random
from typing import Any, Dict, Optional

from .candidates import CandidateSampler, ensure_candidate_capacity
from .cohort import EvaluationCohort
from .execution import EvaluationExecutor
from .metrics import RankingMetrics
from .traces import TraceRecorder
from .warmup import WarmupCoordinator

logger = logging.getLogger('EvaluationRunner')


class EvaluationRunner:
    def __init__(self, agent, dataset, evolution_config: Dict[str, Any] = None):
        self.agent = agent
        self.dataset = dataset
        self.evolution_config = evolution_config or {}
        if self.evolution_config.get("enabled", False):
            raise ValueError("Global test-driven evolution is unsupported; use warmup IncrementalCoT only")
        self.config = {'evolution': self.evolution_config}
        item_meta_parser = None
        try:
            from sager.skills.meta_parsers import get_meta_parser
            dataset_name = (getattr(self.dataset, 'dataset_name', '')
                            or getattr(self.dataset, 'name', '') or '')
            item_meta_parser = get_meta_parser(dataset_name)
            if item_meta_parser is not None:
                logger.info(f"  📚 Books/GoodReads meta parser initialized: {type(item_meta_parser).__name__}")
        except Exception:
            pass

        self.cohort = EvaluationCohort(dataset)
        self.candidates = CandidateSampler(dataset)
        self.traces = TraceRecorder()
        self.metrics = RankingMetrics()
        self.warmup = WarmupCoordinator(
            agent, dataset,
            enable_strategy_sync=self.evolution_config.get('user_strategy_sync', {}).get('enabled', False),
            item_meta_parser=item_meta_parser,
        )
        self.executor = EvaluationExecutor(
            agent, dataset, candidate_builder=self.candidates.build,
            traces=self.traces, metrics=self.metrics, skill_learner=self.warmup,
        )

    def run(self, split: str = "test", eval_feedback: str = "gt",
                    max_interactions: Optional[int] = None, n_eval_users: Optional[int] = None,
                    n_eval_candidates: int = 10, seed: int = 42, parallel_workers: int = 1,
                    warmup_config: Optional[Dict] = None,
                    warmup_parallel_workers: Optional[int] = None) -> Dict[str, float]:
        """Initialize skills, learn from warmup, and evaluate the same user cohort."""
        if self.evolution_config.get('enabled', False):
            raise ValueError("Global test-driven evolution is unsupported; use warmup CoT")
        self.cohort.config = self.config
        self.candidates.configure(self.config, output_dir=getattr(self, 'run_dir', None),
                                  trace_dir=self.traces.directory)
        cohort = self.cohort.prepare(split, n_eval_users, seed, max_interactions)
        ensure_candidate_capacity(self.dataset, cohort, n_eval_candidates, split)
        warmup = warmup_config or {}
        if warmup.get('enabled', False):
            ensure_candidate_capacity(self.dataset, cohort, n_eval_candidates, 'valid')
        run_dir = self.candidates.output_directory()
        if (run_dir / 'eval_traces.json').exists():
            raise FileExistsError("Evaluation output already exists; start a new run directory")
        self.traces.reset()
        self.metrics.sample_count = None
        random.seed(seed)
        self.traces.directory = os.getenv('SAGER_TRACE_DIR') or str(run_dir / 'traces')
        Path(self.traces.directory).mkdir(parents=True, exist_ok=True)

        if os.getenv('SAGER_STAT_SKILL', '0') == '1':
            from sager.skills.bootstrap import HistorySkillInitializer
            from sager.skills.meta_parsers import get_meta_parser
            dataset_name = (getattr(self.dataset, 'dataset_name', '')
                            or getattr(self.dataset, 'name', '') or '')
            builder = HistorySkillInitializer(self.dataset, item_meta_parser=get_meta_parser(dataset_name))
            builder.initialize_cohort(cohort, skill_manager=self.agent.skills.personal_skills)
            self.agent.refresh_skills()

        if warmup.get('enabled', False):
            previous_sync = self.warmup.enable_strategy_sync
            if os.getenv('SAGER_SYNC_DURING_WARMUP', '1') != '1':
                self.warmup.enable_strategy_sync = False
            workers = warmup_parallel_workers or parallel_workers
            try:
                self.warmup.run(cohort, split, warmup.get('rounds', 1), n_eval_candidates,
                                 seed, workers)
            finally:
                self.warmup.enable_strategy_sync = previous_sync
            if os.getenv('SAGER_SKILL_RERANKER', '0') == '1':
                self.warmup.prepare_memory_profiles(cohort, workers)

        samples = self.cohort.samples(split, max_interactions, n_eval_users, n_eval_candidates, seed)
        evaluation = self.config.get('eval', {})
        if (evaluation.get('fixed_candidates') or evaluation.get('fixed_candidates_file')
                or evaluation.get('fixed_candidates_enabled', False)
                or os.getenv('SAGER_FIXED_CANDIDATES')):
            samples = self.candidates.fixed(samples, n_eval_candidates, seed)
        previous_sync = self.warmup.enable_strategy_sync
        self.warmup.enable_strategy_sync = False
        try:
            if parallel_workers > 1:
                metrics = self.executor.parallel(samples, eval_feedback, parallel_workers, seed)
            else:
                metrics = self.executor.serial(samples, eval_feedback, seed)
        finally:
            self.warmup.enable_strategy_sync = previous_sync
        self.traces.save(run_dir, list(self.cohort.active[1]), metrics, self.metrics.sample_count)
        return metrics

    def get_stats(self) -> Dict[str, Any]:
        return {'interaction_count': self.executor.interaction_count}
