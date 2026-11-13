"""Serial and concurrent execution of completed recommendation evaluations."""

from concurrent.futures import ThreadPoolExecutor, as_completed
import logging
import threading
from typing import Dict, List

from .feedback import generate_feedback

logger = logging.getLogger('EvaluationRunner')


class EvaluationExecutor:
    def __init__(self, agent, dataset, *, candidate_builder, traces, metrics, skill_learner):
        self.agent = agent
        self.dataset = dataset
        self.build_candidates = candidate_builder
        self.traces = traces
        self.metrics = metrics
        self.skill_learner = skill_learner
        self.interaction_count = 0

    def serial(
        self,
        test_data: List[Dict],
        eval_feedback: str,
        seed: int
    ) -> Dict[str, float]:
        """Evaluate users sequentially and update shared memory after each ranking."""
        all_recommendations = []
        all_ground_truths = []

        for i, sample in enumerate(test_data):
            user_id = sample['user_id']
            ground_truth = sample['ground_truth']
            n_eval_candidates = sample.get('n_eval_candidates', 10)

            candidates = sample.get('candidates', None)
            if candidates is None:
                candidates = self.build_candidates(user_id, ground_truth, n_eval_candidates)
            if candidates is None:
                continue

            try:


                ranked_items, details = self.agent.rank(
                    user_id=user_id,
                    candidates=candidates,
                    instruction=sample.get('instruction', None),
                    return_details=True,
                )

                self.traces.record(user_id, ground_truth, candidates, ranked_items, details)
                all_recommendations.append(ranked_items)
                all_ground_truths.append(ground_truth)
                try:
                    self.metrics.facet_counts.append(
                        len(
                            details.get('facets', []) if isinstance(details, dict) else [],
                        ),
                    )
                except Exception:
                    pass

                if eval_feedback != 'none':
                    feedback = generate_feedback(
                        user_id=user_id,
                        target_item=ground_truth,
                        ranked_items=ranked_items,
                        mode=eval_feedback
                    )
                    if feedback:
                        cb = None
                        if self.skill_learner.enable_strategy_sync:
                            cb = lambda uid, data: self.skill_learner.refine_user_skill(uid, data, candidates, ranked_items)

                        self.agent.observe_feedback(
                            user_id=user_id,
                            feedback=feedback,
                            recent_facets=details.get('facets', []) if isinstance(details, dict) else [],
                            pruned_subgraph=details.get('pruned_subgraph', None) if isinstance(details, dict) else None,
                            strategy_update_callback=cb
                        )

                self.interaction_count += 1

                if (i + 1) % 10 == 0:
                    logger.info(f"Processed {i + 1}/{len(test_data)} interactions")

            except Exception as e:
                current_memory = None
                try:
                    current_memory = self.agent.storage.get_user_memory(user_id)
                except Exception:
                    pass
                self.traces.append(user_id, {
                    'stage': 'evaluation_error', 'user_id': user_id,
                    'error_type': type(e).__name__,
                    'prediction': self.traces.cases.get(user_id),
                    'user_memory_after_failure': current_memory,
                })
                logger.warning(f"Failed to evaluate user {user_id}: {type(e).__name__}")
                raise

        return self.metrics.compute(all_recommendations, all_ground_truths)

    def parallel(
        self,
        test_data: List[Dict],
        eval_feedback: str,
        parallel_workers: int,
        seed: int
    ) -> Dict[str, float]:
        """Evaluate users concurrently while preserving cohort output order."""

        all_recommendations = [None] * len(test_data)
        all_ground_truths = [None] * len(test_data)
        completed_count = [0]
        lock = threading.Lock()

        def eval_single(idx: int, sample: Dict):
            """Rank one user and update shared memory after prediction."""

            import threading
            import random
            import numpy as np
            thread_seed = hash(threading.current_thread().ident) % (2**32)
            np.random.seed(thread_seed)
            random.seed(thread_seed)

            user_id = sample['user_id']
            ground_truth = sample['ground_truth']
            n_eval_candidates = sample.get('n_eval_candidates', 10)

            candidates = sample.get('candidates', None)
            if candidates is None:
                candidates = self.build_candidates(user_id, ground_truth, n_eval_candidates)
            if candidates is None:
                return idx, None, ground_truth, "Not enough negative samples"

            try:


                ranked_items, details = self.agent.rank(
                    user_id=user_id,
                    candidates=candidates,
                    instruction=sample.get('instruction', None),
                    return_details=True,
                )

                self.traces.record(user_id, ground_truth, candidates, ranked_items, details)

                if self.traces.directory:
                    self.traces.append(user_id, {
                        'stage': 'rerank',
                        'user_id': user_id,
                        'instruction': sample.get('instruction', None),
                        'candidates': candidates,
                        'ground_truth': ground_truth,
                        'ranked_items': ranked_items,
                        'rank_of_gt': ranked_items.index(ground_truth) + 1 if ground_truth in ranked_items else -1,
                        'hit_at_1': ranked_items[0] == ground_truth if ranked_items else False,
                        'facets': details.get('facets', []) if isinstance(details, dict) else [],
                        'scores': details.get('scores', []) if isinstance(details, dict) else [],
                        'user_memory': self.agent.storage.render_user_summary(user_id) or '',
                                                'injected_user_profile': details.get('injected_user_profile', '') if isinstance(details, dict) else '',
                    })

                if eval_feedback != 'none':
                    feedback = generate_feedback(
                        user_id=user_id,
                        target_item=ground_truth,
                        ranked_items=ranked_items,
                        mode=eval_feedback
                    )
                    if feedback:
                        cb = None
                        if self.skill_learner.enable_strategy_sync:
                            cb = lambda uid, data: self.skill_learner.refine_user_skill(uid, data, candidates, ranked_items)

                        write_result = self.agent.observe_feedback(
                            user_id=user_id,
                            feedback=feedback,
                            recent_facets=details.get('facets', []) if isinstance(details, dict) else [],
                            pruned_subgraph=details.get('pruned_subgraph', None) if isinstance(details, dict) else None,
                            strategy_update_callback=cb
                        )

                        if self.traces.directory:
                            self.traces.append(user_id, {
                                'stage': 'write',
                                'user_id': user_id,
                                'feedback': feedback,
                                'new_user_memory': write_result.get('user_memory', '') if isinstance(write_result, dict) else '',
                                'new_item_memory': write_result.get('item_memory', '') if isinstance(write_result, dict) else '',
                                'stats': write_result.get('stats', {}) if isinstance(write_result, dict) else {},
                            })

                facets_count = 0
                try:
                    facets_count = len(details.get('facets', []) if isinstance(details, dict) else [])
                except Exception:
                    facets_count = 0
                return idx, ranked_items, ground_truth, facets_count, None

            except Exception as e:
                return idx, None, ground_truth, 0, type(e).__name__

        try:
            from tqdm import tqdm
            _use_tqdm = True
        except ImportError:
            _use_tqdm = False

        with ThreadPoolExecutor(max_workers=parallel_workers) as executor:
            futures = {
                executor.submit(eval_single, idx, sample): idx
                for idx, sample in enumerate(test_data)
            }

            if _use_tqdm:
                pbar = tqdm(as_completed(futures), total=len(futures), desc="Evaluating")
                future_iter = pbar
            else:
                future_iter = as_completed(futures)

            for future in future_iter:
                idx, ranked_items, ground_truth, facets_count, error = future.result()

                if error:
                    logger.warning(f"Failed to evaluate sample {idx}: {error}")
                    continue

                all_recommendations[idx] = ranked_items
                all_ground_truths[idx] = ground_truth

                with lock:
                    completed_count[0] += 1
                    self.interaction_count += 1
                    cnt = completed_count[0]
                    self.metrics.facet_counts.append(facets_count)

                if not _use_tqdm and cnt % 10 == 0:
                    logger.info(f"Processed {cnt}/{len(test_data)} interactions")

            if _use_tqdm:
                pbar.close()

        valid_pairs = [
            (rec, gt)
            for rec, gt in zip(all_recommendations, all_ground_truths)
            if rec is not None
        ]
        if not valid_pairs:
            return {}
        valid_recs, valid_gts = zip(*valid_pairs)

        return self.metrics.compute(list(valid_recs), list(valid_gts))
