"""Warmup feedback, personal policy refinement and memory-profile preparation."""

from concurrent.futures import ThreadPoolExecutor, as_completed
import logging
import os
import random
import threading
from typing import Dict, List

from sager.skills.updates import merge_incremental_preferences

logger = logging.getLogger('EvaluationRunner')


class WarmupCoordinator:
    def __init__(self, agent, dataset, *, enable_strategy_sync=False, item_meta_parser=None):
        self.agent = agent
        self.dataset = dataset
        self.enable_strategy_sync = enable_strategy_sync
        if item_meta_parser is not None:
            self._item_meta_parser = item_meta_parser

    def refine_user_skill(self, user_id: int, interaction_data: Dict,
                           candidates: List[int] = None, ranked_items: List[int] = None):
        """Refine a personal policy from completed interaction feedback."""
        if not self.enable_strategy_sync:
            return
        positive_id = interaction_data.get('item_id')
        if not positive_id or not candidates:
            logger.warning("User %s skill update skipped: missing item or candidates", user_id)
            return

        def item_info(item_id):
            metadata = (getattr(self.dataset, 'item_metadata', {}) or {}).get(item_id, {})
            categories = metadata.get('categories', metadata.get('tags', []))
            if not categories and hasattr(self, '_item_meta_parser'):
                categories = self._item_meta_parser.parse(item_id, metadata).get('genres', [])
            return {'item_id': item_id, 'title': metadata.get('title', f'Item {item_id}'),
                    'description': metadata.get('description', ''), 'categories': categories}

        positive_item = item_info(positive_id)
        ordered = list(reversed(ranked_items)) if ranked_items else candidates
        candidate_items = [item_info(item_id) for item_id in ordered]
        storage = self.agent.storage
        user_memory = storage.get_user_memory(user_id) or ''
        user_history = self.dataset.get_user_train_items(user_id)
        skill_manager = self.agent.skills.personal_skills
        current = skill_manager.read(user_id, create_if_missing=False) or ''
        memories = {}
        positive_memory = storage.get_item_memory(positive_id)
        if positive_memory:
            memories[positive_id] = positive_memory
        for item_id in candidates:
            memory = storage.get_item_memory(item_id)
            if memory:
                memories[item_id] = memory
        try:
            response = self.agent.reasoner.propose_preference_delta(
                user_id=user_id,
                positive_item=positive_item,
                candidate_items=candidate_items,
                user_memory=user_memory,
                user_history=user_history,
                current_user_strategy=current,
                item_memories=memories,
            )
            if not response or 'incremental_update' not in response:
                logger.warning("User %s skill update returned no differential feedback", user_id)
                return
            updated = merge_incremental_preferences(current, response['incremental_update'])
            if skill_manager.save(user_id, updated):
                self.agent.refresh_skills()
            else:
                raise RuntimeError("User skill update was not saved")
        except Exception:
            logger.exception("User %s differential skill update failed", user_id)
            raise

    def prepare_memory_profiles(self, user_ids: List[int], parallel_workers: int = 1):
        """Recompute per-user memory profiles between warmup and formal evaluation."""
        reasoner = getattr(self.agent, 'reasoner', None)
        if not hasattr(reasoner, 'extract_memory_profile'):
            return
        reasoner.memory_profile_cache = {}
        computed = 0
        empty = 0

        def compute_one(user_id):
            try:
                memory = self.agent.storage.render_user_summary(user_id)
                if not memory or not memory.strip():
                    return False
                return bool(reasoner.extract_memory_profile(user_id, user_memory=memory))
            except Exception as exc:
                logger.warning('Profile extraction failed for user %s: %s',
                               user_id, type(exc).__name__)
                raise

        if parallel_workers > 1:
            with ThreadPoolExecutor(max_workers=min(parallel_workers, 4)) as executor:
                futures = [executor.submit(compute_one, user_id) for user_id in user_ids]
                for future in as_completed(futures):
                    if future.result():
                        computed += 1
                    else:
                        empty += 1
        else:
            for user_id in user_ids:
                if compute_one(user_id):
                    computed += 1
                else:
                    empty += 1
        logger.info('Memory profile preparation: %s computed, %s empty/skipped', computed, empty)

    def run(
        self,
        eval_user_ids: List[int],
        split: str,
        warmup_rounds: int,
        n_eval_candidates: int,
        seed: int,
        parallel_workers: int = 1
    ):
        """Learn from earlier held-out interactions before the final test target."""
        import random as _random
        _random.seed(seed)

        if parallel_workers > 1:
            logger.info(f"🚀 Parallel warmup: {parallel_workers} workers, {len(eval_user_ids)} users")

        for warmup_round in range(warmup_rounds):

            target_offset = warmup_rounds - warmup_round
            n_updates = 0
            lock = threading.Lock()

            def warmup_single(user_id: int):
                """Rank one earlier interaction and learn from its feedback."""

                all_interactions = self.dataset.get_user_history(user_id, split)
                if len(all_interactions) <= target_offset:
                    return False

                target_idx = -(target_offset + 1)
                target_item = all_interactions[target_idx]

                if target_item is None:
                    return False

                user_history_list = self.dataset.get_user_train_items(user_id)
                if user_history_list is None:
                    user_history_list = []

                all_items = set(range(getattr(self.dataset, 'n_items', 0)))

                user_positives = set(user_history_list + [target_item])

                negative_pool = list(all_items - user_positives)

                if len(negative_pool) < n_eval_candidates - 1:
                    negative_items = negative_pool
                else:
                    negative_items = random.sample(negative_pool, n_eval_candidates - 1)

                candidates = [target_item] + negative_items
                random.shuffle(candidates)

                instruction = None
                if hasattr(self.dataset, 'instructions') and self.dataset.instructions:
                    inst_data = self.dataset.instructions.get(user_id)
                    if inst_data:
                        if isinstance(inst_data, dict):
                            instruction = inst_data.get('instruction') or inst_data.get('persona')
                        elif isinstance(inst_data, str):
                            instruction = inst_data

                try:


                    ranked_items, details = self.agent.rank(
                        user_id=user_id,
                        candidates=candidates,
                        instruction=instruction,
                    )

                    if target_item not in ranked_items:
                        return False

                    target_pos = ranked_items.index(target_item)

                    if target_pos < 10:
                        feedback = {
                            'action': 'CLICK',
                            'item_id': target_item,
                            'position': target_pos
                        }
                        cb = None
                        if self.enable_strategy_sync:
                            cb = lambda uid, data: self.refine_user_skill(uid, data, candidates, ranked_items)

                        self.agent.observe_feedback(
                            user_id=user_id,
                            feedback=feedback,
                            recent_facets=details.get('facets', []),
                            pruned_subgraph=details.get('pruned_subgraph', None),
                            strategy_update_callback=cb
                        )
                        return True
                    return False

                except Exception as e:
                    current_memory = None
                    try:
                        current_memory = self.agent.storage.get_user_memory(user_id)
                    except Exception:
                        pass
                    from .traces import TraceRecorder
                    trace = TraceRecorder()
                    trace.directory = os.getenv('SAGER_TRACE_DIR')
                    trace.append(user_id, {
                        'stage': 'warmup_error', 'user_id': user_id,
                        'error_type': type(e).__name__, 'target_item': target_item,
                        'ranked_items': locals().get('ranked_items'),
                        'user_memory_after_failure': current_memory,
                    })
                    logger.warning('Warmup failed for user %s: %s', user_id, type(e).__name__)
                    raise

            if parallel_workers > 1:
                futures = {}
                with ThreadPoolExecutor(max_workers=parallel_workers) as executor:
                    for user_id in eval_user_ids:
                        futures[executor.submit(warmup_single, user_id)] = user_id

                    from tqdm import tqdm
                    for future in tqdm(as_completed(futures), total=len(futures), desc=f"Warmup Round {warmup_round+1}/{warmup_rounds}"):
                        if future.result():
                            with lock:
                                n_updates += 1
            else:
                try:
                    from tqdm import tqdm
                    iter_users = tqdm(eval_user_ids, desc=f"Warmup Round {warmup_round+1}/{warmup_rounds}")
                except ImportError:
                    iter_users = eval_user_ids

                for user_id in iter_users:
                    if warmup_single(user_id):
                        n_updates += 1

            logger.info(
                f'✓ Warmup Round {warmup_round + 1}/{warmup_rounds}: {n_updates}/{len(eval_user_ids)} users updated memories',
            )

        logger.info(f"{'='*60}")
        logger.info(f"🔥 Warmup Training Complete!")
        logger.info(f"{'='*60}")
