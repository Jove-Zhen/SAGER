"""Collaborative memory recommendation with personal policy skills."""
from typing import Dict, List, Tuple
import os
import time
from sager.memory.graph import UserItemGraph
from sager.memory.neighbors import NeighborhoodSelector
from sager.memory.context import ContextPacker
from sager.memory.storage import MemoryStorage
from sager.memory.temporal_memory import TemporalMemory
from sager.memory.reasoner import MemoryReasoner
from sager.memory.writer import MemoryWriter
from sager.recommendation.ranking import CandidateRanker
from sager.skills.profiles import SlimSkillCache


class RecommendationEngine:
    """Retrieve facets, rank candidates, then update memory after feedback."""

    def __init__(
        self,
        dataset,
        llm_client,
        skills,
        k=16,
        tau=1800,
        n_facets=7,
        temperature=0.0,
        max_tokens=4000,
        mix_min_users=4,
        mix_min_items=6,
        fanout_cap=8,
        pruner_mode='llm_rules',
        reranker_mode='llm',
        enable_stage_r=True,
        enable_temporal_weighting=False,
        debug=False,
        pruner_domain='books',
        profile_max_tokens=50,
    ):
        if pruner_mode != 'llm_rules' or reranker_mode != 'llm':
            raise ValueError('SAGER uses domain rules and an LLM reranker')
        self.dataset = dataset
        self.llm_client = llm_client
        self.skills = skills
        (self.k, self.tau, self.n_facets) = (k, tau, n_facets)
        (self.temperature, self.max_tokens) = (temperature, max_tokens)
        (self.mix_min_users, self.mix_min_items) = (mix_min_users, mix_min_items)
        self.fanout_cap = fanout_cap
        (self.pruner_mode, self.reranker_mode) = (pruner_mode, reranker_mode)
        self.enable_stage_r = enable_stage_r
        self.enable_temporal_weighting = enable_temporal_weighting
        self.debug = debug
        self.temporal_memory = TemporalMemory(lambda_param=0.1)
        self.graph = UserItemGraph(dataset)
        self.selector = NeighborhoodSelector(
            dataset_name=f'instructrec-{pruner_domain}',
            k=k,
            dataset=dataset,
            mix_min_users=mix_min_users,
            mix_min_items=mix_min_items,
        )
        self.packer = ContextPacker(tau=tau)
        self.storage = MemoryStorage()
        if dataset.item_metadata:
            self.storage.initialize_item_descriptions(dataset.item_metadata)
        self.reasoner = MemoryReasoner(llm_client, skills)
        self.ranker = CandidateRanker(llm_client)
        self.profile_cache = SlimSkillCache()
        self.profile_max_tokens = profile_max_tokens
        self.n_stage_r_calls = self.n_stage_rr_calls = self.n_stage_w_calls = 0

    @classmethod
    def from_config(cls, dataset, llm_client, skills, config):
        memory = config["memory"]
        return cls(
            dataset, llm_client, skills,
            **{key: memory[key] for key in (
                "k", "tau", "n_facets", "mix_min_users", "mix_min_items",
                "fanout_cap", "enable_temporal_weighting",
            )},
            temperature=config["llm"]["temperature"],
            max_tokens=config["llm"]["max_tokens"],
            reranker_mode=config["reranker"]["mode"],
            pruner_mode=config["pruner"]["mode"],
            pruner_domain=config["pruner"]["domain"],
            profile_max_tokens=config["profile"]["max_tokens"],
        )

    def refresh_skills(self):
        self.skills.reload_all()

    def rank(
        self,
        user_id: int,
        candidates: List[int],
        instruction: str=None,
        return_details: bool=False,
        debug_logger=None,
    ) -> Tuple[List[int], Dict]:
        """Retrieve preference evidence and rank the supplied candidates."""
        t0 = time.time()
        pruned_subgraph = self.selector.prune(user_id, self.graph, candidates)
        pruning_time = time.time() - t0
        user_memory_summary = self.storage.render_user_summary(user_id)
        packed_context = self.packer.pack(
            pruned_subgraph=pruned_subgraph,
            dataset=self.dataset,
            candidates=candidates,
            user_memory_summary=user_memory_summary,
        )
        if self.debug:
            print(f'\n[SAGER] User {user_id}')
            print(f"  Pruned: {pruned_subgraph['n_items']} items, {pruned_subgraph['n_users']} users")
            print(
                f"  Packed: {packed_context['n_neighbors']} neighbors, ~{packed_context['estimated_tokens']} tokens",
            )
        if self.enable_stage_r:
            t0 = time.time()
            retrieval_bundle = self.reasoner.retrieve_preferences(
                user_id=user_id,
                packed_context=packed_context,
                instruction=instruction,
                n_facets=self.n_facets,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                debug_logger=debug_logger,
            )
            stage_r_time = time.time() - t0
            self.n_stage_r_calls += 1
            if retrieval_bundle.get('facets') and getattr(self, 'enable_temporal_weighting', False):
                facets = retrieval_bundle['facets']
                weighted_facets = self.temporal_memory.apply_temporal_decay(facets, use_exponential=True)
                retrieval_bundle['facets'] = weighted_facets
            if self.debug:
                print(
                    f"  Stage-R: {len(retrieval_bundle.get('facets', []))} facets, {stage_r_time * 1000:.1f}ms",
                )
        else:
            retrieval_bundle = {'facets': [], 'vector_profile': None, 'support_edges': []}
            stage_r_time = 0.0
            if self.debug:
                print(f'  Stage-R: SKIPPED (No-Mem mode)')
        user_skill_content = None
        if self.skills is not None:
            try:
                user_skill_content = self.skills.personal_policy(user_id, create=True)
            except Exception:
                pass
        t0 = time.time()
        candidate_list = self._prepare_candidate_list(candidates)
        item_mems = self._get_item_mems(candidates)
        user_profile = ''
        if os.getenv('SAGER_SKILL_RERANKER', '0') == '1':
            if user_skill_content:
                user_profile = self.profile_cache.get(user_id, user_skill_content, self.profile_max_tokens)
            else:
                user_profile = self.reasoner.extract_memory_profile(
                    user_id, user_memory=user_memory_summary,
                )
        rerank_scores = self.ranker.rank(
            user_id=user_id,
            retrieval_bundle=retrieval_bundle,
            candidates=candidate_list,
            item_mems=item_mems,
            instruction=instruction,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            debug_logger=debug_logger,
            user_profile=user_profile,
        )
        stage_rr_time = time.time() - t0
        self.n_stage_rr_calls += 1
        if self.debug:
            print(
                f'  Stage-ReRank ({self.reranker_mode}): {len(rerank_scores)} scores, {stage_rr_time * 1000:.1f}ms',
            )
        rerank_scores_sorted = sorted(rerank_scores, key=lambda x: x.get('score', 0), reverse=True)
        ranked_items = [s['item_id'] for s in rerank_scores_sorted]
        scores = [s['score'] for s in rerank_scores_sorted]
        details = {
            'facets': retrieval_bundle.get('facets', []),
            'support_edges': retrieval_bundle.get('support_edges', []),
            'rerank_scores': rerank_scores,
            'scores': scores,
            'retrieval_bundle': retrieval_bundle,
            'pruned_subgraph': pruned_subgraph,
            'packed_context': packed_context,
            'injected_user_profile': user_profile or '',
            'timings': {'pruning': pruning_time, 'stage_r': stage_r_time, 'stage_rr': stage_rr_time},
        }
        if return_details:
            return (ranked_items, details)
        else:
            return (ranked_items, {})

    def observe_feedback(self, user_id, feedback, recent_facets, pruned_subgraph=None,
                         debug_logger=None, strategy_update_callback=None):
        writer = MemoryWriter(self.dataset, self.storage, self.reasoner, self.fanout_cap,
                              self.temperature, self.max_tokens, self._record_memory_write)
        return writer.write(user_id, feedback, recent_facets, pruned_subgraph,
                            debug_logger, strategy_update_callback)

    def _record_memory_write(self):
        self.n_stage_w_calls += 1

    def _prepare_candidate_list(self, candidates: List[int]) -> List[Dict]:
        """Prepare candidate list (add metadata)"""
        candidate_list = []
        for cid in candidates:
            item_meta = self.dataset.item_metadata.get(cid, {})
            candidate_list.append(
                {
                    'id': cid,
                    'title': item_meta.get('title', 'N/A'),
                    'tags': item_meta.get('tags', []),
                },
            )
        return candidate_list

    def _get_item_mems(self, candidates: List[int]) -> Dict[int, Dict]:
        """Get memories of candidate items"""
        item_mems = {}
        for cid in candidates:
            item_mem = self.storage.get_item_memory(cid)
            if item_mem:
                item_mems[cid] = item_mem
        return item_mems

    def get_stats(self) -> Dict:
        """Get statistics"""
        storage_stats = self.storage.get_stats()
        return {
            'n_stage_r_calls': self.n_stage_r_calls,
            'n_stage_rr_calls': self.n_stage_rr_calls,
            'n_stage_w_calls': self.n_stage_w_calls,
            'reranker_mode': self.reranker_mode,
            'pruner_mode': self.pruner_mode,
            'storage': storage_stats,
            'graph': self.graph.get_stats(),
        }
