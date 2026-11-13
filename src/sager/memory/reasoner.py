"""Run-local memory profile extraction, preference retrieval, and feedback updates."""
from typing import Dict, List
import json
import os
import time
from threading import Lock
from pathlib import Path
from sager.skills.library import SkillLibrary
from sager.skills.refinement import PreferenceRefiner
from . import prompts


class MemoryReasoner:
    """Call memory services and delegate contrastive personal skill refinement."""

    def __init__(self, llm_client, skills: SkillLibrary):
        self.llm = llm_client
        self.registry = skills
        self.memory_profile_cache = {}
        self._memory_profile_lock = Lock()
        self._debug_enabled = os.getenv('SAGER_DEBUG_PROMPTS', '') == '1'
        self._debug_dir = os.getenv('SAGER_DEBUG_DIR', '')
        try:
            self._debug_user_limit = int(os.getenv('SAGER_DEBUG_PROMPTS_N', '0'))
        except Exception:
            self._debug_user_limit = 0
        self._debug_seen_users = set()
        self.refiner = PreferenceRefiner(llm_client, skills)

    def extract_memory_profile(self, user_id: int, user_memory: str = None) -> str:
        """Extract and cache a concise profile from this run's user memory."""
        with self._memory_profile_lock:
            if user_id in self.memory_profile_cache:
                return self.memory_profile_cache[user_id]
        try:
            if not user_memory:
                return ''
            if not user_memory.strip() or user_memory == '(No personal memory recorded yet for this user)':
                return ''
            messages, schema = prompts.memory_profile_request(user_memory)
            response = self.llm.generate_json(
                messages=messages, properties=schema,
                temperature=0.0, max_tokens=200,
            )
            likes = response.get('likes', [])[:3]
            dislikes = response.get('dislikes', [])[:1]
            style = response.get('style', '')
            parts = []
            if likes:
                parts.append('Likes: ' + ', '.join(likes))
            if dislikes:
                parts.append('Avoids: ' + ', '.join(dislikes))
            if style:
                parts.append('Style: ' + style)
            result = ' | '.join(parts) if parts else ''
            with self._memory_profile_lock:
                self.memory_profile_cache[user_id] = result
            return result
        except Exception:
            with self._memory_profile_lock:
                self.memory_profile_cache[user_id] = ''
            return ''

    def _maybe_trace_prompt(self, kind: str, user_id: int, prompt: str, meta: Dict) -> None:
        if not self._debug_enabled or not self._debug_dir or self._debug_user_limit <= 0:
            return
        if user_id not in self._debug_seen_users and len(self._debug_seen_users) >= self._debug_user_limit:
            return
        self._debug_seen_users.add(user_id)
        out_dir = Path(self._debug_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_file = out_dir / f'{kind}.jsonl'
        record = {
            'ts': time.time(),
            'user_id': user_id,
            'kind': kind,
            'prompt_chars': len(prompt),
            **(meta or {}),
            'prompt': prompt,
        }
        with open(out_file, 'a', encoding='utf-8') as f:
            f.write(json.dumps(record, ensure_ascii=False) + '\n')

    def _extract_skill_hints(self, user_id: int, max_bullets: int=5) -> str:
        try:
            strategy_content = self.registry.personal_policy(user_id, create=False)
            return prompts.skill_hints(strategy_content, max_bullets)
        except Exception as e:
            print(f'Warning: Failed to extract skill hints for user {user_id}: {type(e).__name__}')
            return ''

    def build_retrieval_prompt(
        self,
        user_id: int,
        user_mem_bullets: str,
        neighbor_table_json: str,
        candidates_json: str='',
        n_facets: int=7,
        instruction: str=None,
    ) -> List[Dict[str, str]]:
        user_skill = self.registry.get('user_understanding')
        messages = prompts.retrieval_prompt(
            user_skill.raw_text, user_id, user_mem_bullets, neighbor_table_json,
            candidates_json, n_facets, instruction,
        )
        if (os.getenv('SAGER_SKILL_HINTS', '1') == '1'
                and user_mem_bullets and user_mem_bullets.strip()
                and user_mem_bullets != '(No personal memory recorded yet for this user)'):
            skill_hints = self._extract_skill_hints(user_id)
            if skill_hints:
                messages[0]['content'] = messages[0]['content'] + '\n\n' + skill_hints
        return messages

    def retrieval_schema(self) -> Dict:
        return prompts.retrieval_schema()

    def retrieve_preferences(
        self,
        user_id: int,
        packed_context: Dict,
        instruction: str=None,
        n_facets: int=7,
        temperature: float=0.0,
        max_tokens: int=4000,
        debug_logger=None,
    ) -> Dict:
        """Synthesize facets from packed memory."""
        messages = self.build_retrieval_prompt(
            user_id=user_id,
            user_mem_bullets=packed_context.get('memory_text', ''),
            neighbor_table_json=packed_context.get('neighbors_text', ''),
            candidates_json=packed_context.get('candidates_text', ''),
            n_facets=n_facets,
            instruction=instruction,
        )
        try:
            self._maybe_trace_prompt(
                kind='stage_r',
                user_id=user_id,
                prompt=messages[0].get('content', ''),
                meta={
                    'n_facets': n_facets,
                    'memory_text_chars': len(packed_context.get('memory_text', '') or ''),
                    'neighbors_text_chars': len(packed_context.get('neighbors_text', '') or ''),
                    'candidates_text_chars': len(packed_context.get('candidates_text', '') or ''),
                },
            )
        except Exception:
            pass
        properties = self.retrieval_schema()
        try:
            response = self.llm.generate_json(
                messages=messages,
                properties=properties,
                temperature=temperature,
                max_tokens=max_tokens,
                debug_logger=debug_logger,
            )
            if 'facets' in response and os.getenv('SAGER_FACET_FILTER', '1') == '1':
                raw_facets = response.get('facets') or []
                filtered = self.filter_high_quality_facets(raw_facets)
                if not filtered and raw_facets:
                    raw_facets_sorted = sorted(
                        raw_facets,
                        key=lambda x: x.get('confidence', 0.0),
                        reverse=True,
                    )
                    filtered = raw_facets_sorted[:min(5, len(raw_facets_sorted))]
                response['facets'] = filtered
            return response
        except Exception as e:
            print(f'Error in Stage-R for user {user_id}: {type(e).__name__}')
            return {'facets': [], 'support_edges': []}

    def filter_high_quality_facets(
        self,
        facets: List[Dict],
        min_confidence: float=0.4,
        min_support: int=2,
    ) -> List[Dict]:
        """Filter facets by quality criteria:"""
        if not facets:
            return []
        high_quality = []
        for f in facets:
            conf = f.get('confidence', 0.0)
            support = len(f.get('supporting_neighbors', []))
            if conf >= min_confidence and support >= min_support:
                high_quality.append(f)
        seen_texts = set()
        deduplicated = []
        for f in high_quality:
            facet_text = f.get('facet', '').strip().lower()
            if facet_text and facet_text not in seen_texts:
                seen_texts.add(facet_text)
                deduplicated.append(f)
        deduplicated.sort(key=lambda x: x.get('confidence', 0.0), reverse=True)
        return deduplicated

    def build_feedback_prompt(
        self,
        user_id: int,
        feedback: Dict,
        recent_facets: List[Dict],
        user_mem_keys: List[str],
        item_mem_keys: Dict[int, List[str]],
        neighbor_ids: List[str],
        neighbor_details: List[Dict]=None,
        fanout_cap: int=6,
        clicked_item_info: str=None,
    ) -> List[Dict[str, str]]:
        context = prompts.feedback_context(
            recent_facets, user_mem_keys, item_mem_keys, neighbor_ids, neighbor_details, fanout_cap,
        )
        discovery_skill = self.registry.get('memory_update')
        return prompts.feedback_prompt(
            discovery_skill.raw_text, user_id, feedback, context, clicked_item_info,
        )

    def feedback_schema(self) -> Dict:
        return prompts.feedback_schema()

    def compose_memory_update(
        self,
        user_id: int,
        feedback: Dict,
        recent_facets: List[Dict],
        user_mem_keys: List[str],
        item_mem_keys: Dict[int, List[str]],
        neighbor_ids: List[str],
        neighbor_details: List[Dict]=None,
        fanout_cap: int=6,
        clicked_item_info: str=None,
        temperature: float=0.0,
        max_tokens: int=4000,
        debug_logger=None,
    ) -> Dict:
        """Write memory after observed feedback."""
        messages = self.build_feedback_prompt(
            user_id=user_id,
            feedback=feedback,
            recent_facets=recent_facets,
            user_mem_keys=user_mem_keys,
            item_mem_keys=item_mem_keys,
            neighbor_ids=neighbor_ids,
            neighbor_details=neighbor_details,
            fanout_cap=fanout_cap,
            clicked_item_info=clicked_item_info,
        )
        properties = self.feedback_schema()
        try:
            response = self.llm.generate_json(
                messages=messages,
                properties=properties,
                temperature=temperature,
                max_tokens=max_tokens,
                debug_logger=debug_logger,
            )
            return response
        except Exception as e:
            print(f'Error in Stage-W for user {user_id}: {type(e).__name__}')
            return {'user_memory': '', 'item_memory': '', 'neighbor_updates': []}

    def propose_preference_delta(
        self,
        user_id: int,
        positive_item: Dict,
        candidate_items: List[Dict],
        user_memory: str,
        user_history: List[int],
        current_user_strategy: str=None,
        item_memories: Dict[int, str]=None,
        temperature: float=0.0,
        max_tokens: int=2000,
        debug_logger=None,
    ) -> Dict:
        return self.refiner.propose_preference_delta(
            user_id=user_id,
            positive_item=positive_item,
            candidate_items=candidate_items,
            user_memory=user_memory,
            user_history=user_history,
            current_user_strategy=current_user_strategy,
            item_memories=item_memories,
            temperature=temperature,
            max_tokens=max_tokens,
            debug_logger=debug_logger,
        )
