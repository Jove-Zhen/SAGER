"""LLM-based Reranker for Stage-ReRank"""
import json
import os
import time
from pathlib import Path
from typing import Dict, List
from .validation import validate_candidate_ranking

class CandidateRanker:
    """Use LLM to rerank candidate items — single-call, clean prompt"""

    def __init__(self, llm_client):
        """Initialize LLM Reranker"""
        self.llm = llm_client
        self.failed_rankings = 0
        self._debug_enabled = os.getenv('SAGER_DEBUG_PROMPTS', '') == '1'
        self._debug_dir = os.getenv('SAGER_DEBUG_DIR', '')
        try:
            self._debug_user_limit = int(os.getenv('SAGER_DEBUG_PROMPTS_N', '0'))
        except Exception:
            self._debug_user_limit = 0
        self._debug_seen_users = set()

    def _approx_tokens(self, text: str) -> int:
        if not text:
            return 0
        return (len(text) + 3) // 4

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
            'prompt_tokens_approx': self._approx_tokens(prompt),
            **(meta or {}),
            'prompt': prompt,
        }
        with open(out_file, 'a', encoding='utf-8') as f:
            f.write(json.dumps(record, ensure_ascii=False) + '\n')

    def build_prompt(self, user_id: int, facets: List[Dict], candidates: List[Dict], item_mems: Dict[int, Dict]=None, instruction: str=None, vanilla_mode: bool=False, user_profile: str=None) -> List[Dict[str, str]]:
        """Build the candidate ranking prompt."""
        if vanilla_mode:
            prompt_parts = [f"You are an intelligent recommendation scoring system. Your task is to evaluate how well each candidate item matches the target user's preferences.", f'\n**Target User:** User {user_id}']
            if instruction:
                prompt_parts.append(f'\n**User Profile:**\n{instruction}')
            else:
                prompt_parts.append(f'\n**User Profile:**\nNo specific user profile provided.')
            prompt_parts.append('\n**Candidate Items:**')
            for c in candidates:
                cid = c['id']
                title = c.get('title', f'Item {cid}')
                description = c.get('description', '')
                tags = c.get('tags', [])
                if description:
                    if len(description) > 200:
                        description = description[:200] + '...'
                    prompt_parts.append(f'  • Item {cid}: {title}. {description}')
                elif tags:
                    tags_str = ', '.join(tags[:5])
                    prompt_parts.append(f'  • Item {cid}: {title} (Tags: {tags_str})')
                else:
                    prompt_parts.append(f'  • Item {cid}: {title}')
            prompt_parts.append('\n**Your Task:**\nFor each of the candidate items listed above, provide a relevance score between 0 and 1 that indicates how well the item matches the user\'s profile:\n  • 1.0 = Excellent match, highly aligned with user\'s preferences\n  • 0.5 = Moderate match, partially relevant\n  • 0.0 = Poor match, not aligned with user\'s interests\n\nFor each item, provide a brief rationale explaining your scoring decision based on the user\'s profile and item characteristics.\n\n**Expected Output Format:**\nYour response should be a JSON object with a single field:\n- "scores": An array of scoring objects, each containing:\n  * "item_id": The item\'s ID (integer)\n  * "score": Your relevance score between 0 and 1 (number)\n  * "rationale": A brief explanation of your scoring (string)\n')
        else:
            prompt_parts = [f"You are an intelligent recommendation scoring system. Your task is to evaluate how well each candidate item matches the target user's preferences based on their personal memory and collaborative signals.", f'\n**Target User:** User {user_id}']
            if instruction:
                prompt_parts.append(f"\n**User's Current Request:**\n{instruction}")
            if user_profile:
                if os.getenv('SAGER_ADAPTIVE_PROFILE', '0') == '1':
                    prompt_parts.append(f'\n**Per-User Preference Skill (personalized, evolving):**\n{user_profile}\n*(Note: First judge whether this preference is relevant to the current request. If relevant — actively use it to score candidates higher that match both the request and the preference. If NOT relevant — completely ignore it and score based solely on the request.)*')
                elif os.getenv('SAGER_SOFT_PROFILE', '0') == '1':
                    prompt_parts.append(f"\n**Per-User Preference Skill (personalized, evolving):**\n{user_profile}\n*(Note: This preference skill reflects the user's general taste. Use it as a TIE-BREAKER only when candidates are equally relevant to the request above. The user's current request always takes priority.)*")
                else:
                    prompt_parts.append(f'\n**Per-User Preference Skill (personalized, evolving):**\n{user_profile}')
            prompt_parts.append('\n**User Preferences (Extracted from Collaborative Memories):**')
            prompt_parts.append('Based on collaborative signals from neighboring users and items, we have identified the following preference patterns:')
            if facets:
                for (i, f) in enumerate(facets[:10], 1):
                    facet_text = f.get('facet', f.get('text', 'N/A'))
                    conf = f.get('confidence', 0)
                    prompt_parts.append(f'  {i}. {facet_text} (confidence: {conf:.2f})')
            else:
                prompt_parts.append('  (No facets extracted)')
            prompt_parts.append('\n**Candidate Item Memories:**')
            for c in candidates:
                cid = c['id']
                title = c.get('title', f'Item {cid}')
                memory = ''
                if item_mems and cid in item_mems:
                    memory = item_mems[cid]
                    if len(memory) > 150:
                        memory = memory[:150] + '...'
                else:
                    memory = '(No memory recorded)'
                prompt_parts.append(f'  • Item {cid} ({title}): {memory}')
            if os.getenv('SAGER_LISTWISE', '0') == '1':
                prompt_parts.append('\n**Your Task:**\nRank ALL candidate items from MOST relevant to LEAST relevant for this user, considering their current request, preference skill, collaborative memory facets, and item memories.\n\nThink step by step:\n1. First, identify which items best match the user\'s current request.\n2. Among equally request-relevant items, use the user\'s preference skill and memory facets to break ties.\n3. Output a complete ranking of ALL items — every item must appear exactly once.\n\n**Expected Output Format:**\nYour response should be a JSON object with:\n- "ranking": An array of objects, ordered from BEST to WORST match, each containing:\n  * "item_id": The item\'s ID (integer)\n  * "rationale": A brief explanation of why this item is ranked at this position (string)\n')
            else:
                prompt_parts.append('\n**Your Task:**\nFor each of the candidate items listed above, provide a relevance score between 0 and 1 that indicates how well the item matches the user\'s preferences:\n  • 1.0 = Excellent match, highly aligned with user\'s facets and memory\n  • 0.5 = Moderate match, partially relevant\n  • 0.0 = Poor match, not aligned with user\'s interests\n\nFor each item, provide a brief rationale explaining your scoring decision based on the user\'s preference facets and personal memory.\n\n**Expected Output Format:**\nYour response should be a JSON object with a single field:\n- "scores": An array of scoring objects, each containing:\n  * "item_id": The item\'s ID (integer)\n  * "score": Your relevance score between 0 and 1 (number)\n  * "rationale": A brief explanation of your scoring (string)\n')
        prompt = ''.join(prompt_parts)
        messages = [{'role': 'user', 'content': prompt}]
        return messages

    def response_schema(self) -> Dict:
        """Get reranking JSON schema (pointwise or listwise)"""
        if os.getenv('SAGER_LISTWISE', '0') == '1':
            return {
                'ranking': {
                    'type': 'array',
                    'items': {
                        'type': 'object',
                        'properties': {'item_id': {'type': 'integer'}, 'rationale': {'type': 'string'}},
                        'required': ['item_id', 'rationale'],
                        'additionalProperties': False,
                    },
                },
            }
        return {
            'scores': {
                'type': 'array',
                'items': {
                    'type': 'object',
                    'properties': {
                        'item_id': {'type': 'integer'},
                        'score': {'type': 'number'},
                        'rationale': {'type': 'string'},
                    },
                    'required': ['item_id', 'score', 'rationale'],
                    'additionalProperties': False,
                },
            },
        }

    def _listwise_to_scores(self, ranking: List[Dict], candidates: List[Dict]) -> List[Dict]:
        """Convert listwise ranking to pointwise scores for downstream compatibility."""
        validate_candidate_ranking(ranking, candidates)
        n = len(ranking)
        scores = []
        for (i, entry) in enumerate(ranking):
            item_id = entry.get('item_id')
            rationale = entry.get('rationale', '')
            score = (n - i) / n
            scores.append({'item_id': item_id, 'score': score, 'rationale': rationale})
        return scores

    def rank(
        self,
        user_id: int,
        retrieval_bundle: Dict,
        candidates: List[Dict],
        item_mems: Dict[int, Dict]=None,
        instruction: str=None,
        temperature: float=0.0,
        max_tokens: int=4000,
        debug_logger=None,
        vanilla_mode: bool=False,
        user_profile: str=None,
    ) -> List[Dict]:
        """Rerank candidate items — single LLM call."""
        messages = self.build_prompt(
            user_id=user_id,
            facets=retrieval_bundle.get('facets', []) if not vanilla_mode else [],
            candidates=candidates,
            item_mems=item_mems if not vanilla_mode else {},
            instruction=instruction,
            vanilla_mode=vanilla_mode,
            user_profile=user_profile,
        )
        try:
            prompt_text = messages[0].get('content', '')
        except Exception:
            prompt_text = ''
        self._maybe_trace_prompt(
            kind='stage_rerank',
            user_id=user_id,
            prompt=prompt_text,
            meta={
                'facets_count': len(retrieval_bundle.get('facets', []) or []) if not vanilla_mode else 0,
                'candidates_count': len(candidates or []),
            },
        )
        properties = self.response_schema()
        use_listwise = os.getenv('SAGER_LISTWISE', '0') == '1'
        try:
            response = self.llm.generate_json(
                messages=messages,
                properties=properties,
                temperature=temperature,
                max_tokens=max_tokens,
                debug_logger=debug_logger,
            )
            if use_listwise:
                ranking = response.get('ranking', [])
                scores = self._listwise_to_scores(ranking, candidates)
                if debug_logger and ranking:
                    debug_logger(f'\n📊 Listwise Ranking (Stage-ReRank):')
                    for (i, entry) in enumerate(ranking[:10], 1):
                        item_id = entry.get('item_id')
                        rationale = entry.get('rationale', 'N/A')[:80]
                        debug_logger(f'  [{i}] Item {item_id} - {rationale}')
                    debug_logger('')
            else:
                scores = response.get('scores', [])
                validate_candidate_ranking(scores, candidates, scored=True)
                if debug_logger and scores:
                    debug_logger(f'\n📊 Rerank Scores (Stage-ReRank):')
                    for (i, score_entry) in enumerate(scores[:10], 1):
                        item_id = score_entry.get('item_id')
                        score = score_entry.get('score', 0)
                        rationale = score_entry.get('rationale', 'N/A')[:80]
                        debug_logger(f'  [{i}] Item {item_id}: {score:.3f} - {rationale}')
                    debug_logger('')
            return scores
        except Exception as e:
            self.failed_rankings += 1
            print(f'Error in LLM Reranker for user {user_id}: {type(e).__name__}')
            return [{'item_id': c['id'], 'score': 0.5, 'rationale': 'Error'} for c in candidates]
