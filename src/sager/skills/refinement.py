"""Contrastive personal skill increments from observed feedback."""

from typing import Dict, List

from sager.memory import prompts


class PreferenceRefiner:
    def __init__(self, llm_client, skills):
        self.llm = llm_client
        self.registry = skills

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
        """Compare observed feedback with the unchosen candidates."""
        negative_items = [
            item for item in candidate_items
            if item.get('item_id') != positive_item.get('item_id')
        ][:3]
        messages = self._build_contrast_prompt(
            user_id=user_id,
            positive_item=positive_item,
            negative_items=negative_items,
            user_memory=user_memory,
            user_history=user_history,
            current_user_strategy=current_user_strategy,
            item_memories=item_memories or {},
        )
        schema = prompts.preference_delta_schema()
        try:
            response = self.llm.generate_json(
                messages=messages,
                properties=schema,
                temperature=temperature,
                max_tokens=max_tokens,
                debug_logger=debug_logger,
            )
            return response
        except Exception as e:
            print(f'Error in incremental CoT update for user {user_id}: {type(e).__name__}')
            return {
                'analysis': type(e).__name__,
                'incremental_update': {'new_preferences': [], 'reinforced': [], 'weakened': []},
            }

    def _build_contrast_prompt(
        self,
        user_id: int,
        positive_item: Dict,
        negative_items: List[Dict],
        user_memory: str,
        user_history: List[int],
        current_user_strategy: str,
        item_memories: Dict[int, str]=None,
    ) -> List[Dict[str, str]]:
        context = prompts.contrast_context(positive_item, negative_items, user_history, item_memories)
        cot_skill = self.registry.get('user_strategy_cot_incremental')
        rendered = prompts.contrast_prompt(
            cot_skill.raw_text, user_id, positive_item, user_memory, current_user_strategy, context,
        )
        soul_preamble = self.registry.get_soul_preamble()
        return prompts.with_soul_preamble(rendered, soul_preamble)
