"""Post-ranking feedback policies."""

import random
from typing import Dict, List, Optional


def generate_feedback(
    user_id: int,
    target_item: int,
    ranked_items: List[int],
    mode: str
) -> Optional[Dict]:
    """Build post-ranking feedback according to the evaluation protocol."""
    if mode == 'gt':

        if target_item in ranked_items[:5]:
            return {
                'action': 'CLICK',
                'item_id': target_item,
                'position': ranked_items.index(target_item)
            }
        else:
            return None

    elif mode == 'random':
        selected_item = random.choice(ranked_items[:5])
        action = random.choice(['CLICK', 'SKIP'])
        return {
            'action': action,
            'item_id': selected_item,
            'position': ranked_items.index(selected_item)
        }

    return None

