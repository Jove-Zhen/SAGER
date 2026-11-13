"""Run-local user and item memories."""
import time
from typing import Dict, Optional

class MemoryStorage:
    """Store one semantic text per user or item."""

    def __init__(self, **kwargs):
        self.user_profiles = {}
        self.item_descriptions = {}
        self.interaction_timestamps = {}
        self.n_updates = 0

    def get_user_memory(self, user_id: int) -> Optional[str]:
        return self.user_profiles.get(user_id, None)

    def get_item_memory(self, item_id: int) -> Optional[str]:
        return self.item_descriptions.get(item_id, None)

    def update_user_memory(self, user_id: int, new_profile: str):
        """Update user memory (complete overwrite)"""
        if new_profile and new_profile.strip():
            self.user_profiles[user_id] = new_profile.strip()
            self.n_updates += 1

    def update_item_memory(self, item_id: int, new_description: str):
        """Update item memory (complete overwrite)"""
        if new_description and new_description.strip():
            self.item_descriptions[item_id] = new_description.strip()
            self.n_updates += 1

    def record_interaction_time(self, user_id: int, item_id: int, timestamp: float=None):
        """Record interaction timestamp for temporal tracking"""
        if timestamp is None:
            timestamp = time.time()
        if user_id not in self.interaction_timestamps:
            self.interaction_timestamps[user_id] = []
        self.interaction_timestamps[user_id].append((item_id, timestamp))

    def initialize_item_descriptions(self, item_metadata: Dict[int, Dict]):
        """Initialize item descriptions from metadata"""
        print('Initializing item descriptions from metadata...')
        for (item_id, meta) in item_metadata.items():
            if item_id in self.item_descriptions:
                continue
            title = meta.get('title', f'Item-{item_id}')
            desc = meta.get('description', '')
            if desc:
                if isinstance(desc, list):
                    non_empty = [d.strip() for d in desc if d and d.strip() and (d.strip().lower() not in ['nan', 'n/a'])]
                    if non_empty:
                        desc_text = non_empty[0][:300]
                    else:
                        desc_text = ''
                else:
                    desc_text = str(desc)[:300]
                if desc_text:
                    description = f'{title}. {desc_text}'
                else:
                    description = title
            else:
                description = title
            self.item_descriptions[item_id] = description
        print(f'  Initialized descriptions for {len(self.item_descriptions)} items')

    def render_user_summary(self, user_id: int) -> str:
        """Render user memory summary (for Stage-R prompt)"""
        profile = self.get_user_memory(user_id)
        if profile:
            return profile
        else:
            return 'No specific memory recorded for this user yet.'

    def get_stats(self) -> Dict:
        return {
            'n_users': len(self.user_profiles),
            'n_items': len(self.item_descriptions),
            'n_updates': self.n_updates,
            'storage': {
                'n_users': len(self.user_profiles),
                'n_items': len(self.item_descriptions),
                'n_updates': self.n_updates,
            },
        }
