"""Initialize and persist personal Skills for a training-history cohort."""

import logging
from typing import Dict, List

from .history import TrainingHistorySignals
from .policies.renderer import HistoryPolicyRenderer

logger = logging.getLogger(__name__)


class HistorySkillInitializer:
    def __init__(self, dataset, item_meta_parser=None):
        self.history = TrainingHistorySignals(dataset, item_meta_parser)
        self.renderer = HistoryPolicyRenderer()

    def initialize_user(self, user_id: int) -> str:
        aggregates = self.history.for_user(user_id)
        if not aggregates:
            return ""
        return self.renderer.render(user_id, aggregates)

    def initialize_cohort(
        self,
        user_ids: List[int],
        skill_manager=None,
    ) -> Dict[int, str]:
        """Build Skills and optionally persist them through the supplied Skill manager."""
        results = {}
        n_built = 0
        n_skipped = 0

        for uid in user_ids:
            skill_md = self.initialize_user(uid)
            if not skill_md:
                n_skipped += 1
                continue

            results[uid] = skill_md
            n_built += 1

            if skill_manager is not None:
                success = skill_manager.save(uid, skill_md)
                if not success:
                    logger.warning(f"Failed to write statistical Skill for user {uid}")

        logger.info(f"HistorySkillInitializer: built {n_built} skills, skipped {n_skipped}")

        return results
