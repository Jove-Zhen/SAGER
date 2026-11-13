"""Select one ordered, validated cohort for every phase of a SAGER run."""

import json
import logging
from numbers import Integral
from pathlib import Path
import random

logger = logging.getLogger(__name__)


def integer_id(value, name="ID"):
    """Accept integer IDs, including NumPy integers, but never booleans."""
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    return int(value)


def target_for_user(dataset, user_id, split="test"):
    """Read the held-out target from scalar or sequential split records."""
    split_data = getattr(dataset, f"{split}_data", None)
    if split_data is None or user_id not in split_data:
        raise ValueError(f"User {user_id} is absent from the {split} split")
    target = split_data[user_id]
    if isinstance(target, (list, tuple)):
        if not target:
            raise ValueError(f"User {user_id} has no {split} target")
        target = target[-1]
        if isinstance(target, (list, tuple)):
            if not target:
                raise ValueError(f"User {user_id} has an empty {split} interaction")
            target = target[0]
    return integer_id(target, f"{split} target for user {user_id}")


def _positive_count(value, name):
    if value is not None and (isinstance(value, bool) or not isinstance(value, Integral) or value <= 0):
        raise ValueError(f"{name} must be a positive integer or None")


def select_eval_users(dataset, config, split="test", n_eval_users=None, seed=42):
    """Validate the full list, then select its ordered prefix or a locally seeded sample."""
    config = config or {}
    evaluation = config.get("eval", {})
    if n_eval_users is None:
        n_eval_users = evaluation.get("n_eval_users")
    _positive_count(n_eval_users, "n_eval_users")
    split_data = getattr(dataset, f"{split}_data", None)
    if not isinstance(split_data, dict) or not split_data:
        raise ValueError(f"Dataset has no nonempty {split} split")

    path = evaluation.get("eval_user_list")
    if path:
        with Path(path).expanduser().open(encoding="utf-8") as stream:
            raw = json.load(stream)
        raw = raw.get("user_ids") if isinstance(raw, dict) else raw
        if not isinstance(raw, list) or not raw:
            raise ValueError("Evaluation user list must be a nonempty list or a user_ids object")
        users = [integer_id(uid, "User ID") for uid in raw]
        if len(set(users)) != len(users):
            raise ValueError("Evaluation user list contains duplicate IDs")
        # Validate the full list before selecting a prefix.
        for uid in users:
            target_for_user(dataset, uid, split)
        if n_eval_users is not None:
            if n_eval_users > len(users):
                raise ValueError(f"Requested {n_eval_users} users, but the fixed list has only {len(users)}")
            users = users[:n_eval_users]
    else:
        users = [integer_id(uid, "User ID") for uid in split_data]
        if n_eval_users is not None:
            if n_eval_users > len(users):
                raise ValueError(f"Requested {n_eval_users} users, but the {split} split has only {len(users)}")
            if n_eval_users < len(users):
                users = random.Random(seed).sample(users, n_eval_users)
        for uid in users:
            target_for_user(dataset, uid, split)
    return users


class EvaluationCohort:
    """Keep stat initialization, warmup and formal evaluation on one cohort."""

    def __init__(self, dataset, config=None):
        self.dataset = dataset
        self.config = config or {}
        self.active = None

    def prepare(self, split, n_eval_users, seed, max_interactions=None):
        _positive_count(max_interactions, "max_interactions")
        users = select_eval_users(self.dataset, self.config, split, n_eval_users, seed)
        if max_interactions is not None:
            users = users[:max_interactions]
        self.active = (split, tuple(users))
        return list(users)

    def user_ids(self, split, n_eval_users=None, seed=42):
        active = self.active
        if active is not None:
            if active[0] != split:
                raise ValueError("Cannot switch dataset split within one evaluation run")
            return list(active[1])
        return select_eval_users(self.dataset, self.config, split, n_eval_users, seed)

    def samples(self, split, max_interactions=None, n_eval_users=None,
                n_eval_candidates=10, seed=42):
        users = self.user_ids(split, n_eval_users, seed)
        if max_interactions is not None:
            _positive_count(max_interactions, "max_interactions")
            users = users[:max_interactions]
        samples = []
        instructions = getattr(self.dataset, "instructions", {}) or {}
        for uid in users:
            instruction = instructions.get(uid)
            if isinstance(instruction, dict):
                instruction = instruction.get("instruction") or instruction.get("persona")
            samples.append({"user_id": uid, "ground_truth": target_for_user(self.dataset, uid, split),
                            "instruction": instruction, "n_eval_candidates": n_eval_candidates})
        return samples
