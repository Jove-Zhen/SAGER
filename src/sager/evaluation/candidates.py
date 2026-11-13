"""Thread-local candidate sampling; fixed candidates avoid scheduling-dependent draws."""

import json
from pathlib import Path
import os
import threading

import numpy as np

from .cohort import integer_id, target_for_user

_thread_local = threading.local()


def _candidate_count(value):
    value = integer_id(value, "Candidate count")
    if value <= 0:
        raise ValueError("Candidate count must be positive")
    return value


def ensure_candidate_capacity(dataset, users, n_candidates, split="test"):
    """Fail before paid calls when any selected user has too few negatives."""
    n_candidates = _candidate_count(n_candidates)
    n_items = integer_id(dataset.n_items, "Dataset item count")
    universe = set(range(n_items))
    for uid in users:
        target = target_for_user(dataset, uid, split)
        if target not in universe:
            raise ValueError(f"User {uid} has an out-of-range {split} target")
        history = set(dataset.get_user_train_items(uid) or [])
        if len(universe - history - {target}) < n_candidates - 1:
            raise ValueError(f"Not enough negative items for user {uid} in {split}")


def validate_candidate_set(dataset, user_id, target, candidates, n_candidates):
    n_candidates = _candidate_count(n_candidates)
    target = integer_id(target, "Target item")
    if not isinstance(candidates, (list, tuple)):
        raise ValueError(f"Candidates for user {user_id} must be a list")
    items = [integer_id(iid, "Candidate item") for iid in candidates]
    if len(items) != n_candidates or len(set(items)) != n_candidates:
        raise ValueError(f"User {user_id} needs exactly {n_candidates} unique candidates")
    if any(iid < 0 or iid >= dataset.n_items for iid in items):
        raise ValueError(f"User {user_id} has an out-of-range candidate")
    if items.count(target) != 1:
        raise ValueError(f"Candidates for user {user_id} must contain the current target once")
    history = set(dataset.get_user_train_items(user_id) or [])
    if (set(items) - {target}) & history:
        raise ValueError(f"Negative candidates overlap user {user_id}'s training history")
    return items


def validate_candidate_file(dataset, path, users, n_candidates, split="test"):
    """Validate every supplied row and require coverage of the selected cohort."""
    with Path(path).expanduser().open(encoding="utf-8") as stream:
        raw = json.load(stream)
    if not isinstance(raw, dict):
        raise ValueError("Fixed candidates must map user IDs to item lists")
    fixed = {}
    for key, values in raw.items():
        try:
            uid = int(key)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid fixed-candidate user ID: {key!r}") from exc
        if str(uid) != str(key) or uid in fixed:
            raise ValueError(f"Invalid or duplicate fixed-candidate user ID: {key!r}")
        fixed[uid] = validate_candidate_set(dataset, uid, target_for_user(dataset, uid, split),
                                            values, n_candidates)
    missing = set(users) - set(fixed)
    if missing:
        raise ValueError(f"Fixed candidates are missing {len(missing)} requested users")
    return fixed


class CandidateSampler:
    def __init__(self, dataset):
        self.dataset = dataset
        self.config = {}
        self._output_dir = None
        self._trace_dir = None
        self._run_fixed_candidates = None

    def configure(self, config, *, output_dir=None, trace_dir=None):
        self.config = config
        self._output_dir = output_dir
        self._trace_dir = trace_dir

    def build(self, user_id, ground_truth, n_eval_candidates):
        # Reuse each worker's RNG between users.
        if not hasattr(_thread_local, "rng"):
            _thread_local.rng = np.random.RandomState(
                seed=hash(threading.current_thread().ident) % (2**32)
            )
        user_history_list = self.dataset.get_user_train_items(user_id)
        if user_history_list is None:
            user_history_list = []
        user_history = set(user_history_list)
        if isinstance(ground_truth, (list, tuple)):
            ground_truth = ground_truth[0]
        all_items = set(range(getattr(self.dataset, "n_items", 0)))
        negative_pool = list(all_items - user_history - {ground_truth})
        if len(negative_pool) < n_eval_candidates - 1:
            return None
        negative_items = _thread_local.rng.choice(
            negative_pool, size=n_eval_candidates - 1, replace=False
        ).tolist()
        candidates = [ground_truth] + negative_items
        _thread_local.rng.shuffle(candidates)
        return candidates

    def output_directory(self):
        run_dir = self._output_dir
        if run_dir is None:
            trace_dir = self._trace_dir or os.getenv("SAGER_TRACE_DIR")
            if trace_dir:
                run_dir = Path(trace_dir).parent
        if run_dir is None:
            raise ValueError("Set trainer.run_dir or a run-specific trace directory for output")
        return Path(run_dir).expanduser().resolve()

    def fixed(self, test_data, n_eval_candidates, seed):
        """Opt-in fixed mode; defaults to a fresh file inside this run only."""
        evaluation = self.config.get("eval", {})
        explicit = (evaluation.get("fixed_candidates") or evaluation.get("fixed_candidates_file")
                    or os.getenv("SAGER_FIXED_CANDIDATES"))
        users = [sample["user_id"] for sample in test_data]
        if explicit:
            fixed = validate_candidate_file(self.dataset, explicit, users, n_eval_candidates)
        else:
            cache_path = self.output_directory() / "fixed_candidates.json"
            cache = self._run_fixed_candidates
            if cache is not None and cache[0] == cache_path:
                fixed = cache[1]
            else:
                if cache_path.exists():
                    raise FileExistsError(f"Refusing to reuse a pre-existing run cache: {cache_path}")
                fixed = {}
                for sample in test_data:
                    uid = sample["user_id"]
                    target = sample["ground_truth"]
                    rng = np.random.RandomState(seed * 100000 + uid)
                    history = set(self.dataset.get_user_train_items(uid) or [])
                    pool = list(set(range(self.dataset.n_items)) - history - {target})
                    if len(pool) < n_eval_candidates - 1:
                        raise ValueError(f"Not enough negative items for user {uid}")
                    values = [target] + rng.choice(pool, size=n_eval_candidates - 1, replace=False).tolist()
                    rng.shuffle(values)
                    fixed[uid] = values
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                with cache_path.open("x", encoding="utf-8") as stream:
                    json.dump({str(uid): values for uid, values in fixed.items()}, stream)
                self._run_fixed_candidates = (cache_path, fixed)
        result = []
        for sample in test_data:
            uid = sample["user_id"]
            if uid not in fixed:
                raise ValueError(f"Fixed candidates have no row for user {uid}")
            values = validate_candidate_set(self.dataset, uid, sample["ground_truth"], fixed[uid],
                                            n_eval_candidates)
            result.append({**sample, "candidates": values})
        return result
