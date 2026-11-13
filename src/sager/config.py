"""Configuration parsing, path resolution, and preflight validation."""

from copy import deepcopy
from pathlib import Path
import os
import yaml

from sager.runtime.environment import FEATURE_DEFAULTS


class ConfigurationError(ValueError):
    """Invalid or unsupported run configuration."""


DEFAULTS = {
    "dataset": {"name": "instructrec-yelp", "data_format": "processed", "seed": 42},
    "memory": {"k": 16, "tau": 1800, "n_facets": 7, "mix_min_users": 4,
               "mix_min_items": 6, "fanout_cap": 8, "enable_temporal_weighting": False},
    "llm": {"provider": "openai", "model": "gpt-4o-mini", "api_key_env": "OPENAI_API_KEY",
            "base_url_env": "OPENAI_BASE_URL", "temperature": 0.0, "max_tokens": 4000},
    "pruner": {"mode": "llm_rules", "domain": "books"},
    "reranker": {"mode": "llm"},
    "train": {"eval_feedback": "gt", "parallel_workers": 8, "warmup_parallel_workers": 8},
    "warmup": {"enabled": True, "rounds": 2},
    "profile": {"max_tokens": 50},
    "evolution": {"enabled": False, "user_strategy_sync": {"enabled": True, "mode": "lightweight"}},
    "eval": {"candidate_size": 10, "n_eval_users": None},
    "features": FEATURE_DEFAULTS,
}


def merge_config(base, overrides):
    result = deepcopy(base)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = merge_config(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


def resolve_path(value, base):
    path = Path(os.path.expandvars(str(value))).expanduser()
    if "$" in str(path):
        raise ConfigurationError(f"Unresolved environment variable in path: {value}")
    return path.resolve() if path.is_absolute() else (base / path).resolve()


def load_config(path, overrides=None):
    """Resolve relative inputs against the YAML location, not the current directory."""
    path = Path(path).expanduser().resolve()
    with path.open(encoding="utf-8") as handle:
        user = yaml.safe_load(handle)
    if not isinstance(user, dict):
        raise ConfigurationError("The config must be a YAML mapping")
    config = merge_config(DEFAULTS, user)
    config = merge_config(config, overrides or {})
    if not config["dataset"].get("data_dir"):
        raise ConfigurationError("dataset.data_dir is required")
    config["dataset"]["data_dir"] = str(resolve_path(config["dataset"]["data_dir"], path.parent))
    for section, key in [("eval", "eval_user_list"), ("eval", "fixed_candidates")]:
        if config[section].get(key):
            config[section][key] = str(resolve_path(config[section][key], path.parent))
    validate_config(config)
    return config


def validate_config(config):
    allowed = {section: set(values) for section, values in DEFAULTS.items()}
    allowed["dataset"].add("data_dir")
    allowed["llm"].update({"base_url", "api_version"})
    allowed["eval"].update({"eval_user_list", "fixed_candidates"})
    if set(config) - set(allowed):
        raise ConfigurationError(f"Unknown sections: {sorted(set(config) - set(allowed))}")
    for section, values in config.items():
        if not isinstance(values, dict):
            raise ConfigurationError(f"{section} must be a mapping")
        if set(values) - allowed[section]:
            raise ConfigurationError(f"Unknown {section} options: {sorted(set(values) - allowed[section])}")
    for section, key in [("warmup", "enabled"), ("memory", "enable_temporal_weighting"),
                         ("evolution", "enabled")]:
        if type(config[section][key]) is not bool:
            raise ConfigurationError(f"{section}.{key} must be true or false")
    sync = config["evolution"]["user_strategy_sync"]
    if not isinstance(sync, dict) or set(sync) - {"enabled", "mode"}:
        raise ConfigurationError("user_strategy_sync accepts enabled and mode only")
    if type(sync.get("enabled")) is not bool or sync.get("mode") not in {"lightweight", "comprehensive"}:
        raise ConfigurationError("Invalid user_strategy_sync enabled/mode values")
    ds = config["dataset"]
    if ds["name"] not in {f"instructrec-{x}" for x in ("yelp", "books", "goodreads", "movietv")}:
        raise ConfigurationError("Use instructrec-yelp/books/goodreads/movietv")
    if ds["data_format"] != "processed":
        raise ConfigurationError("Run accepts processed data only; preprocess trusted raw data first")
    if config["evolution"].get("enabled"):
        raise ConfigurationError("Global test-driven skill optimization is excluded; use warmup CoT")
    features = config["features"]
    if set(features) - set(FEATURE_DEFAULTS):
        raise ConfigurationError(f"Unknown feature switches: {sorted(set(features) - set(FEATURE_DEFAULTS))}")
    if any(type(v) is not bool for v in features.values()):
        raise ConfigurationError("Feature switches must be YAML true/false values")
    for section, key in [("train", "parallel_workers"), ("train", "warmup_parallel_workers"),
                         ("eval", "candidate_size"), ("memory", "k"), ("memory", "tau"),
                         ("profile", "max_tokens")]:
        value = config[section][key]
        if type(value) is not int or value <= 0:
            raise ConfigurationError(f"{section}.{key} must be a positive integer")
    count = config["eval"].get("n_eval_users")
    if count is not None and (type(count) is not int or count <= 0):
        raise ConfigurationError("eval.n_eval_users must be positive or null (full)")
    rounds = config["warmup"].get("rounds")
    if type(rounds) is not int or rounds < 0:
        raise ConfigurationError("warmup.rounds must be a nonnegative integer")
    if config["train"]["eval_feedback"] not in {"gt", "none", "random"}:
        raise ConfigurationError("train.eval_feedback must be gt, none, or random")
    if config["pruner"]["domain"] not in {"books", "goodreads", "movietv", "yelp"}:
        raise ConfigurationError("pruner.domain must be books/goodreads/movietv/yelp")
    if config["pruner"]["mode"] != "llm_rules":
        raise ConfigurationError("SAGER uses domain-rule pruning")
    if config["reranker"]["mode"] != "llm":
        raise ConfigurationError("The SAGER reference runner uses the LLM reranker")
    for section in (config["llm"],):
        if "api_key" in section:
            raise ConfigurationError("Use api_key_env instead of storing api_key in YAML")


def redact(value):
    """Remove credentials from persisted configuration and status records."""
    if isinstance(value, dict):
        return {k: ("<redacted>" if any(t in k.lower() for t in
                    ("api_key", "password", "authorization", "secret")) and not k.endswith("_env")
                    else redact(v)) for k, v in value.items()}
    if isinstance(value, list):
        return [redact(v) for v in value]
    return value
