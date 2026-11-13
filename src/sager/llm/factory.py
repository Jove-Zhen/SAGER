"""Construct a provider client from resolved settings."""
import os
from sager.config import ConfigurationError


def create_client(config):
    from sager.llm.client import LLMClient

    provider = config.get("provider", "openai")
    key_env = config.get("api_key_env", "OPENAI_API_KEY")
    key = os.environ.get(key_env)
    if not key:
        raise ConfigurationError(f"Missing credential environment variable: {key_env}")
    endpoint = config.get("base_url") or os.environ.get(config.get("base_url_env", "OPENAI_BASE_URL"))
    if provider == "openai":
        endpoint = endpoint or "https://api.openai.com/v1"
    elif provider != "azure_openai":
        raise ConfigurationError("provider must be openai or azure_openai")
    if not endpoint:
        raise ConfigurationError("Azure requires llm.base_url or the named endpoint environment variable")
    return LLMClient(api_endpoint=endpoint, api_key=key,
                     api_version=config.get("api_version", "2024-08-01-preview"),
                     model=config["model"], provider_name=provider)
