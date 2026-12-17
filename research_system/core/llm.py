"""Model factory. LLM_PROVIDER selects the backend: "azure" (default) or "nvidia"."""
from __future__ import annotations

import os

from openai import AsyncAzureOpenAI, AsyncOpenAI
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider

# Importing config triggers dotenv loading so env vars are always available
from .config import config as _cfg  # noqa: F401
from .retry import make_http_client

NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"
PROVIDERS = ("azure", "nvidia")


def provider_name() -> str:
    name = (os.environ.get("LLM_PROVIDER") or "azure").strip().lower()
    if name not in PROVIDERS:
        raise RuntimeError(f"Unknown LLM_PROVIDER {name!r}; expected one of {', '.join(PROVIDERS)}.")
    return name


def _azure_deployment() -> str:
    return os.environ.get("AZURE_OPENAI_DEPLOYMENT") or os.environ.get("AZURE_OPENAI_DEPLOYMENT_NAME", "gpt-4o")


def provider_info() -> tuple[str, str]:
    """Return (provider, model) for display / logging."""
    name = provider_name()
    if name == "nvidia":
        return name, os.environ.get("NVIDIA_MODEL", "")
    return name, _azure_deployment()


def is_configured(provider: str | None = None) -> bool:
    name = provider or provider_name()
    if name == "nvidia":
        return bool(os.environ.get("NVIDIA_API_KEY") and os.environ.get("NVIDIA_MODEL"))
    return bool(os.environ.get("AZURE_OPENAI_API_KEY") and os.environ.get("AZURE_OPENAI_ENDPOINT"))


def get_model() -> OpenAIChatModel:
    """Return a pydantic-ai model for the configured provider."""
    if provider_name() == "nvidia":
        api_key = os.environ.get("NVIDIA_API_KEY")
        if not api_key:
            raise RuntimeError("NVIDIA_API_KEY missing.")
        model_name = os.environ.get("NVIDIA_MODEL")
        if not model_name:
            raise RuntimeError("NVIDIA_MODEL missing (it has no default).")
        client = AsyncOpenAI(api_key=api_key, base_url=NVIDIA_BASE_URL,
                             max_retries=0, http_client=make_http_client())
        return OpenAIChatModel(model_name, provider=OpenAIProvider(openai_client=client))

    api_key = os.environ.get("AZURE_OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("AZURE_OPENAI_API_KEY missing.")
    endpoint = os.environ.get("AZURE_OPENAI_ENDPOINT")
    if not endpoint:
        raise RuntimeError("AZURE_OPENAI_ENDPOINT missing.")
    client = AsyncAzureOpenAI(
        api_key=api_key,
        azure_endpoint=endpoint,
        api_version=os.environ.get("AZURE_OPENAI_API_VERSION", "2024-02-01"),
        max_retries=0,
        http_client=make_http_client(),
    )
    return OpenAIChatModel(_azure_deployment(), provider=OpenAIProvider(openai_client=client))
