"""LLM provider abstraction layer."""

from __future__ import annotations

from typing import Any, AsyncIterator, Iterator

from openai import AzureOpenAI, OpenAI
from openai.types.chat import ChatCompletion, ChatCompletionChunk

from .config import LLMConfig


class LLMClient:
    """
    Unified LLM client that wraps OpenAI-compatible APIs.
    
    Supports:
    - OpenAI (default)
    - Azure OpenAI
    - Any OpenAI-compatible API (e.g., vLLM, Ollama, LM Studio, etc.)
    """

    def __init__(self, config: LLMConfig):
        self.config = config
        self._client = self._build_client()

    def _build_client(self) -> OpenAI:
        """Build the appropriate OpenAI client based on provider config."""
        api_key = self.config.get_api_key()
        base_url = self.config.get_base_url()

        if self.config.provider == "azure_openai":
            return AzureOpenAI(
                api_key=api_key,
                api_version=self.config.azure.api_version,
                azure_endpoint=base_url or "",
                azure_deployment=self.config.azure.deployment_name,
            )

        # OpenAI or any compatible provider
        kwargs: dict[str, Any] = {"api_key": api_key}
        if base_url:
            kwargs["base_url"] = base_url
        return OpenAI(**kwargs)

    @property
    def model_name(self) -> str:
        """Get the model name to use for requests."""
        if self.config.provider == "azure_openai" and self.config.azure.deployment_name:
            return self.config.azure.deployment_name
        return self.config.model

    def _generation_params(self) -> dict[str, Any]:
        """Common generation parameters."""
        return {
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
            "top_p": self.config.top_p,
            "frequency_penalty": self.config.frequency_penalty,
            "presence_penalty": self.config.presence_penalty,
        }

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict | None = None,
        **kwargs,
    ) -> ChatCompletion:
        """Send a chat completion request (non-streaming)."""
        request_params: dict[str, Any] = {
            "model": self.model_name,
            "messages": messages,
            **self._generation_params(),
            **kwargs,
        }
        if tools:
            request_params["tools"] = tools
        if tool_choice is not None:
            request_params["tool_choice"] = tool_choice

        return self._client.chat.completions.create(**request_params)

    def chat_stream(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict | None = None,
        **kwargs,
    ) -> Iterator[ChatCompletionChunk]:
        """Send a streaming chat completion request."""
        request_params: dict[str, Any] = {
            "model": self.model_name,
            "messages": messages,
            "stream": True,
            **self._generation_params(),
            **kwargs,
        }
        if tools:
            request_params["tools"] = tools
        if tool_choice is not None:
            request_params["tool_choice"] = tool_choice

        return self._client.chat.completions.create(**request_params)
