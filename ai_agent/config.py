"""Configuration management for AI Agent."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import yaml
from pydantic import BaseModel, Field


class AzureConfig(BaseModel):
    """Azure OpenAI specific configuration."""
    api_version: str = "2024-02-01"
    deployment_name: str = ""
    endpoint: str = ""


class LLMConfig(BaseModel):
    """LLM provider configuration."""
    provider: str = Field(default="openai", description="LLM provider: openai, azure_openai, custom")
    model: str = Field(default="gpt-4o-mini", description="Model name")
    api_key: str = Field(default="", description="API key")
    base_url: str = Field(default="", description="Custom base URL for API")
    azure: AzureConfig = Field(default_factory=AzureConfig)
    temperature: float = 0.7
    max_tokens: int = 4096
    top_p: float = 1.0
    frequency_penalty: float = 0.0
    presence_penalty: float = 0.0

    def get_api_key(self) -> str:
        """Get API key from config or environment variable."""
        if self.api_key:
            return self.api_key
        if self.provider == "azure_openai":
            return os.getenv("AZURE_OPENAI_API_KEY", "")
        return os.getenv("OPENAI_API_KEY", "")

    def get_base_url(self) -> Optional[str]:
        """Get base URL, or None for default."""
        if self.base_url:
            return self.base_url
        if self.provider == "azure_openai":
            return self.azure.endpoint or os.getenv("AZURE_OPENAI_ENDPOINT")
        return os.getenv("LLM_BASE_URL") or None


class AgentConfig(BaseModel):
    """Agent behavior configuration."""
    system_prompt: str = "You are a helpful AI assistant with access to tools."
    max_iterations: int = 10
    stream: bool = True
    verbose: bool = False


class AppConfig(BaseModel):
    """Top-level application configuration."""
    llm: LLMConfig = Field(default_factory=LLMConfig)
    agent: AgentConfig = Field(default_factory=AgentConfig)

    @classmethod
    def load(cls, config_path: str | Path | None = None) -> "AppConfig":
        """
        Load configuration from YAML file.

        Priority:
        1. config_path argument
        2. config.local.yaml (user override)
        3. config.yaml (defaults)
        """
        search_paths = []
        if config_path:
            search_paths.append(Path(config_path))
        search_paths.extend([
            Path("config.local.yaml"),
            Path("config.yaml"),
        ])

        for path in search_paths:
            if path.exists():
                with open(path, "r", encoding="utf-8") as f:
                    data = yaml.safe_load(f) or {}
                config = cls.model_validate(data)
                return config

        # Return defaults if no config file found
        return cls()

    def override_with_kwargs(self, **kwargs) -> "AppConfig":
        """Create a new config with overridden values.
        
        Supports dotted keys like 'llm.model', 'llm.temperature', etc.
        """
        data = self.model_dump()
        for key, value in kwargs.items():
            if value is None:
                continue
            parts = key.split(".")
            target = data
            for part in parts[:-1]:
                target = target.setdefault(part, {})
            target[parts[-1]] = value
        return AppConfig.model_validate(data)
