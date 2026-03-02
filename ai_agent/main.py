"""
AI Agent Demo - Interactive example.

Usage:
    python -m ai_agent.main                          # Use config.yaml defaults
    python -m ai_agent.main --model gpt-4o           # Override model
    python -m ai_agent.main --provider custom --base-url http://localhost:11434/v1  # Ollama
    python -m ai_agent.main --no-tools               # Chat only, no tools
    python -m ai_agent.main --config my_config.yaml  # Custom config file
"""

from __future__ import annotations

import argparse
import sys

from .agent import Agent
from .config import AppConfig
from .example_tools import create_example_tools


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="AI Agent - Configurable LLM Agent with Tool Calling"
    )
    parser.add_argument(
        "--config", "-c",
        type=str,
        default=None,
        help="Path to YAML config file",
    )
    parser.add_argument(
        "--model", "-m",
        type=str,
        default=None,
        help="LLM model name (e.g., gpt-4o, gpt-4o-mini)",
    )
    parser.add_argument(
        "--provider",
        type=str,
        default=None,
        choices=["openai", "azure_openai", "custom"],
        help="LLM provider",
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default=None,
        help="API key (overrides config & env var)",
    )
    parser.add_argument(
        "--base-url",
        type=str,
        default=None,
        help="Custom API base URL",
    )
    parser.add_argument(
        "--temperature", "-t",
        type=float,
        default=None,
        help="Sampling temperature",
    )
    parser.add_argument(
        "--system-prompt",
        type=str,
        default=None,
        help="Override system prompt",
    )
    parser.add_argument(
        "--no-tools",
        action="store_true",
        help="Disable all tools (chat-only mode)",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable verbose logging",
    )
    parser.add_argument(
        "--query", "-q",
        type=str,
        default=None,
        help="Run a single query instead of interactive mode",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    # Create tools registry
    tools = None if args.no_tools else create_example_tools()

    # Build agent
    agent = Agent(
        config_path=args.config,
        tools=tools,
        model=args.model,
        api_key=args.api_key,
        base_url=args.base_url,
        provider=args.provider,
        temperature=args.temperature,
        system_prompt=args.system_prompt,
    )

    if args.verbose:
        agent.config.agent.verbose = True

    if args.query:
        # Single query mode
        response = agent.run(args.query)
        if not agent.config.agent.stream:
            print(response)
    else:
        # Interactive mode
        agent.interactive()


if __name__ == "__main__":
    main()
