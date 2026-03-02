"""
Quick-start example: Programmatic usage of the AI Agent.

Shows how to create an agent with custom tools entirely in code,
without relying on config files.
"""

from ai_agent.agent import Agent
from ai_agent.config import AppConfig, LLMConfig, AgentConfig
from ai_agent.tools import ToolRegistry


def main():
    # -----------------------------------------------------------
    # 1. Build config programmatically (no YAML needed)
    # -----------------------------------------------------------
    config = AppConfig(
        llm=LLMConfig(
            provider="openai",        # "openai" | "azure_openai" | "custom"
            model="gpt-4o-mini",      # Any model name
            # api_key="sk-...",       # Or set OPENAI_API_KEY env var
            # base_url="http://localhost:11434/v1",  # For Ollama / vLLM / etc.
            temperature=0.7,
        ),
        agent=AgentConfig(
            system_prompt="You are a helpful coding assistant. Use tools when needed.",
            max_iterations=5,
            stream=True,
            verbose=True,
        ),
    )

    # -----------------------------------------------------------
    # 2. Register custom tools
    # -----------------------------------------------------------
    tools = ToolRegistry()

    @tools.register(description="Add two numbers together")
    def add(a: float, b: float) -> str:
        """Add two numbers and return the result."""
        return str(a + b)

    @tools.register(description="Convert text to uppercase")
    def to_upper(text: str) -> str:
        """Convert the given text to uppercase."""
        return text.upper()

    @tools.register(
        name="word_count",
        description="Count the number of words in a text",
    )
    def count_words(text: str) -> str:
        """Count words in text."""
        return str(len(text.split()))

    # -----------------------------------------------------------
    # 3. Create agent and run
    # -----------------------------------------------------------
    agent = Agent(config=config, tools=tools)

    # Single query
    response = agent.run("What is 123.45 + 678.90? Then convert the result to uppercase text.")
    print(f"\nFinal response: {response}")

    # Or start interactive mode:
    # agent.interactive()


if __name__ == "__main__":
    main()
