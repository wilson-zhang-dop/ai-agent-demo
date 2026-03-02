"""
Example: Using different LLM providers.

Demonstrates how to configure the agent for:
1. OpenAI (default)
2. Azure OpenAI
3. Custom/compatible APIs (Ollama, vLLM, LM Studio, etc.)
"""

from ai_agent.agent import Agent
from ai_agent.config import AppConfig, LLMConfig, AgentConfig, AzureConfig
from ai_agent.example_tools import create_example_tools


def openai_example():
    """Standard OpenAI usage."""
    agent = Agent(
        model="gpt-4o",
        # api_key="sk-...",  # Or set OPENAI_API_KEY env var
        system_prompt="You are a helpful assistant.",
        tools=create_example_tools(),
    )
    response = agent.chat("What time is it?")
    print(f"OpenAI: {response}")


def azure_example():
    """Azure OpenAI usage."""
    config = AppConfig(
        llm=LLMConfig(
            provider="azure_openai",
            azure=AzureConfig(
                api_version="2024-02-01",
                deployment_name="my-gpt4-deployment",
                endpoint="https://my-resource.openai.azure.com/",
            ),
            # api_key="...",  # Or set AZURE_OPENAI_API_KEY env var
            temperature=0.5,
        ),
    )
    agent = Agent(config=config, tools=create_example_tools())
    response = agent.chat("List files in the current directory.")
    print(f"Azure: {response}")


def ollama_example():
    """Use Ollama (local LLM) via OpenAI-compatible API."""
    agent = Agent(
        provider="custom",
        model="llama3.2",
        base_url="http://localhost:11434/v1",
        api_key="ollama",  # Ollama doesn't need a real key
        system_prompt="You are a helpful local AI assistant.",
        tools=create_example_tools(),
    )
    response = agent.chat("Hello! What can you do?")
    print(f"Ollama: {response}")


def vllm_example():
    """Use vLLM server via OpenAI-compatible API."""
    agent = Agent(
        provider="custom",
        model="meta-llama/Llama-3-8b-chat-hf",
        base_url="http://localhost:8000/v1",
        api_key="unused",
        temperature=0.3,
    )
    response = agent.chat("Explain quantum computing in one sentence.")
    print(f"vLLM: {response}")


if __name__ == "__main__":
    # Run whichever example matches your setup:
    openai_example()
    # azure_example()
    # ollama_example()
    # vllm_example()
