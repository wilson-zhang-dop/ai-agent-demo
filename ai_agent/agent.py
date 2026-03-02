"""Core Agent implementation with ReAct-style tool calling loop."""

from __future__ import annotations

import json
from typing import Any

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel

from .config import AgentConfig, AppConfig, LLMConfig
from .llm import LLMClient
from .tools import ToolRegistry

console = Console()


class Agent:
    """
    Configurable AI Agent with tool-calling capabilities.

    Supports:
    - Multiple LLM providers (OpenAI, Azure, custom compatible APIs)
    - Function/tool calling with automatic iteration
    - Streaming and non-streaming responses
    - Rich terminal output
    """

    def __init__(
        self,
        config: AppConfig | None = None,
        *,
        config_path: str | None = None,
        tools: ToolRegistry | None = None,
        # Convenience overrides
        model: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        provider: str | None = None,
        system_prompt: str | None = None,
        temperature: float | None = None,
    ):
        # Load config
        if config is None:
            config = AppConfig.load(config_path)

        # Apply overrides
        overrides = {
            "llm.model": model,
            "llm.api_key": api_key,
            "llm.base_url": base_url,
            "llm.provider": provider,
            "llm.temperature": temperature,
            "agent.system_prompt": system_prompt,
        }
        self.config = config.override_with_kwargs(**overrides)
        self.tools = tools or ToolRegistry()
        self.llm = LLMClient(self.config.llm)
        self.messages: list[dict[str, Any]] = []

        # Initialize with system prompt
        self._init_system_prompt()

    def _init_system_prompt(self):
        """Set up the system message."""
        self.messages = [
            {"role": "system", "content": self.config.agent.system_prompt}
        ]

    def register_tool(self, func=None, **kwargs):
        """Convenience method to register a tool on this agent."""
        return self.tools.register(func, **kwargs)

    def reset(self):
        """Reset conversation history."""
        self._init_system_prompt()

    def run(self, user_input: str) -> str:
        """
        Run the agent with a user message. Handles the full tool-calling loop.

        Returns the final assistant text response.
        """
        self.messages.append({"role": "user", "content": user_input})

        for iteration in range(self.config.agent.max_iterations):
            if self.config.agent.verbose:
                console.print(f"[dim]Iteration {iteration + 1}[/dim]")

            # Get LLM response
            openai_tools = self.tools.to_openai_tools() if len(self.tools) > 0 else None
            
            if self.config.agent.stream and not openai_tools:
                # Pure text streaming (no tools)
                return self._stream_response()
            
            response = self.llm.chat(
                messages=self.messages,
                tools=openai_tools,
            )

            choice = response.choices[0]
            message = choice.message

            # Append assistant message to history
            assistant_msg: dict[str, Any] = {"role": "assistant"}
            if message.content:
                assistant_msg["content"] = message.content
            if message.tool_calls:
                assistant_msg["tool_calls"] = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments,
                        },
                    }
                    for tc in message.tool_calls
                ]
            self.messages.append(assistant_msg)

            # If no tool calls, we're done
            if not message.tool_calls:
                final_text = message.content or ""
                if self.config.agent.verbose:
                    console.print(Panel(Markdown(final_text), title="Agent Response"))
                return final_text

            # Execute tool calls
            for tool_call in message.tool_calls:
                func_name = tool_call.function.name
                func_args = tool_call.function.arguments

                if self.config.agent.verbose:
                    console.print(
                        f"[bold yellow]🔧 Calling tool:[/bold yellow] {func_name}"
                    )
                    try:
                        console.print_json(func_args)
                    except Exception:
                        console.print(f"  Args: {func_args}")

                result = self.tools.execute(func_name, func_args)

                if self.config.agent.verbose:
                    console.print(f"[bold green]✅ Result:[/bold green] {result[:500]}")

                self.messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": result,
                    }
                )

        # Exhausted max iterations
        return "[Agent reached maximum iterations without final response]"

    def _stream_response(self) -> str:
        """Stream a response and print tokens as they arrive."""
        stream = self.llm.chat_stream(messages=self.messages)
        full_text = ""
        for chunk in stream:
            delta = chunk.choices[0].delta
            if delta.content:
                console.print(delta.content, end="")
                full_text += delta.content
        console.print()  # newline after streaming
        self.messages.append({"role": "assistant", "content": full_text})
        return full_text

    def chat(self, user_input: str) -> str:
        """Alias for run() - more intuitive name for conversational use."""
        return self.run(user_input)

    def interactive(self):
        """Start an interactive chat loop in the terminal."""
        console.print(
            Panel(
                f"[bold]AI Agent[/bold]\n"
                f"Provider: {self.config.llm.provider}\n"
                f"Model: {self.config.llm.model}\n"
                f"Tools: {len(self.tools)} registered\n"
                f"Type 'quit' or 'exit' to stop, 'reset' to clear history.",
                title="🤖 Welcome",
                border_style="blue",
            )
        )

        if len(self.tools) > 0:
            tool_names = [t.name for t in self.tools.list_tools()]
            console.print(f"[dim]Available tools: {', '.join(tool_names)}[/dim]\n")

        while True:
            try:
                user_input = console.input("[bold blue]You:[/bold blue] ").strip()
            except (EOFError, KeyboardInterrupt):
                console.print("\n[dim]Goodbye![/dim]")
                break

            if not user_input:
                continue
            if user_input.lower() in ("quit", "exit"):
                console.print("[dim]Goodbye![/dim]")
                break
            if user_input.lower() == "reset":
                self.reset()
                console.print("[dim]Conversation reset.[/dim]")
                continue

            console.print()
            try:
                response = self.run(user_input)
                if not self.config.agent.stream or len(self.tools) > 0:
                    console.print(Panel(Markdown(response), title="🤖 Agent", border_style="green"))
            except Exception as e:
                console.print(f"[bold red]Error:[/bold red] {e}")
            console.print()
