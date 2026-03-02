"""Tool registration and management for the AI Agent."""

from __future__ import annotations

import inspect
import json
from typing import Any, Callable, get_type_hints


class Tool:
    """Represents a callable tool that the agent can invoke."""

    def __init__(
        self,
        name: str,
        description: str,
        func: Callable,
        parameters: dict[str, Any] | None = None,
    ):
        self.name = name
        self.description = description
        self.func = func
        self.parameters = parameters or self._infer_parameters()

    def _infer_parameters(self) -> dict[str, Any]:
        """Infer JSON Schema parameters from function signature."""
        sig = inspect.signature(self.func)
        hints = get_type_hints(self.func)
        
        properties: dict[str, Any] = {}
        required: list[str] = []

        for param_name, param in sig.parameters.items():
            if param_name == "self":
                continue

            param_type = hints.get(param_name, str)
            json_type = _python_type_to_json(param_type)

            prop: dict[str, Any] = {"type": json_type}

            # Extract description from docstring if available
            doc = self.func.__doc__
            if doc:
                for line in doc.split("\n"):
                    stripped = line.strip()
                    if stripped.startswith(f"{param_name}:") or stripped.startswith(f"{param_name} "):
                        desc_part = stripped.split(":", 1)[-1].strip() if ":" in stripped else ""
                        if desc_part:
                            prop["description"] = desc_part

            properties[param_name] = prop

            if param.default is inspect.Parameter.empty:
                required.append(param_name)

        schema: dict[str, Any] = {
            "type": "object",
            "properties": properties,
        }
        if required:
            schema["required"] = required

        return schema

    def to_openai_tool(self) -> dict[str, Any]:
        """Convert to OpenAI function-calling tool format."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }

    def execute(self, **kwargs) -> Any:
        """Execute the tool with given arguments."""
        return self.func(**kwargs)

    def __repr__(self) -> str:
        return f"Tool(name={self.name!r})"


class ToolRegistry:
    """Registry for managing available tools."""

    def __init__(self):
        self._tools: dict[str, Tool] = {}

    def register(
        self,
        func: Callable | None = None,
        *,
        name: str | None = None,
        description: str | None = None,
        parameters: dict[str, Any] | None = None,
    ):
        """
        Register a tool. Can be used as a decorator or called directly.

        Usage as decorator:
            @registry.register
            def my_tool(x: int) -> str:
                '''Description of my_tool.'''
                return str(x)

            @registry.register(name='custom_name', description='Custom desc')
            def another_tool(x: int) -> str:
                return str(x)

        Usage as direct call:
            registry.register(my_function, name='tool_name', description='desc')
        """
        def decorator(fn: Callable) -> Callable:
            tool_name = name or fn.__name__
            tool_desc = description or (fn.__doc__ or "").strip().split("\n")[0] or f"Tool: {tool_name}"
            tool = Tool(
                name=tool_name,
                description=tool_desc,
                func=fn,
                parameters=parameters,
            )
            self._tools[tool_name] = tool
            return fn

        if func is not None:
            # Called as @registry.register without parentheses, or registry.register(fn)
            return decorator(func)
        # Called as @registry.register(...) with arguments
        return decorator

    def unregister(self, name: str) -> None:
        """Remove a tool from the registry."""
        self._tools.pop(name, None)

    def get(self, name: str) -> Tool | None:
        """Get a tool by name."""
        return self._tools.get(name)

    def list_tools(self) -> list[Tool]:
        """List all registered tools."""
        return list(self._tools.values())

    def to_openai_tools(self) -> list[dict[str, Any]]:
        """Convert all tools to OpenAI function-calling format."""
        return [tool.to_openai_tool() for tool in self._tools.values()]

    def execute(self, name: str, arguments: str | dict) -> str:
        """Execute a tool by name with JSON arguments string or dict."""
        tool = self._tools.get(name)
        if not tool:
            return json.dumps({"error": f"Tool '{name}' not found"})

        try:
            if isinstance(arguments, str):
                kwargs = json.loads(arguments)
            else:
                kwargs = arguments
            result = tool.execute(**kwargs)
            return str(result)
        except Exception as e:
            return json.dumps({"error": f"Tool execution failed: {e}"})

    def __len__(self) -> int:
        return len(self._tools)

    def __contains__(self, name: str) -> bool:
        return name in self._tools


def _python_type_to_json(py_type: type) -> str:
    """Map Python type hint to JSON Schema type."""
    mapping = {
        str: "string",
        int: "integer",
        float: "number",
        bool: "boolean",
        list: "array",
        dict: "object",
    }
    origin = getattr(py_type, "__origin__", None)
    if origin is not None:
        return mapping.get(origin, "string")
    return mapping.get(py_type, "string")
