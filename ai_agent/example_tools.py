"""Built-in example tools for the AI Agent."""

from __future__ import annotations

import datetime
import json
import math
import subprocess

from .tools import ToolRegistry


def create_example_tools() -> ToolRegistry:
    """Create a ToolRegistry loaded with useful example tools."""
    registry = ToolRegistry()

    @registry.register(description="Get the current date and time")
    def get_current_time() -> str:
        """Get the current date and time in ISO format."""
        return datetime.datetime.now().isoformat()

    @registry.register(description="Perform a mathematical calculation")
    def calculator(expression: str) -> str:
        """
        Evaluate a mathematical expression safely.

        expression: A mathematical expression to evaluate (e.g., '2 + 3 * 4', 'sqrt(16)', 'pi * 2')
        """
        # Allowed names for safe eval
        safe_dict = {
            "abs": abs,
            "round": round,
            "min": min,
            "max": max,
            "sum": sum,
            "pow": pow,
            "sqrt": math.sqrt,
            "sin": math.sin,
            "cos": math.cos,
            "tan": math.tan,
            "log": math.log,
            "log10": math.log10,
            "pi": math.pi,
            "e": math.e,
            "ceil": math.ceil,
            "floor": math.floor,
        }
        try:
            result = eval(expression, {"__builtins__": {}}, safe_dict)
            return str(result)
        except Exception as e:
            return f"Error evaluating expression: {e}"

    @registry.register(description="Read the contents of a file")
    def read_file(file_path: str) -> str:
        """
        Read and return the contents of a file.

        file_path: Path to the file to read
        """
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                content = f.read()
            if len(content) > 10000:
                return content[:10000] + "\n... [truncated]"
            return content
        except Exception as e:
            return f"Error reading file: {e}"

    @registry.register(description="Write content to a file")
    def write_file(file_path: str, content: str) -> str:
        """
        Write content to a file. Creates the file if it doesn't exist.

        file_path: Path to the file to write
        content: Content to write to the file
        """
        try:
            with open(file_path, "w", encoding="utf-8") as f:
                f.write(content)
            return f"Successfully wrote {len(content)} characters to {file_path}"
        except Exception as e:
            return f"Error writing file: {e}"

    @registry.register(description="List files and directories in a path")
    def list_directory(path: str = ".") -> str:
        """
        List files and directories in the given path.

        path: Directory path to list (default: current directory)
        """
        import os
        try:
            entries = os.listdir(path)
            result = []
            for entry in sorted(entries):
                full_path = os.path.join(path, entry)
                entry_type = "📁" if os.path.isdir(full_path) else "📄"
                result.append(f"{entry_type} {entry}")
            return "\n".join(result) if result else "(empty directory)"
        except Exception as e:
            return f"Error listing directory: {e}"

    @registry.register(description="Execute a shell command and return its output")
    def run_command(command: str) -> str:
        """
        Execute a shell command and return stdout/stderr.

        command: The shell command to execute
        """
        try:
            result = subprocess.run(
                command,
                shell=True,
                capture_output=True,
                text=True,
                timeout=30,
            )
            output = ""
            if result.stdout:
                output += result.stdout
            if result.stderr:
                output += f"\n[stderr]: {result.stderr}"
            return output.strip() or "(no output)"
        except subprocess.TimeoutExpired:
            return "Error: Command timed out after 30 seconds"
        except Exception as e:
            return f"Error executing command: {e}"

    @registry.register(
        description="Search for text in files within a directory",
    )
    def search_files(pattern: str, directory: str = ".", file_extension: str = "") -> str:
        """
        Search for a text pattern in files.

        pattern: Text pattern to search for
        directory: Directory to search in (default: current directory)
        file_extension: Optional file extension filter (e.g., '.py', '.txt')
        """
        import os

        matches = []
        try:
            for root, dirs, files in os.walk(directory):
                # Skip hidden directories
                dirs[:] = [d for d in dirs if not d.startswith(".")]
                for filename in files:
                    if file_extension and not filename.endswith(file_extension):
                        continue
                    filepath = os.path.join(root, filename)
                    try:
                        with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
                            for i, line in enumerate(f, 1):
                                if pattern.lower() in line.lower():
                                    matches.append(f"{filepath}:{i}: {line.strip()}")
                                    if len(matches) >= 50:
                                        matches.append("... (results truncated at 50 matches)")
                                        return "\n".join(matches)
                    except (PermissionError, IsADirectoryError):
                        continue
            return "\n".join(matches) if matches else f"No matches found for '{pattern}'"
        except Exception as e:
            return f"Error searching: {e}"

    return registry
