"""Read-only Python source structure using the standard parser and file approvals."""

import ast
from pathlib import PurePath
from typing import Any

from amane.agent.tools import FileTool, ToolValidationError


class InspectPythonSourceTool(FileTool):
    name = "inspect_python_source"
    description = (
        "Locates Python functions, classes and import statements in one explicitly selected, "
        "authorized source file without importing or executing it."
    )
    parameters_schema = {
        "type": "object",
        "properties": {
            "file_path": {"type": "string", "description": "Authorized absolute path to the selected Python source."},
        },
        "required": ["file_path"],
    }

    def execute(self, arguments: dict[str, Any]) -> list[dict[str, Any]]:
        path = arguments["file_path"]
        if PurePath(path).suffix not in {".py", ".pyi"}:
            raise ToolValidationError("Select one Python source or stub file.")
        source = self.file_access.file(path, max_read_bytes=131072)
        try:
            tree = ast.parse(source)
        except SyntaxError as error:
            # Omit source text from parse errors.
            return [{"kind": "syntax_error", "line": error.lineno, "column": error.offset}]
        except (RecursionError, MemoryError):
            raise ToolValidationError("The selected source is too complex to inspect.") from None

        entries = []
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                kind = "class" if isinstance(node, ast.ClassDef) else "function"
                entries.append({"kind": kind, "name": node.name, "line": node.lineno})
            elif isinstance(node, ast.ImportFrom):
                entries.append({"kind": "import", "name": "." * node.level + (node.module or ""), "line": node.lineno})
            elif isinstance(node, ast.Import):
                entries.extend({"kind": "import", "name": alias.name, "line": node.lineno} for alias in node.names)
        return sorted(entries, key=lambda item: item["line"])[:50]
