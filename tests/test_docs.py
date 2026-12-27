"""The generated tool reference must match the tool list the server publishes."""

from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _generator():
    spec = importlib.util.spec_from_file_location(
        "generate_tool_reference", ROOT / "scripts" / "generate_tool_reference.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_tool_reference_is_current():
    generator = _generator()
    assert generator.TARGET.read_text(encoding="utf-8") == generator.generate(), (
        "docs/tools.md is out of date. Run: uv run python scripts/generate_tool_reference.py"
    )


def test_tool_reference_covers_every_tool_and_hides_no_placeholder():
    generator = _generator()
    text = generator.generate()
    assert text.count("\n### Arguments\n") == 17
    # A raw "<word>" outside code would be swallowed as an HTML tag when rendered.
    body = text.split("-->", 1)[1]
    assert "<" not in body


def test_published_descriptions_carry_no_docstring_indentation():
    # Python 3.11 and 3.12 keep a docstring's indentation; the server removes it so that
    # every version publishes the same text (and the reference above is reproducible).
    from semanticscholar_mcp import server

    for tool in server.mcp._tool_manager.list_tools():
        lines = tool.description.splitlines()
        assert lines and lines[0] == lines[0].strip()
        assert not [line for line in lines if line.startswith((" ", "\t"))], tool.name
        assert tool.description == tool.description.strip()
