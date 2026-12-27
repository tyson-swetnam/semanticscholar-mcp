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
