"""Minimal end-to-end check that the fixtures and the server fit together."""

import pytest

pytestmark = pytest.mark.anyio


async def test_get_paper_round_trip(client, upstream):
    upstream.reply({"paperId": "a" * 40, "title": "T", "year": 2020})
    result = await client.call_tool("get_paper", {"paper_id": "DOI:10.1000/x"})
    assert not result.is_error
    assert result.structured_content == {"paperId": "a" * 40, "title": "T", "year": 2020}
    assert upstream.last.raw_path == "/graph/v1/paper/DOI:10.1000%2Fx"
    assert upstream.last.headers["x-api-key"] == "test-key"
    assert client.protocol_version == "2026-07-28"
