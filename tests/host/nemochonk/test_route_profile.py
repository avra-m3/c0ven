"""Exercise the calibration client's buffering without a serving process."""

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from tools.route_profile_nemochonk import collect


@pytest.fixture
def requests_sent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[bytes]:
    monkeypatch.setenv("CHECK_STREAM_TIMING", "1")
    with patch("tools.check.http.client.HTTPConnection") as connection:
        response = connection.return_value.getresponse.return_value
        response.status = 200
        response.__iter__.return_value = [
            b'data: {"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}]}',
            b'data: {"usage":{"prompt_tokens":12,"completion_tokens":2,"prompt_tokens_details":{"cached_tokens":0}}}',
            b"data: [DONE]",
        ]
        collect(tmp_path)
    return [call.args[2] for call in connection.return_value.request.call_args_list]


def test_calibration_records(tmp_path: Path, requests_sent: list[bytes]):
    assert len(requests_sent) == 10
    records = [json.loads(line) for line in (tmp_path / "calibration.jsonl").read_text().splitlines()]
    assert len(records) == 10
    assert [r["id"] for r in records] == list(json.loads((tmp_path / "inputs.json").read_text()))
