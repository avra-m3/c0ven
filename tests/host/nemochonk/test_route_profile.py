"""Exercise the calibration client's buffering without a serving process."""

import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from tools.route_profile_nemochonk import collect, convert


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


def test_calibration_inputs(tmp_path: Path, requests_sent: list[bytes]):
    # The original ten HTTP bodies, including the client's greedy streaming settings, in calibration order.
    digest = hashlib.sha256(b"\n".join(requests_sent)).hexdigest()
    assert digest == "86d507352aaa1b6a7a77ed0ca9248478b5fb585d2312ee003202e8a0618a8353"
    saved = hashlib.sha256((tmp_path / "inputs.json").read_bytes()).hexdigest()
    assert saved == "4e72e2fc3f2de55991a04f1cc0d6a88a60ff6e0d0b096d84cbf84f488c6eaf8d"
    (tmp_path / "inputs.json").write_text("{}")
    with pytest.raises(ValueError, match="calibration inputs differ"):
        convert(tmp_path)
