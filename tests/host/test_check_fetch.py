"""Exercise the download and offline paths with a small HTTP checkpoint."""

import hashlib
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from tools import check_fetch, fixtures


def test_prepare(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    calls: list[tuple[str, str | None]] = []

    class Server(BaseHTTPRequestHandler):
        def do_GET(self):
            calls.append((self.path, self.headers.get("Range")))
            if self.path == "/weights":
                self.send_response(200)
                body = b"\x02"
            elif self.path == "/head?range=2-3" and self.headers["Range"] == "bytes=2-3":
                self.send_response(206)
                self.send_header("Content-Range", "bytes 2-3/6")
                body = b"\x80\x3f"
            else:
                self.send_error(404)
                return
            self.end_headers()
            self.wfile.write(body)

    def pin(data: bytes) -> dict[str, object]:
        return {"size": len(data), "sha256": hashlib.sha256(data).hexdigest()}

    root = tmp_path / "reference"
    root.mkdir()
    monkeypatch.setattr(fixtures, "REFERENCE", root)
    dest = tmp_path / "models"
    answer = root / "double"
    answer.write_bytes(b"\x06")
    (root / "input").write_bytes(b"\x03")
    case = dict.fromkeys(
        (
            "projector",
            "drafter",
            "tokenizer",
            "template",
            "seed",
            "positions",
            "build_flags",
            "licence",
            "preprocessing",
            "reference_revision",
        )
    )
    row = {
        **case,
        "id": "double",
        "model_family": "multiply",
        "quantization": "u8",
        "input_provenance": "handwritten",
        "reference_implementation": "hand arithmetic",
        "tolerance_source": "exact",
        "model_shards": [{"path": "weights", "dimensions": [1], **pin(b"\x02")}],
        "inputs": [{"path": "input", "dimensions": [1], **pin(b"\x03")}],
        "expected_files": [{"path": "double", "dimensions": [1], **pin(b"\x06")}],
    }
    (root / "manifest.json").write_text(json.dumps({"schema_version": 1, "cases": [row]}))
    tensor = {"shard": "head", "file_range": [2, 4], "bytes": 2, "sha256": hashlib.sha256(b"\x80\x3f").hexdigest()}
    manifest = tmp_path / "flat.json"
    manifest.write_text(json.dumps({"mtp.weight": tensor}))
    with HTTPServer(("127.0.0.1", 0), Server) as server:
        url = f"http://127.0.0.1:{server.server_port}"
        downloads = {
            "files": {"weights": {"url": url + "/weights", **pin(b"\x02")}},
            "mtp": {"qwen4": {"manifest": "flat.json", "base": url, **pin(manifest.read_bytes())}},
        }
        (root / "downloads.json").write_text(json.dumps(downloads))
        monkeypatch.setattr(
            check_fetch, "_DOWNLOADS_SHA256", hashlib.sha256(json.dumps(downloads).encode()).hexdigest()
        )
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        try:
            check_fetch.prepare(dest)
        finally:
            server.shutdown()
            thread.join()
    assert calls == [("/weights", "bytes=0-"), ("/head?range=2-3", "bytes=2-3")]
    assert (dest / "qwen4/mtp/mtp-manifest.json").read_bytes() == manifest.read_bytes()
    assert (dest / "qwen4/mtp/mtp.weight").read_bytes() == b"\x80\x3f"
    check_fetch.prepare(dest, offline=True)
    answer.write_bytes(b"\x05")
    with pytest.raises(ValueError, match="double: wrong sha256"):
        check_fetch.prepare(dest, offline=True)
    (dest / "weights").write_bytes(b"\x04")
    with pytest.raises(ValueError, match="weights: wrong sha256"):
        check_fetch.prepare(dest)
