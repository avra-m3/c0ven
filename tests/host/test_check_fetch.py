"""Exercise the download and offline paths with a small HTTP checkpoint."""

import hashlib
import json
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from tools import check_fetch, fixtures


def test_separate_model_root(tmp_path: Path):
    reference = tmp_path / "reference"
    models = tmp_path / "models"
    reference.mkdir()
    models.mkdir()
    data = json.loads((fixtures.REFERENCE / "manifest.json").read_text())
    cases = [case for case in data["cases"] if case["id"].endswith("-img8")]
    assert {row["id"] for row in cases} == {"flash-next-img8", "qwen4-img8"}
    for row in cases:
        expected = "mmproj-Qwen3.8-Flash-Next-BF16.gguf" if row["id"] == "flash-next-img8" else "qwen4/mmproj-BF16.gguf"
        for role in ("model_shards", "projector"):
            assert [f["path"] for f in row[role]] == [expected]
            item = row[role][0]
            target = models / expected
            target.parent.mkdir(exist_ok=True)
            payload = row["id"].encode()
            target.write_bytes(payload)
            item.update(size=len(payload), sha256=hashlib.sha256(payload).hexdigest())
        for item in row["inputs"] + row["expected_files"]:
            target = reference / item["path"]
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes((fixtures.REFERENCE / item["path"]).read_bytes())
    manifest = reference / "manifest.json"
    manifest.write_text(json.dumps({"schema_version": 1, "cases": cases}))
    cmd = [
        sys.executable,
        "-m",
        "tools.fixtures",
        "verify",
        "--manifest",
        manifest,
        "--root",
        reference,
        "--model-root",
        models,
    ]
    subprocess.run(cmd, check=True)
    flash = "mmproj-Qwen3.8-Flash-Next-BF16.gguf"
    (models / flash).rename(reference / flash)
    result = subprocess.run(cmd, check=False, capture_output=True, text=True)
    assert result.returncode == 7
    assert f"{flash}: missing file" in result.stdout


def test_empty_offline(tmp_path: Path):
    dest = tmp_path / "models"
    with pytest.raises(ValueError, match="missing file"):
        check_fetch.prepare(dest, offline=True)
    assert not dest.exists()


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
        "source_model": None,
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
            "files": {
                name: {"url": url + "/weights", **pin(b"\x02")}
                for name in ("weights", "dflash/model.safetensors", "dflash/config.json")
            },
            "mtp": {"qwen4": {"manifest": "flat.json", "base": url, **pin(manifest.read_bytes())}},
        }
        (root / "downloads.json").write_text(json.dumps(downloads))
        monkeypatch.setattr(fixtures, "_DOWNLOADS_SHA256", hashlib.sha256(json.dumps(downloads).encode()).hexdigest())
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        try:
            check_fetch.prepare(dest)
            head = dest / "qwen4/mtp"
            tensor_path = head / "mtp.weight"
            tensor_path.rename(tmp_path / "saved")
            before = {p: p.stat().st_mtime_ns for p in dest.rglob("*")}
            with pytest.raises(ValueError, match=r"mtp\.weight: missing file"):
                check_fetch.prepare(dest, offline=True)
            assert before == {p: p.stat().st_mtime_ns for p in dest.rglob("*")}
            assert (head / "mtp-manifest.json").exists()
            check_fetch.prepare(dest)
        finally:
            server.shutdown()
            thread.join()
    assert calls == [("/weights", "bytes=0-")] * 3 + [("/head?range=2-3", "bytes=2-3")] * 2
    assert (dest / "qwen4/mtp/mtp-manifest.json").read_bytes() == manifest.read_bytes()
    assert (dest / "qwen4/mtp/mtp.weight").read_bytes() == b"\x80\x3f"
    check_fetch.prepare(dest, offline=True)
    for name in ("dflash/config.json", "dflash/model.safetensors", "qwen4/mtp/mtp.weight"):
        target = dest / name
        original = target.read_bytes()
        target.write_bytes(b"x" * len(original))
        for offline in (True, False):
            with pytest.raises(ValueError, match="sha256") as error:
                check_fetch.prepare(dest, offline=offline)
            assert target.name in str(error.value)
        target.write_bytes(original)
    answer.write_bytes(b"\x05")
    with pytest.raises(ValueError, match="double: wrong sha256"):
        check_fetch.prepare(dest, offline=True)
    (dest / "weights").write_bytes(b"\x04")
    with pytest.raises(ValueError, match="weights: wrong sha256"):
        check_fetch.prepare(dest)
