"""A split GGUF's file names."""

from __future__ import annotations

from pathlib import Path

import pytest

from engine.gguf_files import first_shard, prediction_blocks, shard_paths


def test_any_shard_names_the_first():
    assert first_shard(Path("/m/x-00004-of-00006.gguf")) == Path("/m/x-00001-of-00006.gguf")
    assert first_shard(Path("/m/x-00001-of-00006.gguf")) == Path("/m/x-00001-of-00006.gguf")
    assert first_shard(Path("/m/one.gguf")) == Path("/m/one.gguf")


def test_any_shard_names_them_all():
    shard = Path("/m/x-00002-of-00002.gguf")
    assert [p.name for p in shard_paths(shard)] == [
        "x-00001-of-00002.gguf",
        "x-00002-of-00002.gguf",
    ]
    assert shard_paths(Path("/m/one.gguf")) == (Path("/m/one.gguf"),)


def test_prediction_blocks_use_the_architecture_of_the_file():
    fields: dict[str, object] = {"general.architecture": "example", "example.block_count": 8}
    assert not prediction_blocks(fields)
    assert prediction_blocks({**fields, "example.nextn_predict_layers": 2}) == range(6, 8)
    for invalid in (-1, 8, 9, True, "1"):
        with pytest.raises(ValueError, match="invalid example"):
            prediction_blocks({**fields, "example.nextn_predict_layers": invalid})
    with pytest.raises(ValueError, match="block_count"):
        prediction_blocks({**fields, "example.block_count": 2**32, "example.nextn_predict_layers": 1})
