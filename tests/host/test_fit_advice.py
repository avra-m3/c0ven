"""Replay each advertised option against the same model and budgets."""

import os
from dataclasses import replace
from pathlib import Path

import pytest

from engine.memory_plan import GIB, PlanError, PlanOptions
from engine.process import model_module

_NANO = PlanOptions(cards=2, slots=8, context=131_072, usable_vram=17 * GIB, host_memory=24 * GIB)
_QWEN = PlanOptions(cards=2, slots=4, context=262_144, usable_vram=6 * GIB, host_memory=128 * GIB)


@pytest.mark.parametrize(
    ("arch", "options", "expected"),
    [
        pytest.param("nemochonk", _NANO, "--context 65536", marks=pytest.mark.model),
        pytest.param("nemochonk", replace(_NANO, host_memory=27 * GIB), "--no-draft", marks=pytest.mark.model),
        # At one KV page only the short prompt capture fits alongside the draft layer.
        pytest.param(
            "nemochonk",
            replace(_NANO, slots=1, context=4096, usable_vram=9_186_998_400),
            "--context 4 ",
            marks=pytest.mark.model,
        ),
        ("qwen4exp", replace(_QWEN, usable_vram=9 * GIB), "--slots 2"),
        ("qwen4exp", replace(_QWEN, slots=1, context=4096, usable_vram=int(7.07 * GIB)), "--context 2048"),
        ("qwen4", _QWEN, "--slots 3"),
        ("qwen4", replace(_QWEN, host_memory=None), "--slots 3"),
        ("qwen4", replace(_QWEN, kv_tokens=1_048_576, kv_resident=32768, usable_vram=int(6.7 * GIB)), "--context"),
        ("qwen4", replace(_QWEN, usable_vram=20 * GIB, host_memory=14 * GIB), "--slots 3"),
        ("qwen4", replace(_QWEN, slots=1, context=100, usable_vram=4_447_053_056), "--context 64"),
    ],
)
def test_fit_advice(arch: str, options: PlanOptions, expected: str):
    model = None
    if arch == "nemochonk":
        if not (root := os.environ.get("FLASH_NANO_DIR")):
            pytest.skip("set FLASH_NANO_DIR to the Nano checkpoint directory")
        model = Path(root)
    setup = model_module(arch)
    with pytest.raises(PlanError) as error:
        setup.open_config(model, options, draft=model)
    advice = str(error.value).partition("Options that fit: ")[2].removesuffix("; or a smaller model file.")
    print(arch, options.usable_vram, options.host_memory, options.kv_tokens, advice)
    assert expected in advice
    for suggestion in advice.split("; "):
        draft = model
        match suggestion.split():
            case ["--slots", slots]:
                candidate = replace(options, slots=int(slots))
            case ["--context", context, "(with", "--slots", slots]:
                assert slots == f"{options.slots})"
                candidate = replace(options, context=int(context))
            case ["--checkpoints", count]:
                candidate = replace(options, checkpoints=int(count))
            case ["--no-draft"]:
                candidate = replace(options, draft=False)
                draft = None
            case _:
                pytest.fail(f"unexpected fit advice: {suggestion}")
        setup.open_config(model, candidate, draft=draft)
