"""Qwen-family backbone weights use the native upload, and keep the reference expert budget."""

from dataclasses import replace

import pytest

from engine.models.qwen4 import setup as qwen4
from engine.models.qwen4.tensors import split_of, table_of
from engine.models.qwen4exp import setup as flash_next
from engine.models.qwen4exp.memory import model_memory
from engine.models.qwen4exp.tensors import Category
from engine.models.qwen_family import bytes_per_card
from tests.helpers import plan_options


@pytest.mark.parametrize(
    ("family", "cards", "weights", "expert_budget"),
    [
        ("qwen4", 1, 2_719_805_952, 15_097_941_504),
        ("qwen4", 2, 1_758_860_032, 16_280_587_520),
        ("flash_next", 1, 4_176_540_160, 12_403_256_832),
        ("flash_next", 2, 2_845_525_248, 16_553_391_094),
    ],
)
def test_reference_weights_and_expert_budget(family: str, cards: int, weights: int, expert_budget: int):
    options = plan_options(cards=cards, slots=4, context=262_144, kv_tokens=524_288)
    if family == "qwen4":
        _, plan = qwen4.open_config(None, options)
    else:
        plan = flash_next.memory_plan(flash_next.table_of(None, None), options, None, served=True)
    assert plan.card_weights == (weights,) * cards
    assert plan.card_free == (expert_budget,) * cards


@pytest.mark.parametrize(
    ("name", "byte_counts"),
    [
        ("blk.0.hc_attn_down_inject.weight", (4_259_840, 4_259_840)),
        ("blk.0.hc_attn_up.weight", (4_194_304, 4_194_304)),
        ("blk.0.ssm_beta_alpha.weight", (262_144, 131_072)),
        ("blk.0.ffn_gate_inp.weight", (1_048_576, 1_048_576)),
        ("blk.1.ple_conv1d.weight", (131_072, 131_072)),
        ("token_embd.weight", (0, 0)),
    ],
)
def test_qwen4_tensor_uploads(name: str, byte_counts: tuple[int, int]):
    tensor = table_of(None, None).by_name()[name]
    assert (bytes_per_card(tensor, 1, split_of), bytes_per_card(tensor, 2, split_of)) == byte_counts


def test_indexer_upload_uses_bf16_even_for_another_file_type():
    reference = next(t for t in table_of(None, None).tensors if t.name.endswith(".indexer.k_proj.weight"))
    f32 = replace(reference, type_name="F32", ggml_type=0, nbytes=reference.nbytes * 2)
    assert bytes_per_card(f32, 2, split_of) == reference.nbytes


@pytest.mark.parametrize("family", ["qwen4", "flash_next"])
@pytest.mark.parametrize("count", [383, 513])
def test_router_width_follows_checkpoint(family: str, count: int, monkeypatch: pytest.MonkeyPatch):
    setup = qwen4 if family == "qwen4" else flash_next
    table = setup.table_of(None, None)
    options = plan_options(context=4096, slots=1)
    _, original = setup.open_config(None, options)
    field = "qwen4exp.expert_count"
    changed = replace(table, fields={**table.fields, field: count})

    def current(*_: object):
        return changed

    monkeypatch.setattr(setup, "table_of", current)
    with pytest.raises(ValueError, match="expert_count"):
        setup.open_config(None, options)
    tensors = tuple(
        replace(t, shape=(*t.shape[:-1], count), nbytes=t.nbytes // table.experts_per_layer * count)
        if t.category is Category.EXPERTS or t.name.endswith(".ffn_gate_inp.weight")
        else t
        for t in table.tensors
    )
    changed = replace(changed, tensors=tensors)
    _, planned = setup.open_config(None, options)
    assert planned.experts_total == count * table.layers
    assert planned.expert_bytes == original.expert_bytes


@pytest.mark.parametrize("count", [0, 9, 11.0, True, 2**32])
def test_invalid_mtp_router_rejected_before_memory_planning(count: int):
    with pytest.raises(ValueError, match="expert_count"):
        model_memory(flash_next.table_of(None, None), draft_shapes={"mtp.layers.0.mlp.gate.weight": (count, 2560)})
