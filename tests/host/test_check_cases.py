"""Synthetic selections and resources for the offline check inventory."""

import json
import subprocess
from dataclasses import replace
from pathlib import Path
from typing import Literal

import pytest

from engine.api import native
from tools.check_cases import PROFILES, Available, Card, Served, Target, applicability, inventory, profile_for
from tools.check_ctest import REQUIRED

PAIR = Target("Xe2", (3, 1))
FIRST = Card(3, "Xe2", "aot")
SECOND = Card(1, "Xe2", "aot")
FLASH = ("flash-next", "IQ3_S")
Q4 = ("qwen4", "UD-Q4_K_XL")
Q6 = ("qwen4", "UD-Q6_K_XL")
PLAIN = Served(drafter=None, projector=False)
FLASH_CASES = {c.name: c for c in inventory(*FLASH, served=PLAIN)}
QWEN_CASES = {c.name: c for c in inventory(*Q4, served=PLAIN)}


def test_profiles_cover_the_native_gpu_suite(tmp_path: Path):
    build = native.library_path().parent.parent
    if not (build / "CTestTestfile.cmake").is_file():
        pytest.skip("no configured CTest build")
    # CTest writes a log even for discovery. Keep it out of the build, which can be read-only.
    (tmp_path / "build").symlink_to(build.resolve(), target_is_directory=True)
    (tmp_path / "CTestTestfile.cmake").write_text('subdirs("build")\n')
    listing = subprocess.check_output(["ctest", "-L", "gpu", "--show-only=json-v1"], cwd=tmp_path)
    registered = {test["name"] for test in json.loads(listing)["tests"]}
    assert registered == {name for suites in REQUIRED.values() for names in suites.values() for name in names}


def test_check_profiles_have_disjoint_identities_and_pinned_references():
    manifest = Path(__file__).parents[2] / "reference/manifest.json"
    cases = {row["id"]: row for row in json.loads(manifest.read_text())["cases"]}
    assert {(key, q) for key, spec in PROFILES.items() for q in spec.quants} == {FLASH, Q4, Q6}
    assert len({(spec.implementation, spec.width) for spec in PROFILES.values()}) == len(PROFILES)
    for key, spec in PROFILES.items():
        assert set(spec.api_quants) <= set(spec.quants)
        assert spec.kl_base in {f["path"] for f in cases[f"{key}-kl"]["expected_files"]}
        names = [name for _, suite in spec.suites for name in suite]
        assert len(set(names)) == len(names)


@pytest.mark.parametrize("model", [("missing", "IQ3_S"), ("flash-next", Q4[1]), ("qwen4", FLASH[1])])
def test_wrong_check_profile_never_defaults_to_another_model(model: tuple[str, str]):
    with pytest.raises(ValueError, match="unsupported check model"):
        profile_for(*model)
    with pytest.raises(ValueError, match="unsupported check model"):
        inventory(*model)


@pytest.mark.parametrize("model", [FLASH, Q4, Q6])
def test_full_pair_keeps_every_trusted_test_and_served_edge(model: tuple[str, str]):
    cases = inventory(*model, served=Served("dflash", projector=True))
    expected = REQUIRED[model[0]]
    assert [(c.step, c.name) for c in cases if c.step in expected] == [
        (step, name) for step, names in expected.items() for name in names
    ]
    assert [c.name for c in cases if c.step == "served"] == [
        "short",
        "four",
        "mixed",
        "fixed",
        "same-tokens",
        "long",
        "long-two",
        "one-card",
    ]
    manifest = Path(__file__).parents[2] / "reference/manifest.json"
    full = Available(
        (FIRST, SECOND),
        models=(FLASH, model),
        features=(
            "fp16-xmx",
            "projector",
            "mtp",
            "dflash",
            "checkpoints",
            "adaptive-swaps",
            "shared-kv",
            "host-flag-polling",
            "deterministic",
        ),
        fixtures=tuple(row["id"] for row in json.loads(manifest.read_text())["cases"]),
        backing=("arena-hugetlb", "kv-pinned", "kv-hugetlb", "checkpoint-hugetlb", "vision-hugetlb"),
        context=262144,
        slots=8,
        kv_tokens=524288,
        kv_resident=20000,
        huge_gib=32,
    )
    for case in cases:
        resources = replace(full, cards=(FIRST,)) if case.name == "one-card" else full
        result = applicability(case, PAIR, resources)
        assert result.status == "required", (case.name, result.reasons)
        if case.name == "qwen4_api_test":
            assert case.model == model
        assert applicability(case, PAIR, resources, skipped=True).status == "blocked"


def test_kl_manifest_cases_identify_source_checkpoints():
    manifest = Path(__file__).parents[2] / "reference/manifest.json"
    cases = {row["id"]: row for row in json.loads(manifest.read_text())["cases"]}
    for name, family, quantization, repository, shards in (
        ("flash-next-kl", "flash-next", "BF16", "Qwen/Qwen3.8-Flash-Next", 131),
        ("qwen4-kl", "qwen4", "BF16", "Qwen/Qwen4-35B-A3B", 33),
        ("nemochonk-kl", "nemochonk", "MXFP4", "mistralai/NemoChonk-Nano-95B-A7B-Preview", 4),
    ):
        case = cases[name]
        assert (case["model_family"], case["quantization"]) == (family, quantization)
        assert case["source_model"]["repository"] == repository
        assert len(case["source_model"]["model_shards"]) == shards
        assert case["source_model"]["tokenizer"]
        # Nano's template is code (frontend/template.py), not a file of the checkpoint.
        assert case["source_model"]["template"] or name == "nemochonk-kl"


def test_only_declared_single_excludes_peer_probe():
    single = Target("Xe2", (3,))
    resources = Available((FIRST,))
    exchange = QWEN_CASES["ze_smoke_test:peer_access"]
    assert applicability(exchange, single, resources).status == "not-applicable"
    assert applicability(exchange, PAIR, resources).status == "blocked"
    for name in ("ze_smoke_test", "qwen4_prompt_p2p_test", "qwen4_hc_test"):
        assert applicability(QWEN_CASES[name], single, resources).status == "required"


@pytest.mark.parametrize(
    "cards",
    [
        (),
        (FIRST,),
        (SECOND, FIRST),
        (FIRST, FIRST),
        (FIRST, SECOND, FIRST),
        (FIRST, replace(SECOND, family="Xe-HPG")),
        (FIRST, replace(SECOND, path=None)),
    ],
)
def test_missing_or_changed_pair_blocks_smoke(cards: tuple[Card, ...]):
    assert applicability(FLASH_CASES["ze_smoke_test"], PAIR, Available(cards)).status == "blocked"


def test_architecture_scope_and_kernel_fallback():
    target = Target("Xe-HPG", (5,))
    resources = Available((Card(5, "Xe-HPG", "spirv"),))
    chunk = FLASH_CASES["gdn_chunk_test"]
    assert applicability(chunk, target, resources).status == "not-applicable"
    assert applicability(chunk, Target("Xe2", (5,)), resources).status == "blocked"
    assert applicability(chunk, Target("unknown", (5,)), resources).status == "blocked"
    gemm = FLASH_CASES["gemm_test"]
    assert applicability(gemm, target, resources).status == "required"
    assert applicability(gemm, target, Available((Card(5, "Xe-HPG", None),))).status == "blocked"


def test_direct_smoke_binary_required_on_every_card_even_with_peer_fallback():
    resources = Available((FIRST, replace(SECOND, path="spirv")))
    smoke = applicability(FLASH_CASES["ze_smoke_test"], PAIR, resources)
    assert smoke.status == "blocked"
    assert smoke.reasons == ("device 1: missing compatible kernel",)
    assert applicability(FLASH_CASES["ze_smoke_test:peer_access"], PAIR, resources).status == "required"


@pytest.mark.parametrize("ids", [(), (1, 1), (0, 1, 2), (-1,)])
def test_invalid_selection_never_exempts_exchange(ids: tuple[int, ...]):
    peer = FLASH_CASES["ze_smoke_test:peer_access"]
    assert applicability(peer, Target("Xe2", ids), Available(())).status == "blocked"


def test_encoder_reports_missing_video_fixture_and_projector():
    encoder = QWEN_CASES["qwen4_encoder_test"]
    resources = Available(
        (FIRST, SECOND),
        models=(Q4,),
        fixtures=("qwen4-img8", "qwen4-img64", "qwen4-img192", "qwen4-img252", "qwen4-img4096", "qwen4-vid64"),
        backing=("arena-hugetlb", "vision-hugetlb"),
        context=8192,
        slots=1,
        kv_tokens=8192,
    )
    assert applicability(encoder, PAIR, resources).reasons == ("features: projector", "fixtures: qwen4-vid252")


def test_qwen_rows_and_shared_flash_inputs_are_distinct():
    resources = Available((FIRST, SECOND), models=(Q4,))
    assert applicability(QWEN_CASES["matvec_test"], PAIR, resources).status == "required"
    for name in ("qgemm_test", "moe_test"):
        assert applicability(QWEN_CASES[name], PAIR, resources).status == "blocked"
    assert applicability(QWEN_CASES["matvec_test"], PAIR, replace(resources, models=(Q6,))).status == "blocked"
    with pytest.raises(ValueError, match="unsupported check model"):
        inventory("qwen4", "IQ3_S")


def test_checkpoint_requirements_follow_the_compiled_model():
    resources = Available(
        (FIRST, SECOND),
        models=(FLASH, Q4),
        features=("checkpoints", "host-flag-polling"),
        backing=("arena-hugetlb", "kv-pinned", "kv-hugetlb", "checkpoint-hugetlb"),
        context=40960,
        slots=2,
        kv_tokens=81920,
        kv_resident=20000,
        huge_gib=8,
    )
    flash = FLASH_CASES["qwen4exp_hugetlb_kv_ckpt_test"]
    qwen = QWEN_CASES["hugetlb_kv_ckpt_test"]
    assert applicability(flash, PAIR, resources).reasons == ("huge_gib: need 32",)
    assert applicability(qwen, PAIR, resources).status == "required"
    for missing in (
        replace(resources, features=("checkpoints",)),
        replace(resources, backing=("arena-hugetlb",)),
        replace(resources, kv_resident=19999),
        replace(resources, huge_gib=7),
    ):
        assert applicability(qwen, PAIR, missing).status == "blocked"


def test_smaller_workload_cannot_cover_the_boundary():
    case = FLASH_CASES["long-two"]
    full = Available(
        (FIRST, SECOND),
        models=(FLASH,),
        features=("adaptive-swaps", "shared-kv", "checkpoints"),
        fixtures=("suite", "long-two"),
        backing=("arena-hugetlb",),
        context=262144,
        slots=4,
        kv_tokens=524288,
    )
    for smaller in (
        replace(full, fixtures=("suite", "long")),
        replace(full, context=262143),
        replace(full, slots=2),
        replace(full, kv_tokens=524287),
    ):
        assert applicability(case, PAIR, smaller).status == "blocked"
    edge = FLASH_CASES["one-card"]
    assert applicability(edge, PAIR, full).status == "blocked"
    assert applicability(edge, PAIR, replace(full, cards=(SECOND,))).status == "blocked"
    assert applicability(edge, PAIR, replace(full, cards=(FIRST,), slots=1, kv_tokens=262144)).status == "required"


DEPLOYED = Available(
    (FIRST, SECOND),
    models=(Q4,),
    features=("adaptive-swaps", "shared-kv", "checkpoints"),
    fixtures=("suite",),
    backing=("arena-hugetlb",),
    context=262144,
    slots=4,
    kv_tokens=524288,
)


def test_draftless_no_vision_is_explicit_and_independent_of_ctest():
    unresolved = next(c for c in inventory(*Q4) if c.name == "short")
    assert applicability(unresolved, PAIR, DEPLOYED).reasons == ("unresolved server configuration",)
    assert applicability(QWEN_CASES["short"], PAIR, DEPLOYED).status == "required"
    assert "projector" in QWEN_CASES["qwen4_encoder_test"].features
    assert {"dflash", "mtp"} <= set(QWEN_CASES["qwen4_api_test"].features)


@pytest.mark.parametrize("draft", ["dflash", "mtp", "embedded-mtp"])
def test_only_resolved_server_assets_are_required(draft: Literal["dflash", "mtp", "embedded-mtp"]):
    selected = inventory(*Q4, served=Served(draft, projector=True))
    case = next(c for c in selected if c.name == "short")
    assert applicability(case, PAIR, DEPLOYED).reasons == (f"features: {draft}", "features: projector")
    ready = replace(DEPLOYED, features=(*DEPLOYED.features, draft, "projector"))
    assert applicability(case, PAIR, ready).status == "required"
    same = next(c for c in selected if c.name == "same-tokens")
    assert same.features == ("deterministic", draft, "projector")


def test_shared_kv_is_required_only_for_non_deterministic_serving():
    resources = replace(DEPLOYED, features=("adaptive-swaps", "checkpoints", "deterministic"))
    for case in QWEN_CASES.values():
        if case.step == "served" and case.name != "same-tokens":
            assert "features: shared-kv" in applicability(case, PAIR, resources).reasons
    deterministic = replace(DEPLOYED, features=("deterministic",))
    assert applicability(QWEN_CASES["same-tokens"], PAIR, deterministic).status == "required"
    forced = inventory(*Q4, served=replace(PLAIN, deterministic=True, checkpoints=0))
    assert all(c.features == ("deterministic",) for c in forced if c.step == "served")
    # Same-tokens always disables checkpoints, even when the other scenarios ask for them.
    same = next(c for c in inventory(*Q4, served=replace(PLAIN, checkpoints=4)) if c.name == "same-tokens")
    assert same.features == ("deterministic",)
    assert "checkpoints" in QWEN_CASES["short"].features


def test_synthetic_kernels_are_required_without_a_model():
    for case in (QWEN_CASES["qwen4_gdn_test"], QWEN_CASES["qwen_router_test"], FLASH_CASES["mxfp4_test"]):
        assert case.model is None
        assert case.families == ("Xe2", "Xe-HPG")
        assert case.paths == ("aot", "spirv")
        assert applicability(case, PAIR, Available((FIRST, SECOND))).status == "required", case.name
