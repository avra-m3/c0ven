"""Offline prerequisites for the trusted check inventory. Eligibility says nothing about execution."""

from dataclasses import dataclass, replace
from typing import Literal

_FAMILIES = ("Xe2", "Xe-HPG")
_SHARED = """ze_smoke moe step_rows topk gemm qgemm swiglu_limit dflash_attn attn yarn_kernel kv16 qwen_router"""
_FLASH = """matvec gdn_chunk qwen4exp_hugetlb_kv_ckpt batch event_batch pack mtp_provider_gpu
            dflash_provider_gpu dflash kl mxfp4 nemochonk_kernels pixtral_gpu"""
_QWEN = """qwen4_gdn qwen4_features qwen4_hc qwen4_prompt_p2p qwen4_qsa_selection qwen4_gdn_chunk
           qwen4_dflash_provider_gpu qwen4_dflash qwen4_mtp_provider_gpu qwen4_kl hugetlb_kv_ckpt"""


def _suite(step: str, stems: str) -> tuple[str, tuple[str, ...]]:
    return step, tuple(f"{stem}_test" for stem in stems.split())


@dataclass(frozen=True)
class Profile:
    """Pinned check inputs. Implementation and width identify the GGUF; prefix locates assets in downloads.json.
    Quants name supported shards, api_quants those with greedy tokens. Suites pair each step with ordered CTests.
    The KL base is relative to the reference root, or the checkout when bundled.
    """

    implementation: str
    width: int
    prefix: str
    quants: tuple[str, ...]
    api_quants: tuple[str, ...]
    suites: tuple[tuple[str, tuple[str, ...]], ...]
    kl_base: str
    bundled: bool


PROFILES = {
    "flash-next": Profile(
        "qwen4exp",
        2560,
        "",
        ("IQ3_S",),
        ("IQ3_S",),
        (_suite("gpu", f"{_SHARED} {_FLASH}"), _suite("edges", "api vision encoder")),
        "kl-base-bf16.bin",
        bundled=False,
    ),
    "qwen4": Profile(
        "qwen4",
        2048,
        "qwen4/",
        ("UD-Q4_K_XL", "UD-Q6_K_XL"),
        ("UD-Q4_K_XL", "UD-Q6_K_XL"),
        (_suite("gpu", f"{_SHARED} {_QWEN}"), _suite("matvec", "matvec"), _suite("edges", "qwen4_api qwen4_encoder")),
        "qwen4-kl-base-bf16.bin",
        bundled=True,
    ),
}


def profile_for(name: str, quantization: str | None = None) -> Profile:
    """Look up a check profile. Raise ValueError for an unknown name or an unsupported quantization."""
    profile = PROFILES.get(name)
    if not profile or (quantization is not None and quantization not in profile.quants):
        raise ValueError(f"unsupported check model: {name} {quantization or ''}".rstrip())
    return profile


@dataclass(frozen=True)
class Served:
    """Native server choices after model discovery and engine flags. None for drafter means draftless;
    mtp means flat tensors, embedded-mtp the model's own head. Projector means a vision file was selected.
    Deterministic forces that mode on every scenario. Checkpoints overrides the runner's slot checkpoint count.
    """

    drafter: Literal["dflash", "mtp", "embedded-mtp"] | None
    projector: bool
    deterministic: bool = False
    checkpoints: int | None = None

    def features(self, *, same_tokens: bool = False) -> tuple[str, ...]:
        """Required capabilities and selected assets, with the same-tokens defaults when requested."""
        features = ["deterministic"] if self.deterministic or same_tokens else ["adaptive-swaps", "shared-kv"]
        # The same-tokens runner always turns checkpoints off, whatever the other configuration says.
        checkpoints = not same_tokens and (self.checkpoints is None or self.checkpoints > 0)
        if checkpoints:
            features.append("checkpoints")
        if self.drafter:
            features.append(self.drafter)
        if self.projector:
            features.append("projector")
        return tuple(features)


@dataclass(frozen=True)
class Case:
    """Step and name identify a check. Model is the exact (profile, quant) input, absent for synthetic kernels.
    Families and kernel paths are alternatives. Devices refers to the frozen selection or its first member.
    Features, manifest fixture IDs and backing modes are all required. Context and resident KV are per slot,
    KV budget is total (all in tokens); zero means unused. Huge-page floor is free reserved GiB.
    A blocker is a gap in the check itself that more resources cannot fill.
    """

    step: str
    name: str
    model: tuple[str, str] | None = None
    families: tuple[str, ...] = _FAMILIES
    paths: tuple[str, ...] = ("aot", "spirv")
    devices: Literal["selected", "pair", "first"] = "selected"
    features: tuple[str, ...] = ()
    fixtures: tuple[str, ...] = ()
    backing: tuple[str, ...] = ()
    context: int = 0
    slots: int = 0
    kv_tokens: int = 0
    kv_resident: int = 0
    huge_gib: int = 0
    blocker: str | None = None


@dataclass(frozen=True)
class Target:
    """Declared architecture and ordered visible ordinals before checking availability."""

    family: str
    ordinals: tuple[int, ...]


@dataclass(frozen=True)
class Card:
    """Visible ordinal, observed architecture and usable kernel path for this case on this card.
    Use the direct binary for smoke. For Library calls report the selected route: a matching binary or
    family-specific SPIR-V with its build options. None means unknown.
    """

    ordinal: int
    family: str
    path: str | None


@dataclass(frozen=True)
class Available:
    """Resources for one invocation: ordered selected cards, verified (profile, quant) pairs, features
    available for this case's model (including verified drafter and projector assets), verified manifest IDs,
    backing modes and simultaneous limits in Case units. Missing resources block the case.
    """

    cards: tuple[Card, ...]
    models: tuple[tuple[str, str], ...] = ()
    features: tuple[str, ...] = ()
    fixtures: tuple[str, ...] = ()
    backing: tuple[str, ...] = ()
    context: int = 0
    slots: int = 0
    kv_tokens: int = 0
    kv_resident: int = 0
    huge_gib: int = 0


@dataclass(frozen=True)
class Applicability:
    """Required means eligible, blocked is still mandatory. Reasons name unmet requirements."""

    status: Literal["required", "blocked", "not-applicable"]
    reasons: tuple[str, ...] = ()


def applicability(case: Case, target: Target, available: Available, *, skipped: bool = False) -> Applicability:
    """Check one case against its declared target and invocation resources. A reported skip blocks required work.
    Unsupported targets block; only the declaration can put a case outside scope.
    """
    ids = target.ordinals
    if target.family not in _FAMILIES:
        return Applicability("blocked", ("unsupported architecture",))
    if len(ids) not in (1, 2) or len(set(ids)) != len(ids) or any(type(i) is not int or i < 0 for i in ids):
        return Applicability("blocked", ("invalid device selection",))
    if case.devices == "pair" and len(ids) == 1:
        return Applicability("not-applicable", ("requires two devices",))
    if target.family not in case.families:
        return Applicability("not-applicable", ("requires " + " or ".join(case.families),))

    gaps: list[str] = []
    if case.blocker:
        gaps.append(case.blocker)
    expected = ids[:1] if case.devices == "first" else ids
    if tuple(c.ordinal for c in available.cards) != expected:
        gaps.append(f"expected devices {expected}")
    for card in available.cards:
        if card.family != target.family:
            gaps.append(f"device {card.ordinal}: expected {target.family}")
        if card.path not in case.paths:
            gaps.append(f"device {card.ordinal}: missing compatible kernel")
    if case.model and case.model not in available.models:
        gaps.append("model: " + " ".join(case.model))
    for field in ("features", "fixtures", "backing"):
        gaps.extend(f"{field}: {item}" for item in getattr(case, field) if item not in getattr(available, field))
    for field in ("context", "slots", "kv_tokens", "kv_resident", "huge_gib"):
        if getattr(available, field) < getattr(case, field):
            gaps.append(f"{field}: need {getattr(case, field)}")
    if skipped:
        gaps.append("required case skipped")
    return Applicability("blocked", tuple(gaps)) if gaps else Applicability("required")


_SYNTHETIC = {
    "step_rows",
    "topk",
    "gemm",
    "swiglu_limit",
    "dflash_attn",
    "attn",
    "yarn_kernel",
    "kv16",
    "qwen_router",
    "vision",
    "mxfp4",
    "nemochonk_kernels",
    "pixtral_gpu",
    "qwen4_features",
    "qwen4_hc",
    "qwen4_gdn",
    "qwen4_prompt_p2p",
    "qwen4_qsa_selection",
    "qwen4_gdn_chunk",
}


def _ctest(step: str, name: str, model: tuple[str, str]) -> Case:
    stem = name.removesuffix("_test")
    case = Case(step, name)
    if stem == "ze_smoke":
        # ze_smoke_test.cpp opens <ip>/smoke.bin directly. Only its peer probe uses ze::Library.
        return replace(case, paths=("aot",))
    if stem in _SYNTHETIC:
        return case
    if stem == "gdn_chunk":
        return replace(case, families=("Xe2",), features=("fp16-xmx",))
    if stem in ("moe", "qgemm"):
        return replace(case, model=("flash-next", "IQ3_S"))
    if stem == "matvec":
        return replace(case, model=model)

    profile, _ = model
    qwen = profile == "qwen4"
    stem = stem.removeprefix("qwen4_").removeprefix("qwen4exp_")

    def load(context: int, slots: int, *features: str, fixtures: tuple[str, ...] = ()) -> Case:
        return replace(
            case,
            model=model,
            features=features,
            fixtures=fixtures,
            context=context,
            slots=slots,
            kv_tokens=context * slots,
            backing=("arena-hugetlb",),
        )

    match stem:
        case "batch" | "event_batch":
            return load(1024, 8, fixtures=("suite",))
        case "pack":
            return load(16384, 4, "projector", fixtures=("suite",))
        case "dflash":
            return load(4096, 2, "dflash", fixtures=("suite",))
        case "dflash_provider_gpu":
            return load(256, 2, "dflash")
        case "mtp_provider_gpu":
            return load(256, 2, "mtp")
        case "kl":
            return load(4096, 1, fixtures=(f"{profile}-kl",))
        case "api":
            # The final shared-KV open is larger than the initial 1024-token open.
            api = load(65536, 2, "mtp", "dflash", "checkpoints", "shared-kv")
            if model[1] not in profile_for(profile).api_quants:
                return replace(api, blocker=f"api_test.c has no greedy reference for {model[1]}")
            return api
        case "encoder":
            images = ("img8", "img64", "img192", "img252", "img4096", "vid64", "vid252")
            encoder = load(8192, 1, "projector", fixtures=tuple(f"{profile}-{image}" for image in images))
            return replace(encoder, backing=(*encoder.backing, "vision-hugetlb")) if qwen else encoder
        case "hugetlb_kv_ckpt":
            return replace(
                load(40960, 2, "host-flag-polling", "checkpoints"),
                kv_resident=20000,
                backing=("arena-hugetlb", "kv-pinned", "kv-hugetlb", "checkpoint-hugetlb"),
                huge_gib=8 if qwen else 32,
            )
        case _:
            raise ValueError(f"no requirements for {name}")


def inventory(profile: str, quantization: str, *, served: Served | None = None) -> tuple[Case, ...]:
    """Return CTest, smoke peer subcase and served requirements for a pinned profile and quant.
    Supply resolved server choices or served cases block. Sizes follow check.CONFIGS; validate size overrides
    separately. Raise ValueError for unknown models or an unclassified trusted test.
    """
    spec = profile_for(profile, quantization)
    model = (profile, quantization)
    tests = tuple(_ctest(step, name, model) for step, names in spec.suites for name in names)
    # The smoke probe needs a pair. Neither a positive peer result nor a second device is needed for smoke itself.
    peer = Case("subcase", "ze_smoke_test:peer_access", devices="pair")
    deployed = Case(
        "served",
        "short",
        model,
        features=served.features() if served else (),
        fixtures=("suite",),
        backing=("arena-hugetlb",),
        context=262144,
        slots=4,
        kv_tokens=524288,
        blocker=None if served else "unresolved server configuration",
    )
    one = replace(deployed, slots=1, kv_tokens=262144)
    return (
        *tests,
        peer,
        deployed,
        replace(deployed, name="four"),
        replace(deployed, name="mixed"),
        replace(deployed, name="fixed"),
        replace(deployed, name="same-tokens", features=served.features(same_tokens=True) if served else ()),
        replace(one, name="long", fixtures=("suite", "long")),
        replace(deployed, name="long-two", fixtures=("suite", "long-two")),
        replace(one, name="one-card", devices="first"),
    )
