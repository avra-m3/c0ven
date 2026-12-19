"""Judge a fixed set of comparisons on one hardware profile. Positive effects mean loss."""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from statistics import mean, median, variance
from typing import Literal, NamedTuple

type Kind = Literal["duration", "throughput", "memory", "acceptance"]
type Regression = Literal["clear", "regressed", "inconclusive"]
type Benefit = Literal["improved", "no meaningful gain", "inconclusive", "not claimed"]
type Correctness = Literal["pass", "fail", "unknown"]


class Ratio(NamedTuple):
    """Native numerator and positive denominator. Acceptance counts give a fraction."""

    numerator: float | None
    denominator: float | None


type Reading = float | Ratio | None


class Block(NamedTuple):
    """Four legs in execution order, in one native unit (acceptance as percent)."""

    a1: Reading
    b1: Reading
    b2: Reading
    a2: Reading


@dataclass(frozen=True)
class Effect:
    """Log cost ratio or acceptance loss in points, absent if any leg has errors."""

    value: float | None
    errors: tuple[str, ...]


def _native(kind: Kind, reading: Reading) -> float:
    if isinstance(reading, Ratio):
        num, den = reading
        if den is None or not math.isfinite(den) or den <= 0:
            raise ValueError("missing or invalid denominator")
        if num is None:
            raise ValueError("missing numerator")
        reading = num / den
        if kind == "acceptance":
            reading *= 100
    if reading is None or not math.isfinite(reading):
        raise ValueError("missing or non-finite value")
    if kind == "acceptance":
        if not 0 <= reading <= 100:
            raise ValueError("acceptance outside 0 to 100 percent")
    elif reading <= 0:
        raise ValueError("non-positive value")
    return reading


def _log_ratio(b: float, a: float) -> float:
    # Swapping arms must negate the effect exactly, even for a reordered control.
    ratio = max(a, b) / min(a, b)
    if not math.isfinite(ratio):
        return math.log(b) - math.log(a)
    return math.log(ratio) if b >= a else -math.log(ratio)


def block_effect(kind: Kind, block: Block) -> Effect:
    """Compare the two arm means of a complete block. Report every invalid leg."""
    values: list[float] = []
    errors: list[str] = []
    for leg, reading in zip(Block._fields, block, strict=True):
        try:
            values.append(_native(kind, reading))
        except ValueError as error:
            errors.append(f"{leg}: {error}")
    if errors:
        return Effect(None, tuple(errors))
    a1, b1, b2, a2 = values
    if kind == "acceptance":
        return Effect(math.fsum((a1, a2, -b1, -b2)) / 2, ())
    loss = (_log_ratio(b1, a1) + _log_ratio(b2, a2)) / 2
    return Effect(-loss if kind == "throughput" else loss, ())


def _tail(t: float, df: int) -> float:
    # Student's upper tail is I_x(a, 1/2)/2, x = df/(df+t²), a = df/2.
    # Expand (1-u)^(-1/2) in the beta integral. All terms are positive,
    # so small tails do not lose precision to subtraction from one.
    a = df / 2
    log_x = -math.log1p(t * t / df)
    x = math.exp(log_x)
    if t < 1:
        # Near the center expand the complementary integral instead, around zero.
        y = t * t / (df + t * t)
        scale = math.sqrt(y) * math.exp(math.lgamma(a + 0.5) - math.lgamma(a) - math.lgamma(0.5))
        term = total = 1.0
        for k in range(1, 100):
            term *= y * ((k - a) / k) * ((k - 0.5) / (k + 0.5))
            total += term
            if abs(term) <= 1e-16:
                return 0.5 - scale * total
        raise ArithmeticError("Student central probability did not converge")
    scale = math.exp(a * log_x + math.lgamma(a + 0.5) - math.lgamma(a + 1) - math.lgamma(0.5))
    term = total = 1.0
    for k in range(1, 1_000_001):
        term *= x * ((k - 0.5) / k) * ((a + k - 1) / (a + k))
        total += term
        if term <= 1e-15 * total * (1 - x):
            return scale * total / 2
    raise ArithmeticError("Student tail did not converge")


def t_critical(df: int, alpha: float) -> float:
    """Upper Student quantile for positive degrees of freedom and tail probability in (0, .5).

    Raise ValueError for invalid arguments, ArithmeticError if the tail cannot be resolved.
    """
    if df < 1 or not 0 < alpha < 0.5:
        raise ValueError("invalid degrees of freedom or tail probability")
    low, high = 0.0, 1.0
    while _tail(high, df) > alpha:
        low, high = high, high * 2
        if not math.isfinite(high * high):
            raise ArithmeticError("Student quantile out of range")
    for _ in range(60):
        mid = (low + high) / 2
        if _tail(mid, df) > alpha:
            low = mid
        else:
            high = mid
    return high


@dataclass(frozen=True)
class Family:
    """Count all planned one-sided bounds, including both directions and missing cases."""

    m: int
    alpha: float = 0.05

    def __post_init__(self) -> None:
        if self.m < 2 or not 0 < self.alpha < 0.5 or self.alpha / self.m == 0:
            raise ValueError("need both directions and a family error probability in (0, .5)")


class Bounds(NamedTuple):
    """Lower and upper one-sided limits in effect units."""

    lower: float
    upper: float


@dataclass(frozen=True)
class Calibration:
    """Independent control blocks for the same metric and hardware profile.

    Variance is the sample variance of log effects or percentage-point differences
    (log units squared or points squared). df is the calibration block count minus one.
    With shared variance, pool as ((n-1)*s² + df*variance)/(n-1+df) for n comparison
    blocks of sample variance s². Use n-1+df degrees of freedom and the comparison
    mean alone. If s² is larger, retain at least the comparison-only interval width.
    """

    variance: float
    df: int
    profile: str


@dataclass(frozen=True)
class Cost:
    """One protected workload, request and metric, named by its plan key.

    Set blocks before sampling. Margin is the largest acceptable loss in effect units.
    None means unapproved. Kind fixes the direction and units. Mark unchanged
    comparisons as controls. Optional calibration must match the observed profile.
    Sample SD below 1e-9 effect units counts as zero and requires calibration.
    """

    kind: Kind
    blocks: int
    margin: float | None
    control: bool = False
    calibration: Calibration | None = None


class Claim(NamedTuple):
    """Primary cost key and minimum useful gain in effect units, None if unapproved."""

    primary: str
    gain: float | None


@dataclass(frozen=True)
class Evidence:
    """All blocks for a cost, with local validation of variability and independence.

    Host and comparison errors invalidate these blocks only. Keep references to
    source records and output differences even for invalid comparisons. Supply
    the observed hardware profile key when using calibration.
    """

    blocks: tuple[Block, ...]
    validated: bool
    host_errors: tuple[str, ...] = ()
    comparison_errors: tuple[str, ...] = ()
    references: tuple[str, ...] = ()
    differences: tuple[str, ...] = ()
    profile: str | None = None


class Arm(NamedTuple):
    """Median and range of all observed valid legs in native units."""

    median: float
    minimum: float
    maximum: float


def _arm(kind: Kind, legs: list[Reading]) -> Arm | None:
    values: list[float] = []
    for leg in legs:
        try:
            values.append(_native(kind, leg))
        except ValueError:
            continue  # The corresponding block carries the leg error.
    return Arm(median(values), min(values), max(values)) if values else None


@dataclass(frozen=True)
class Finding:
    """Per-cost evidence, native arm summaries and block effects in plan order.

    Bounds are absent when inference is invalid. Reasons explain unresolved or
    adverse outcomes. Only the primary metric can have a benefit claim.
    """

    evidence: Evidence
    a: Arm | None
    b: Arm | None
    effects: tuple[Effect, ...]
    bounds: Bounds | None
    regression: Regression
    benefit: Benefit
    reasons: tuple[str, ...]


def _radius(n: int, sample: float, alpha: float, calibration: Calibration | None) -> float:
    df = n - 1
    if calibration is None:
        return t_critical(df, alpha) * math.sqrt(sample / n)
    pooled_df = df + calibration.df
    pooled = (df * sample + calibration.df * calibration.variance) / pooled_df
    radius = t_critical(pooled_df, alpha) * math.sqrt(pooled / n)
    if sample > calibration.variance:
        radius = max(radius, t_critical(df, alpha) * math.sqrt(sample / n))
    return radius


def _bounds(
    cost: Cost, data: Evidence, effects: tuple[Effect, ...], family: Family, errors: list[str]
) -> Bounds | None:
    n = len(effects)
    if n != cost.blocks:
        errors.append(f"expected {cost.blocks} blocks, got {n}")
    if n < 2:
        errors.append("need at least two blocks")
    if not data.validated:
        errors.append("unvalidated block variability or independence")
    calibration = cost.calibration
    if calibration is not None:
        if not math.isfinite(calibration.variance) or calibration.variance <= 0:
            errors.append("invalid calibrated variance")
        if calibration.df < 1:
            errors.append("invalid calibration degrees of freedom")
        if not calibration.profile.strip() or calibration.profile != data.profile:
            errors.append("missing or mismatched calibration profile")
    for index, effect in enumerate(effects, 1):
        errors.extend(f"block {index} {error}" for error in effect.errors)
    if errors:
        return None
    values = [effect.value for effect in effects if effect.value is not None]
    sample = variance(values)
    if math.sqrt(sample) < 1e-9:
        sample = 0.0
        if calibration is None:
            errors.append("zero or near-zero observed variance without calibration")
            return None
    try:
        radius = _radius(n, sample, family.alpha / family.m, calibration)
    except ArithmeticError as error:
        errors.append(str(error))
        return None
    center = mean(values)
    return Bounds(center - radius, center + radius)


def _approved(value: float | None) -> bool:
    return value is not None and math.isfinite(value) and value >= 0


def _compare(cost: Cost, data: Evidence, family: Family, claim: Claim | None) -> Finding:
    reasons = [*data.host_errors, *data.comparison_errors]
    effects = tuple(block_effect(cost.kind, block) for block in data.blocks)
    bounds = _bounds(cost, data, effects, family, reasons)
    regression: Regression = "inconclusive"
    if cost.margin is None or not _approved(cost.margin):
        reasons.append("missing or invalid loss margin")
    elif bounds:
        if bounds.lower > cost.margin:
            regression = "regressed"
            reasons.append("confirmed loss beyond limit")
        elif bounds.upper <= cost.margin:
            regression = "clear"
        else:
            reasons.append("loss limit unresolved")

    benefit: Benefit = "not claimed"
    if claim:
        benefit = "inconclusive"
        if claim.gain is None or not _approved(claim.gain):
            reasons.append("missing or invalid useful gain")
        elif bounds:
            if bounds.upper < -claim.gain:
                if cost.control:
                    benefit = "no meaningful gain"
                    reasons.append("calibration warning: apparent gain on unchanged control")
                else:
                    benefit = "improved"
            elif bounds.lower >= -claim.gain:
                benefit = "no meaningful gain"
                reasons.append("useful gain ruled out")
            else:
                reasons.append("useful gain unresolved")
    a = _arm(cost.kind, [leg for block in data.blocks for leg in (block.a1, block.a2)])
    b = _arm(cost.kind, [leg for block in data.blocks for leg in (block.b1, block.b2)])
    return Finding(data, a, b, effects, bounds, regression, benefit, tuple(reasons))


class HardLimit(NamedTuple):
    """Observed cost and inclusive ceiling in the same units, independent of calibration."""

    observed: float | None
    maximum: float


@dataclass(frozen=True)
class Decision:
    """Independent outcomes and named findings, with all blockers and follow-up actions.

    Success requires complete coverage, passing gates, clear costs and any claimed gain.
    """

    coverage: Literal["complete", "blocked"]
    correctness: Correctness
    regression: Regression
    benefit: Benefit
    findings: Mapping[str, Finding]
    reasons: tuple[str, ...]
    actions: tuple[str, ...]

    @property
    def success(self) -> bool:
        """Whether all required evidence and the objective pass."""
        return (
            self.coverage == "complete"
            and self.correctness == "pass"
            and self.regression == "clear"
            and self.benefit in ("improved", "not claimed")
        )


def judge(
    plan: Mapping[str, Cost],
    evidence: Mapping[str, Evidence],
    family: Family,
    claim: Claim | None,
    *,
    coverage_errors: tuple[str, ...],
    gates: Mapping[str, Correctness],
    required_limits: tuple[str, ...],
    limits: Mapping[str, HardLimit],
) -> Decision:
    """Judge one profile without pooling requests or dropping planned comparisons.

    Supply numerical and safety gates (empty means unknown) and external coverage gaps.
    Declare required limit names before measuring. Check every supplied limit, even
    extra ones. Missing evidence blocks coverage. Raise ValueError for an empty plan,
    an undeclared primary or an undersized bound family.
    """
    if not plan or family.m < 2 * len(plan):
        raise ValueError("plan needs two bounds per cost")
    if claim and claim.primary not in plan:
        raise ValueError("undeclared primary")
    reasons = list(coverage_errors)
    actions = [f"resolve coverage: {error}" for error in coverage_errors]
    blocked = bool(coverage_errors)
    correctness: Correctness = "pass" if gates else "unknown"
    if not gates:
        reasons.append("no correctness gates")
        actions.append("supply correctness gates")
    for name, status in gates.items():
        if status != "pass":
            reasons.append(f"{name}: {status}")
            actions.append(f"investigate gate: {name}")
            if correctness != "fail":
                correctness = status

    outcomes: set[Regression] = set()
    findings: dict[str, Finding] = {}
    for name, cost in plan.items():
        data = evidence.get(name, Evidence((), False))
        result = _compare(cost, data, family, claim if claim and name == claim.primary else None)
        findings[name] = result
        outcomes.add(result.regression)
        reasons.extend(f"{name}: {reason}" for reason in result.reasons)
        if result.reasons:
            actions.append(f"review comparison: {name}")
        if len(data.blocks) != cost.blocks or not data.blocks or any(effect.errors for effect in result.effects):
            blocked = True
    for name in dict.fromkeys((*required_limits, *limits)):
        limit = limits.get(name)
        if (
            limit is None
            or limit.observed is None
            or not math.isfinite(limit.observed)
            or not math.isfinite(limit.maximum)
        ):
            outcomes.add("inconclusive")
            blocked = True
            if name in required_limits and correctness != "fail":
                correctness = "unknown"
            reasons.append(f"{name}: unavailable hard limit or observation")
            actions.append(f"supply hard limit evidence: {name}")
        elif limit.observed > limit.maximum:
            outcomes.add("regressed")
            reasons.append(f"{name}: {limit.observed} exceeds hard limit {limit.maximum}")
            actions.append(f"investigate hard limit: {name}")
    regression: Regression = "clear"
    if "regressed" in outcomes:
        regression = "regressed"
    elif "inconclusive" in outcomes:
        regression = "inconclusive"
    benefit = findings[claim.primary].benefit if claim else "not claimed"
    return Decision(
        "blocked" if blocked else "complete", correctness, regression, benefit, findings, tuple(reasons), tuple(actions)
    )
