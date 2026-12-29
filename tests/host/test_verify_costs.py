"""Image cost pairs and identical-binary instrumentation overhead comparisons."""

from __future__ import annotations

from tools.verify_costs import ImageSample, OverheadSample, compare_image_matrix, compare_instrumentation, image_cases

HASH = "a" * 64
OTHER = "b" * 64


def test_image_cases_pair_text_and_multimodal_under_each_backing_and_phase():
    cases = image_cases(("img64",))
    assert len(cases) == 12
    assert {case.backing for case in cases} == {"default", "staged"}
    assert {case.phase for case in cases} == {"cold-encode", "repeat-encode", "cache-hit"}
    by_key = {case.key: case for case in cases}
    for case in cases:
        partner = by_key[case.paired]
        assert partner.paired == case.key
        assert partner.kind != case.kind
        assert (partner.backing, partner.phase) == (case.backing, case.phase)
        assert (case.image is None) != (partner.image is None)


def test_matrix_pairs_samples_and_keeps_encoder_and_load_separate():
    cases = image_cases(("img64",))
    samples: list[ImageSample] = []
    for case in cases:
        if case.kind == "text":
            samples.append(
                ImageSample(
                    case.key,
                    HASH,
                    backing=case.backing,
                    phase=case.phase,
                    request_ns=100,
                    load_ns=1_000,
                    cached_tokens=50 if case.phase == "cache-hit" else 0,
                    finish="stop",
                )
            )
        else:
            samples.append(
                ImageSample(
                    case.key,
                    HASH,
                    backing=case.backing,
                    phase=case.phase,
                    encoder_ns=40 if case.phase == "cold-encode" else (0 if case.phase == "cache-hit" else 5),
                    request_ns=170,
                    load_ns=1_100,
                    cached_tokens=50 if case.phase == "cache-hit" else 0,
                    finish="stop",
                )
            )
    report = compare_image_matrix(cases, samples)
    assert not report.issues
    assert len(report.comparisons) == 6
    cold = next(c for c in report.comparisons if c.phase == "cold-encode" and c.backing == "default")
    assert cold is not None
    assert (cold.encoder_ns, cold.request_delta_ns, cold.load_delta_ns, cold.cached_tokens) == (40, 70, 100, 0)
    hit = next(c for c in report.comparisons if c.phase == "cache-hit" and c.backing == "default")
    assert hit.cached_tokens == 50
    assert hit.encoder_ns == 0


def test_matrix_rejects_missing_pairs_mixed_binaries_and_zero_cache_hit():
    cases = image_cases(("img64",))
    samples = [
        ImageSample(case.key, HASH, backing=case.backing, phase=case.phase, request_ns=10, cached_tokens=0)
        for case in cases
        if case.kind == "text"
    ]
    report = compare_image_matrix(cases, samples)
    assert any("missing paired sample" in issue for issue in report.issues)
    # A complete pair with different binaries and a zero-token cache hit is invalid.
    pair = [case for case in cases if case.backing == "default" and case.phase == "cache-hit"]
    both = [
        ImageSample(pair[0].key, HASH, backing="default", phase="cache-hit", request_ns=10, cached_tokens=50),
        ImageSample(
            pair[1].key, OTHER, backing="default", phase="cache-hit", encoder_ns=99, request_ns=12, cached_tokens=0
        ),
    ]
    report = compare_image_matrix(pair, both)
    key = pair[0].key
    assert not report.comparisons
    assert f"{key}: different binaries" in report.issues
    assert f"{key}: multimodal: cache hit reported no cached tokens" in report.issues
    assert f"{key}: cache hit ran the encoder" in report.issues
    assert "different binaries in one image comparison" in report.issues
    unknown = compare_image_matrix(
        pair,
        [
            ImageSample(pair[0].key, HASH, request_ns=10),
            ImageSample(pair[1].key, HASH, request_ns=12),
        ],
    )
    # A blocked pair shows no labels and no time difference; its problems are listed at the top level.
    assert not unknown.comparisons
    assert f"{key}: text: backing not observed" in unknown.issues
    assert f"{key}: multimodal: phase not observed" in unknown.issues
    missing_hash = compare_image_matrix(
        pair,
        [
            ImageSample(pair[0].key, "", backing="default", phase="cache-hit", cached_tokens=50),
            ImageSample(pair[1].key, "", backing="default", phase="cache-hit", cached_tokens=50),
        ],
    )
    assert not missing_hash.comparisons
    assert f"{key}: missing or invalid binary hash" in missing_hash.issues
    count = compare_image_matrix(
        pair,
        [
            ImageSample(pair[0].key, HASH, backing="default", phase="cache-hit", cached_tokens=50, samples=1),
            ImageSample(pair[1].key, HASH, backing="default", phase="cache-hit", cached_tokens=50, samples=2),
        ],
    )
    assert not count.comparisons
    assert f"{key}: sample counts differ (1 != 2)" in count.issues


def test_instrumentation_uses_the_median_of_an_even_sample():
    off = OverheadSample("short", HASH, False, {"request_ns": (10, 12)})
    on = OverheadSample("short", HASH, True, {"request_ns": (11, 13)})
    assert compare_instrumentation(off, on).deltas[0].change_percent == 100 * (12 / 11 - 1)


def test_instrumentation_overhead_requires_same_binary_and_reports_unknown():
    off = OverheadSample("short", HASH, False, {"request_ns": (100, 110, 120)})
    on = OverheadSample("short", HASH, True, {"request_ns": (105, 115, 125)})
    result = compare_instrumentation(off, on)
    assert result.same_binary
    assert not result.issues
    request = next(delta for delta in result.deltas if delta.metric == "request_ns")
    assert (request.off_median, request.on_median) == (110, 115)
    assert request.off_range == (100, 120)
    assert request.on_range == (105, 125)
    assert request.change_percent is not None
    assert abs(request.change_percent - 100 * (115 / 110 - 1)) < 1e-9
    partial = compare_instrumentation(off, OverheadSample("short", HASH, True, {"request_ns": (105,), "ttft_ns": (5,)}))
    assert "ttft_ns: missing samples" in partial.issues
    ttft = next(delta for delta in partial.deltas if delta.metric == "ttft_ns")
    assert ttft.off_median is None
    assert ttft.change_percent is None
    bad = compare_instrumentation(off, OverheadSample("short", OTHER, True, {"request_ns": (1,)}))
    assert not bad.same_binary
    assert "different binaries" in bad.issues
    wrong = compare_instrumentation(off, OverheadSample("other", HASH, False, {"request_ns": (1,)}))
    assert "different workloads" in wrong.issues
    assert "on sample has collection disabled" in wrong.issues
    missing = compare_instrumentation(
        OverheadSample("short", "", False, {"request_ns": (100,)}),
        OverheadSample("short", "", True, {"request_ns": (90, 91, 92, 93, 94)}),
    )
    assert not missing.same_binary
    assert "missing or invalid binary hash" in missing.issues
    assert "request_ns: sample counts differ (1 != 5)" in missing.issues
    assert missing.deltas[0].change_percent is None
