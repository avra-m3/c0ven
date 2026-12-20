"""Image cost pairs and identical-binary instrumentation overhead comparisons."""

from __future__ import annotations

from tools.verify_costs import ImageSample, OverheadSample, compare_image_matrix, compare_instrumentation, image_cases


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
            samples.append(ImageSample(case.key, "bin", request_ns=100, load_ns=1_000, cached_tokens=0, finish="stop"))
        else:
            samples.append(
                ImageSample(
                    case.key,
                    "bin",
                    encoder_ns=40 if case.phase == "cold-encode" else 5,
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
    assert not cold.issues


def test_matrix_rejects_missing_pairs_mixed_binaries_and_zero_cache_hit():
    cases = image_cases(("img64",))
    samples = [ImageSample(case.key, "a", request_ns=10) for case in cases if case.kind == "text"]
    report = compare_image_matrix(cases, samples)
    assert any("missing paired sample" in issue for issue in report.issues)
    # A complete pair with different binaries and a zero-token cache hit is invalid.
    pair = [case for case in cases if case.backing == "default" and case.phase == "cache-hit"]
    both = [
        ImageSample(pair[0].key, "a", request_ns=10),
        ImageSample(pair[1].key, "b", encoder_ns=0, request_ns=12, cached_tokens=0),
    ]
    report = compare_image_matrix(pair, both)
    comparison = report.comparisons[0]
    assert "different binaries" in comparison.issues
    assert "cache hit reported zero cached tokens" in comparison.issues
    assert "different binaries in one image comparison" in report.issues
    unknown = compare_image_matrix(pair, [ImageSample(pair[0].key, "a"), ImageSample(pair[1].key, "a")])
    assert unknown.comparisons[0].encoder_ns is None
    assert unknown.comparisons[0].request_delta_ns is None


def test_instrumentation_overhead_requires_same_binary_and_reports_unknown():
    off = OverheadSample("short", "same", False, {"request_ns": (100, 110, 120), "ttft_ns": ()})
    on = OverheadSample("short", "same", True, {"request_ns": (105, 115, 125), "ttft_ns": (5, 6)})
    result = compare_instrumentation(off, on)
    assert result.same_binary
    assert not result.issues
    request = next(delta for delta in result.deltas if delta.metric == "request_ns")
    assert (request.off_median, request.on_median) == (110, 115)
    assert request.off_range == (100, 120)
    assert request.on_range == (105, 125)
    assert request.change_percent is not None
    assert abs(request.change_percent - 100 * (115 / 110 - 1)) < 1e-9
    ttft = next(delta for delta in result.deltas if delta.metric == "ttft_ns")
    assert ttft.off_median is None
    assert ttft.change_percent is None
    bad = compare_instrumentation(off, OverheadSample("short", "other", True, {"request_ns": (1,)}))
    assert not bad.same_binary
    assert "different binaries" in bad.issues
    wrong = compare_instrumentation(off, OverheadSample("other", "same", False, {"request_ns": (1,)}))
    assert "different workloads" in wrong.issues
    assert "on sample has collection disabled" in wrong.issues
