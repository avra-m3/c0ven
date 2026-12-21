# Saved check extracts

These are inputs to the archive reader, not verification receipts. Times are UTC on
2026-12-21. The short commit IDs in each summary identify the check and its baseline.

- `suites` (06:33:59): the GPU and edge invocations, their CTest result lines and JUnit.
  The API timeout belongs to the edge suite, after a passing GPU suite.
- `lost` (08:02:54): runs 6 and 7. The external lock ended 25:17 after acquisition.
  The wrapper reported exit 137 one second later. Neither fact appears in the check
  output. The last three log lines show A starting `long` and finishing only warm-up.
- `pair` (09:11:35): both quick legs before the old speed stop.
- `rounds` (09:29:21): quick legs 1–8 and the unfinished `long-two` leg 12.
  Legs 9–11 are unrelated to these two checks. Both quick comparisons used identical
  serving code. The saved verdict covers the entire check, not just the quick rounds.

## Extraction rules

Keep whole selected `results.jsonl` records in order, without rounding. Replace response
hashes with `[removed]` so no output can match by hash. Keep request labels and counts,
never request or response bodies. Keep the summary heading and verdict only. Replace
commit subjects and path prefixes with `[removed]`. Omit host snapshots, server logs,
environment, device details and stream events. The two interrupted checks keep only
their last three `check.log` lines.

Keep CTest starts, outcomes, totals, failure lists and the API timeout. Keep JUnit case
order, attributes, labels and failures. Replace the hostname and omitted output with
`[removed]`. Retain only pass lines, card counts, the KL load line, encoder subcases
and the API timeout. JSON whitespace and XML indentation are not significant.

No plan, admission, reservation journal, budget, seals or restart boundaries exist in
these checks. Missing ends show incomplete work, not why a process stopped. Do not
infer a new comparison verdict or resume a verification job from these files.
