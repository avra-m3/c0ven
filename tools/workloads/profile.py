"""Provider-reported rounds and ordered event spans. No replay content enters this query."""

from pathlib import Path
from typing import Any

import duckdb


def providers(db: duckdb.DuckDBPyConnection, cache: Path) -> dict[str, Any]:
    """Summarize TraceLab Parquet tables in cache by provider. Uses a temporary table on db; SQL errors propagate."""
    db.execute(
        """
        create or replace temp table invocations as
        with calls as (
            select round_pk, count(*) as tools, max(tool_wall_latency_ms) as longest_tool_ms,
                   countif(is_error) as errors, count(is_error) as known_errors
            from read_parquet(?) group by round_pk
        ), events as (
            select round_pk, first(timestamp order by event_index) as start_at,
                   last(timestamp order by event_index) as end_at
            from read_parquet(?) group by round_pk
        )
        select provider, session_id, round_index, round_pk, input_tokens_total, prefix_tokens,
               newly_append_tokens, output_tokens, coalesce(tools,0) as tools, errors, known_errors, longest_tool_ms,
               epoch_ms(end_at - start_at) as span_ms, start_at, end_at
        from read_parquet(?) left join calls using(round_pk) left join events using(round_pk)
    """,
        [str(cache / f"{name}.parquet") for name in ("tool_calls", "timing_events", "rounds")],
    )
    fields = (
        "input_tokens_total",
        "prefix_tokens",
        "newly_append_tokens",
        "output_tokens",
        "tools",
        "span_ms",
        "longest_tool_ms",
    )
    summaries = ", ".join(f"count({key}), quantile_disc({key}, [0.5,0.9])" for key in fields)
    result: dict[str, Any] = {}
    for provider, rounds, multi, calls, known_errors, errors, *values in db.execute(f"""
        select provider,count(*),countif(tools>1),sum(tools),sum(known_errors),sum(errors),{summaries}
        from invocations group by provider
        order by provider
    """).fetchall():
        result[provider] = {
            "rounds": rounds,
            "multi_call_rounds": multi,
            "calls": calls,
            "calls_with_known_status": known_errors,
            "reported_tool_errors": errors,
            **{key: {"known": values[2 * i], "p50_p90": values[2 * i + 1]} for i, key in enumerate(fields)},
        }
    for provider, sessions, with_tools, sizes, span, gap, known in db.execute("""
        with ordered as (
            select *, epoch_ms(start_at - lag(end_at) over (
                partition by provider,session_id order by round_index,round_pk)) as gap_ms
            from invocations
        ), tasks as (
            select provider, session_id, count(*) as turns, bool_or(tools>0) as used,
                   sum(span_ms) as observed_ms, median(gap_ms) as typical_gap
            from ordered group by provider,session_id
        )
        select provider,count(*),countif(used),quantile_disc(turns,[0.5,0.9]),sum(observed_ms),
               median(typical_gap),count(typical_gap) from tasks group by provider
    """).fetchall():
        result[provider].update(
            sessions=sessions,
            sessions_with_tools=with_tools,
            turns_p50_p90=sizes,
            summed_round_span_ms=span,
            median_session_median_gap_ms=gap,
            sessions_with_gap=known,
        )
    return result
