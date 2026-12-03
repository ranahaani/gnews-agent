"""``gnews-agent`` CLI.

Thin click facade over :class:`NewsMemory`. Each subcommand:

* constructs a ``NewsMemory`` from CLI args + env defaults,
* calls one method,
* prints the result as JSON to stdout.

JSON-by-default keeps the CLI scriptable from shells / agents. ``--pretty``
re-renders the same payload with indentation for human reading.
"""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

import click

from gnews_agent import NewsMemory, NewsMemoryConfig, __version__, tracing
from gnews_agent.validation import MAX_DAYS, MAX_LIMIT, InputValidationError, check_text

DAYS = click.IntRange(1, MAX_DAYS)
LIMIT = click.IntRange(1, MAX_LIMIT)


def _text_arg(ctx: click.Context, param: click.Parameter, value: str) -> str:
    try:
        return check_text(value, name=param.name or "argument")
    except InputValidationError as exc:
        raise click.BadParameter(str(exc)) from exc


def _build_memory(
    db_path: Path | None,
    vector_path: Path | None,
    country: str,
    language: str,
    llm_provider: str | None,
    llm_model: str | None,
) -> NewsMemory:
    cfg = NewsMemoryConfig(
        **{k: v for k, v in {
            "db_path": db_path,
            "vector_path": vector_path,
            "country": country,
            "language": language,
            "llm_provider": llm_provider,
            "llm_model": llm_model,
        }.items() if v is not None}
    )
    return NewsMemory(config=cfg)


def _emit(payload: Any, pretty: bool) -> None:
    if pretty:
        click.echo(json.dumps(payload, indent=2, default=str))
    else:
        click.echo(json.dumps(payload, default=str))


# ---------------------------------------------------------------------------
# top-level group
# ---------------------------------------------------------------------------

@click.group(help="gnews-agent — persistent news intelligence for AI agents.")
@click.version_option(__version__, prog_name="gnews-agent")
@click.option("--db-path", type=click.Path(path_type=Path), default=None,
              help="SQLite path (default: ~/.gnews_agent/news.db).")
@click.option("--vector-path", type=click.Path(path_type=Path), default=None,
              help="Vector store dir (default: ~/.gnews_agent/chroma).")
@click.option("--country", default="US", show_default=True)
@click.option("--language", default="en", show_default=True)
@click.option("--llm-provider", default=lambda: os.environ.get("GNEWS_AGENT_LLM_PROVIDER"))
@click.option("--llm-model",    default=lambda: os.environ.get("GNEWS_AGENT_LLM_MODEL"))
@click.option("--verbose", "-v", is_flag=True, help="Enable INFO logging.")
@click.pass_context
def main(
    ctx: click.Context,
    db_path: Path | None,
    vector_path: Path | None,
    country: str,
    language: str,
    llm_provider: str | None,
    llm_model: str | None,
    verbose: bool,
) -> None:
    """Top-level CLI group. Subcommands lazy-build a NewsMemory from these flags."""
    if verbose:
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s — %(message)s")
    ctx.ensure_object(dict)
    ctx.call_on_close(tracing.flush)
    ctx.obj["memory_factory"] = lambda: _build_memory(
        db_path, vector_path, country, language, llm_provider, llm_model,
    )


# ---------------------------------------------------------------------------
# subcommands
# ---------------------------------------------------------------------------

@main.command(help="Show counts and embedding info for the local store.")
@click.option("--pretty/--no-pretty", default=True)
@click.pass_context
def stats(ctx: click.Context, pretty: bool) -> None:
    memory = ctx.obj["memory_factory"]()
    _emit(memory.stats(), pretty)


@main.command(help="Fetch + persist articles for TOPIC.")
@click.argument("topic")
@click.option("--method", default="get_news",
              type=click.Choice([
                  "get_news", "get_top_news", "get_news_by_topic",
                  "get_news_by_location", "get_news_by_site",
              ]))
@click.option("--pretty/--no-pretty", default=True)
@click.pass_context
def ingest(ctx: click.Context, topic: str, method: str, pretty: bool) -> None:
    memory = ctx.obj["memory_factory"]()
    _emit(memory.ingest(topic, method=method), pretty)


@main.command(help="Hybrid (default), semantic or keyword search over stored articles.")
@click.argument("query", callback=_text_arg)
@click.option("--days", type=DAYS, default=None)
@click.option("--limit", type=LIMIT, default=10, show_default=True)
@click.option("--country", default=None)
@click.option("--language", default=None)
@click.option(
    "--mode",
    type=click.Choice(["hybrid", "semantic", "keyword"]),
    default=None,
    help="Retrieval mode (default: hybrid).",
)
@click.option("--semantic/--keyword", default=None, help="Legacy alias for --mode semantic/keyword.")
@click.option("--pretty/--no-pretty", default=True)
@click.pass_context
def search(
    ctx: click.Context,
    query: str,
    days: int | None,
    limit: int,
    country: str | None,
    language: str | None,
    mode: str | None,
    semantic: bool | None,
    pretty: bool,
) -> None:
    memory = ctx.obj["memory_factory"]()
    try:
        hits = memory.search(
            query,
            days=days,
            limit=limit,
            country=country,
            language=language,
            semantic=semantic,
            mode=mode,
        )
    except ValueError as exc:
        raise click.UsageError(str(exc)) from exc
    _emit(hits, pretty)


@main.command(help="LLM-cited brief on TOPIC (requires LLM key).")
@click.argument("topic", callback=_text_arg)
@click.option("--days", type=DAYS, default=7, show_default=True)
@click.option("--max-articles", type=LIMIT, default=20, show_default=True)
@click.option("--no-citations", is_flag=True)
@click.option("--pretty/--no-pretty", default=True)
@click.pass_context
def brief(
    ctx: click.Context,
    topic: str,
    days: int,
    max_articles: int,
    no_citations: bool,
    pretty: bool,
) -> None:
    memory = ctx.obj["memory_factory"]()
    payload = memory.brief(
        topic,
        days=days,
        max_articles=max_articles,
        include_citations=not no_citations,
    )
    _emit(payload, pretty)


@main.command(help="Sentiment for TOPIC over the last --days days.")
@click.argument("topic", callback=_text_arg)
@click.option("--days", type=DAYS, default=14, show_default=True)
@click.option("--timeline", is_flag=True)
@click.option("--pretty/--no-pretty", default=True)
@click.pass_context
def sentiment(ctx: click.Context, topic: str, days: int, timeline: bool, pretty: bool) -> None:
    memory = ctx.obj["memory_factory"]()
    _emit(memory.sentiment(topic, days=days, timeline=timeline), pretty)


@main.command(help="Day-by-day article counts for TOPIC.")
@click.argument("topic", callback=_text_arg)
@click.option("--days", type=DAYS, default=30, show_default=True)
@click.option("--pretty/--no-pretty", default=True)
@click.pass_context
def timeline(ctx: click.Context, topic: str, days: int, pretty: bool) -> None:
    memory = ctx.obj["memory_factory"]()
    _emit(memory.timeline(topic, days=days), pretty)


@main.group(name="eval", help="Brief eval: record briefs once, then score the recordings with a judge.")
def eval_group() -> None:
    """Commands import gnews_agent.evals.suite lazily; ``run`` needs gnews-agent[evals]."""


@eval_group.command(name="record", help="Call the real brief() for each golden case and save the recordings.")
@click.option("--limit", type=click.IntRange(min=1), default=None, help="Record only N cases.")
@click.pass_context
def eval_record(ctx: click.Context, limit: int | None) -> None:
    from gnews_agent.evals import suite
    from gnews_agent.exceptions import LLMKeyMissingError

    root = ctx.find_root().params
    try:
        recordings = suite.record_suite(
            llm_provider=root.get("llm_provider"), llm_model=root.get("llm_model"), limit=limit
        )
    except (suite.SuiteError, LLMKeyMissingError) as exc:
        raise click.ClickException(str(exc)) from exc
    tokens = [r["token_usage"]["total_tokens"] for r in recordings if r["token_usage"]]
    click.echo(
        f"recorded {len(recordings)} briefs to {suite.RECORDINGS_PATH} "
        f"(generator tokens: {sum(tokens) if tokens else 'n/a'})"
    )


@eval_group.command(name="run", help="Score the recordings (no generator calls) and write evals/reports.")
@click.option("--limit", type=click.IntRange(min=1), default=None, help="Score only the first N recordings.")
@click.option("--allow-same-family", is_flag=True, help="Allow a judge from the generator's provider.")
@click.option("--langfuse", "to_langfuse", is_flag=True,
              help="Send one trace per case and its scores to Langfuse (needs LANGFUSE_* keys).")
def eval_run(limit: int | None, allow_same_family: bool, to_langfuse: bool) -> None:
    from gnews_agent.evals import suite

    try:
        from gnews_agent.evals.judge import JudgeConfigError
    except ImportError as exc:
        raise click.ClickException(f"eval run needs gnews-agent[evals]: {exc}") from exc
    try:
        report, path = suite.run_suite(limit=limit, allow_same_family=allow_same_family)
    except (suite.SuiteError, JudgeConfigError) as exc:
        raise click.ClickException(str(exc)) from exc
    summary = report["summary"]
    click.echo(json.dumps({"report": str(path), "judge": report["judge"], "summary": summary,
                           "by_category": report["by_category"]}, indent=2, default=str))
    click.echo(
        f"judge tokens: in={summary['judge_input_tokens']} out={summary['judge_output_tokens']} "
        f"cost_usd={summary['judge_cost_usd']} "
        f"projected_full_run_usd={summary['projected_full_run_cost_usd']}"
    )
    if to_langfuse:
        _export_to_langfuse(report, limit)


def _export_to_langfuse(report: dict[str, Any], limit: int | None) -> None:
    from gnews_agent.evals import suite
    from gnews_agent.evals.langfuse_export import export_run

    tracer = tracing.get_tracer()
    if not tracer.enabled:
        click.echo("langfuse: disabled (set LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY and "
                   "install gnews-agent[evals]); nothing sent", err=True)
        return
    recordings = suite.load_recordings()[:limit]
    click.echo(f"langfuse: {json.dumps(export_run(tracer, report, recordings))}")


LATEST_REPORT = Path("evals/reports/latest.json")


def _load_report(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise click.ClickException(f"{path} is not valid JSON: {exc}") from exc


@eval_group.command(name="gate", help="Check the latest report against evals/thresholds.yaml; exit 1 on failure.")
@click.option("--report", "report_path", type=click.Path(path_type=Path), default=LATEST_REPORT,
              show_default=True)
@click.option("--offline", is_flag=True,
              help="No judge, no report: check citation accuracy, injection, recording freshness and "
                   "retrieval recall from the committed recordings (needs the embedder).")
@click.pass_context
def eval_gate(ctx: click.Context, report_path: Path, offline: bool) -> None:
    from gnews_agent.evals import suite
    from gnews_agent.evals.gate import THRESHOLDS, evaluate_gate, format_gate, offline_thresholds

    if offline:
        report = suite.offline_report()
        for problem in report["stale"]:
            click.echo(f"recordings stale: {problem}")
        result = evaluate_gate(report, offline_thresholds(THRESHOLDS))
        click.echo(format_gate(result))
        if not result["passed"]:
            ctx.exit(1)
        return
    report = _load_report(report_path)
    if report is None:
        click.echo(f"no report at {report_path}: run gnews-agent eval run")
        report = {}
    elif report.get("recordings_fresh") is True:
        stale = suite.report_staleness(report)
        for problem in stale:
            click.echo(f"recordings stale: {problem}")
        report = {**report, "recordings_fresh": not stale}
    result = evaluate_gate(report, THRESHOLDS)
    click.echo(format_gate(result))
    if not result["passed"]:
        ctx.exit(1)


@eval_group.command(name="report", help="Render the latest report as Markdown next to it (latest.md).")
@click.option("--report", "report_path", type=click.Path(path_type=Path), default=LATEST_REPORT,
              show_default=True)
def eval_report(report_path: Path) -> None:
    from gnews_agent.evals.report_md import render_markdown

    report = _load_report(report_path)
    if report is None:
        raise click.ClickException(f"no report at {report_path}: run gnews-agent eval run")
    out_path = report_path.with_suffix(".md")
    out_path.write_text(render_markdown(report), encoding="utf-8")
    click.echo(f"wrote {out_path}")


@main.command(help="Run the FastMCP server (stdio or HTTP).")
@click.option("--transport", type=click.Choice(["stdio", "http"]), default="stdio", show_default=True)
@click.option("--port", type=int, default=8000, show_default=True)
@click.pass_context
def serve(ctx: click.Context, transport: str, port: int) -> None:
    # Lazy import so ``gnews-agent --help`` doesn't pay the FastMCP cost.
    from mcp_server.server import run

    factory = ctx.obj["memory_factory"]
    run(memory_factory=factory, transport=transport, port=port)


if __name__ == "__main__":
    main(obj={})
