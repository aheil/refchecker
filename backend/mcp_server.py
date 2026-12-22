#!/usr/bin/env python3
"""
MCP (Model Context Protocol) server for RefChecker.

Exposes RefChecker to MCP clients (Claude Code, Claude Desktop, IDE agents) over
stdio. This module is an adapter only: it contains no checking logic.

* ``check_paper`` maps its arguments onto the ``refchecker-webui check`` parser
  and runs ``backend.cli._analyze_paper``, so it goes through the same
  ``ProgressRefChecker`` pipeline as the WebUI and the ``check`` subcommand,
  with the same defaults, provider choices and extra analyses.
* ``verify_reference`` calls ``EnhancedHybridReferenceChecker.verify_reference``
  (the funnel every path uses) and classifies the result with
  ``backend.reference_status``, like the WebUI's re-verify endpoint.
* ``list_ai_detectors`` returns the same registry listing as
  ``refchecker-webui check --list-detectors --json``.

API keys are never taken as tool arguments, so they don't end up in agent
transcripts: they are read from the environment (``ANTHROPIC_API_KEY``,
``SEMANTIC_SCHOLAR_API_KEY``, ...) exactly as the CLI does when no key flag is
given.

stdout carries the MCP protocol. Anything the pipeline prints is redirected to
stderr while a tool runs, so it can't corrupt the stream.

The ``mcp`` SDK is an optional dependency (``pip install
'academic-refchecker[mcp]'``) and is imported only by :func:`build_server`, so
the argument-mapping helpers stay importable and testable without it.
"""

import asyncio
import contextlib
import json
import os
import sys
from typing import Any, Dict, List, Optional

SERVER_NAME = "refchecker"

SERVER_INSTRUCTIONS = """\
RefChecker verifies the bibliography of academic papers against Semantic
Scholar, OpenAlex, CrossRef, DBLP, arXiv and other sources.

- check_paper: check every reference of one paper (arXiv id/URL or a local
  PDF / .tex / .bib / text file). A full check can take several minutes.
- verify_reference: check one citation from its title, authors, year, venue
  and DOI/URL. Fast; use it for a single reference.
- list_ai_detectors: list the local AI-text detectors and which are installed.

Each reference gets a status: verified, error, warning or unverified, and may
be flagged as hallucinated. When you summarize results, rank them
hallucination > error > warning > verified/unverified, the precedence RefChecker
itself uses. Checks abstain rather than guess: an unverified reference is not
proof that it doesn't exist.
"""

# Extraction providers the MCP server accepts. "chatgpt" is left out because
# it may start an interactive browser/stdin login, which would block or corrupt
# the stdio transport.
EXTRACTION_PROVIDERS = ["anthropic", "openai", "google", "azure", "vllm", "litellm"]
HALLUCINATION_PROVIDERS = ["openai", "anthropic", "google", "azure", "litellm"]


class ToolInputError(ValueError):
    """A tool argument the ``check`` parser (or this adapter) rejects."""


def build_check_argv(
    paper: str,
    *,
    llm_provider: Optional[str] = None,
    llm_model: Optional[str] = None,
    use_llm: bool = True,
    check_hallucinations: bool = False,
    hallucination_provider: Optional[str] = None,
    hallucination_model: Optional[str] = None,
    check_citation_order: bool = False,
    check_retractions: bool = False,
    suggest_missing: bool = False,
    enrich: bool = True,
) -> List[str]:
    """Translate MCP tool arguments into ``refchecker-webui check`` argv.

    Going through argv (rather than building a Namespace by hand) means the MCP
    server picks up every default and every ``choices`` check of the CLI
    parser, so the two can't drift apart.
    """
    if not paper or not str(paper).strip():
        raise ToolInputError("paper must be an arXiv id/URL or a local file path")
    if llm_provider and llm_provider not in EXTRACTION_PROVIDERS:
        raise ToolInputError(
            f"llm_provider must be one of {', '.join(EXTRACTION_PROVIDERS)}"
        )
    if hallucination_provider and hallucination_provider not in HALLUCINATION_PROVIDERS:
        raise ToolInputError(
            f"hallucination_provider must be one of {', '.join(HALLUCINATION_PROVIDERS)}"
        )

    argv = ["--paper", str(paper).strip()]
    if llm_provider:
        argv += ["--llm-provider", llm_provider]
    if llm_model:
        argv += ["--llm-model", llm_model]
    if not use_llm:
        argv.append("--no-llm")
    if check_hallucinations:
        argv.append("--check-hallucinations")
        if hallucination_provider:
            argv += ["--hallucination-provider", hallucination_provider]
        if hallucination_model:
            argv += ["--hallucination-model", hallucination_model]
    if check_citation_order:
        argv.append("--check-citation-order")
    if check_retractions:
        argv.append("--check-retractions")
    if suggest_missing:
        argv.append("--suggest-missing")
    if not enrich:
        argv.append("--no-enrich")
    return argv


def parse_check_args(argv: List[str]):
    """Parse argv with the real ``check`` parser, raising instead of exiting."""
    from backend.cli import build_check_parser

    parser = build_check_parser()
    try:
        return parser.parse_args(argv)
    except SystemExit as exc:  # argparse reports bad input by exiting
        raise ToolInputError(f"invalid check arguments: {' '.join(argv)}") from exc


def _json_safe(value: Any) -> Any:
    """Round-trip through JSON the way ``check --json`` serializes (``default=str``)."""
    return json.loads(json.dumps(value, default=str, ensure_ascii=False))


def _route_logging_to_stderr() -> None:
    """Point root log handlers that write to stdout at stderr instead.

    ``refchecker.core.refchecker`` attaches a stdout handler to the root logger
    when it is imported. On stdio, stdout is the MCP protocol stream, so every
    log line would corrupt it.
    """
    import logging

    for handler in logging.getLogger().handlers:
        if isinstance(handler, logging.StreamHandler) and handler.stream in (
            sys.stdout,
            sys.__stdout__,
        ):
            handler.setStream(sys.stderr)


@contextlib.contextmanager
def _stdout_to_stderr():
    """Keep prints and log lines off stdout, which belongs to the MCP transport."""
    _route_logging_to_stderr()
    with contextlib.redirect_stdout(sys.stderr):
        yield


async def run_check_paper(argv: List[str], include_references: bool = True) -> Dict[str, Any]:
    """Run one paper through the ``check`` pipeline and return its JSON result."""
    from backend.cli import _analyze_paper

    args = parse_check_args(argv)
    with _stdout_to_stderr():
        output = await _analyze_paper(args)
    if not include_references:
        output = {k: v for k, v in output.items() if k != "references"}
    return _json_safe(output)


def run_verify_reference(reference: Dict[str, Any]) -> Dict[str, Any]:
    """Verify one reference with the shared hybrid checker and classify it.

    Uses the same checker construction and classifier as the WebUI's
    single-reference verify endpoint.
    """
    from refchecker.checkers.enhanced_hybrid_checker import EnhancedHybridReferenceChecker
    from backend.reference_status import (
        classify_verification_result,
        split_errors_and_warnings,
    )

    target = {k: v for k, v in reference.items() if v not in (None, "", [])}
    if not target.get("title"):
        raise ToolInputError("title is required")

    with _stdout_to_stderr():
        checker = EnhancedHybridReferenceChecker(
            semantic_scholar_api_key=os.getenv("SEMANTIC_SCHOLAR_API_KEY"),
            debug_mode=False,
        )
        verified_data, errors, url = checker.verify_reference(dict(target))

    status, sanitized = classify_verification_result(dict(target), verified_data, errors, url)
    ref_errors, ref_warnings = split_errors_and_warnings(sanitized)

    result: Dict[str, Any] = {
        "reference": target,
        "status": status,
        "errors": ref_errors,
        "warnings": ref_warnings,
        "verified_url": url,
    }
    if verified_data:
        result["verified"] = {
            key: verified_data.get(key)
            for key in ("title", "authors", "year", "venue", "doi", "url")
            if verified_data.get(key) is not None
        }
    return _json_safe(result)


def build_server():
    """Create the MCP server with RefChecker's tools registered."""
    try:
        # mcp 2.x renamed FastMCP to MCPServer; 1.x keeps the old name.
        try:
            from mcp.server.mcpserver import MCPServer as Server
            from mcp.server.mcpserver.exceptions import ToolError
        except ImportError:
            from mcp.server.fastmcp import FastMCP as Server
            from mcp.server.fastmcp.exceptions import ToolError
        from mcp.types import ToolAnnotations
    except ImportError as exc:  # pragma: no cover - exercised manually
        raise RuntimeError(
            "The MCP SDK is not installed. Install it with: "
            "pip install 'academic-refchecker[mcp]'"
        ) from exc

    mcp = Server(SERVER_NAME, instructions=SERVER_INSTRUCTIONS)

    def tool_error(exc: Exception) -> Exception:
        # The SDK hides the message of anything but a ToolError. Pass it on, so
        # the agent can see why a call failed (the check CLI prints it too).
        if isinstance(exc, ToolInputError):
            return ToolError(str(exc))
        return ToolError(f"{type(exc).__name__}: {exc}")

    # Every tool only reads: it queries bibliographic sources and changes nothing.
    lookup = ToolAnnotations(readOnlyHint=True, idempotentHint=True, openWorldHint=True)
    local = ToolAnnotations(readOnlyHint=True, idempotentHint=True, openWorldHint=False)

    @mcp.tool(annotations=lookup)
    async def check_paper(
        paper: str,
        check_hallucinations: bool = False,
        check_citation_order: bool = False,
        check_retractions: bool = False,
        suggest_missing: bool = False,
        enrich: bool = True,
        use_llm: bool = True,
        llm_provider: Optional[str] = None,
        llm_model: Optional[str] = None,
        hallucination_provider: Optional[str] = None,
        hallucination_model: Optional[str] = None,
        include_references: bool = True,
    ) -> Dict[str, Any]:
        """Check every reference of one paper, using the same pipeline as the RefChecker web app.

        Args:
            paper: arXiv id (e.g. "1706.03762"), arXiv/paper URL, or an absolute path to a
                local PDF, LaTeX .tex, BibTeX .bib, or text file of references.
            check_hallucinations: also run the LLM hallucination check on each reference.
            check_citation_order: audit inline-citation numbering and ordering.
            check_retractions: flag references that OpenAlex reports as retracted.
            suggest_missing: suggest frequently co-cited works missing from the bibliography.
            enrich: backfill citation counts, abstracts and funding from other sources.
            use_llm: use an LLM to extract references (False = regex/structural extraction).
            llm_provider: anthropic, openai, google, azure, vllm or litellm (default anthropic).
            llm_model: model id; defaults to the provider's default model.
            hallucination_provider: provider for the hallucination check; defaults to llm_provider.
            hallucination_model: model for the hallucination check.
            include_references: False returns only the summary and extra analyses.

        Returns the same document as `refchecker-webui check --json`: paper_title,
        paper_source, source_type, summary (counts), references (per-reference status,
        errors, warnings) and, when requested, citation_order, retractions, suggestions.
        API keys come from the server's environment.
        """
        try:
            argv = build_check_argv(
                paper,
                llm_provider=llm_provider,
                llm_model=llm_model,
                use_llm=use_llm,
                check_hallucinations=check_hallucinations,
                hallucination_provider=hallucination_provider,
                hallucination_model=hallucination_model,
                check_citation_order=check_citation_order,
                check_retractions=check_retractions,
                suggest_missing=suggest_missing,
                enrich=enrich,
            )
            return await run_check_paper(argv, include_references=include_references)
        except Exception as exc:  # noqa: BLE001
            raise tool_error(exc) from exc

    @mcp.tool(annotations=lookup)
    async def verify_reference(
        title: str,
        authors: Optional[List[str]] = None,
        year: Optional[int] = None,
        venue: Optional[str] = None,
        doi: Optional[str] = None,
        url: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Verify a single citation against Semantic Scholar, OpenAlex, CrossRef, DBLP, arXiv and others.

        Args:
            title: the cited title.
            authors: cited author names, in order (e.g. ["Ashish Vaswani", "Noam Shazeer"]).
            year: cited publication year.
            venue: cited journal or conference.
            doi: cited DOI, if any.
            url: cited URL, if any (arXiv, publisher page, ...).

        Returns status (verified, error, warning or unverified), errors and warnings that
        compare the citation with the matched record, verified_url, and the matched
        record's metadata under "verified".
        """
        reference = {
            "title": title,
            "authors": authors,
            "year": year,
            "venue": venue,
            "doi": doi,
            "url": url,
        }
        try:
            return await asyncio.to_thread(run_verify_reference, reference)
        except Exception as exc:  # noqa: BLE001
            raise tool_error(exc) from exc

    @mcp.tool(annotations=local)
    def list_ai_detectors() -> Dict[str, Any]:
        """List the local AI-generated-text detectors: size, tier, license and whether each is installed."""
        from backend.cli import _detector_registry_listing

        with _stdout_to_stderr():
            return _json_safe({"detectors": _detector_registry_listing()})

    return mcp


def main():
    """Entry point for ``refchecker-mcp``: serve over stdio."""
    try:
        from dotenv import load_dotenv
        from pathlib import Path

        load_dotenv(Path(__file__).resolve().parent.parent / ".env")
    except ImportError:
        pass

    # Import the pipeline now, so its root log handler is created up front and
    # can be moved to stderr before the transport starts.
    with _stdout_to_stderr():
        import refchecker.core.refchecker  # noqa: F401
    _route_logging_to_stderr()

    try:
        server = build_server()
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
    server.run()  # stdio transport


if __name__ == "__main__":
    main()
