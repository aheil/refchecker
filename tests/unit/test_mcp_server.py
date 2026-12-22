"""Unit tests for the MCP server adapter (backend/mcp_server.py).

The adapter must not fork checking logic: check_paper goes through the
``refchecker-webui check`` parser and ``_analyze_paper``, verify_reference
through the shared hybrid checker and ``backend.reference_status``. These
tests pin that wiring without network access or LLM calls.
"""

import asyncio
import sys

import pytest

from backend import mcp_server
from backend.cli import build_check_parser


def test_minimal_argv_matches_cli_defaults():
    # A bare check_paper call must parse to exactly what `check --paper X` does.
    mcp_args = mcp_server.parse_check_args(mcp_server.build_check_argv("1706.03762"))
    cli_args = build_check_parser().parse_args(["--paper", "1706.03762"])
    assert vars(mcp_args) == vars(cli_args)


def test_all_options_map_to_cli_flags():
    argv = mcp_server.build_check_argv(
        "./paper.pdf",
        llm_provider="openai",
        llm_model="gpt-x",
        use_llm=False,
        check_hallucinations=True,
        hallucination_provider="anthropic",
        hallucination_model="claude-x",
        check_citation_order=True,
        check_retractions=True,
        suggest_missing=True,
        enrich=False,
    )
    args = mcp_server.parse_check_args(argv)
    assert args.paper == "./paper.pdf"
    assert args.llm_provider == "openai"
    assert args.llm_model == "gpt-x"
    assert args.no_llm is True
    assert args.check_hallucinations is True
    assert args.hallucination_provider == "anthropic"
    assert args.hallucination_model == "claude-x"
    assert args.check_citation_order is True
    assert args.check_retractions is True
    assert args.suggest_missing is True
    assert args.no_enrich is True
    # Keys are never taken from tool arguments.
    assert args.llm_api_key is None
    assert args.hallucination_api_key is None
    # AI detection is not exposed by the MCP server.
    assert args.ai_detection is None


def test_hallucination_options_ignored_unless_check_requested():
    argv = mcp_server.build_check_argv("x", hallucination_provider="openai")
    assert "--hallucination-provider" not in argv


def test_mcp_providers_are_accepted_by_cli_parser():
    # Every provider the MCP server offers must be one the CLI parser accepts.
    for provider in mcp_server.EXTRACTION_PROVIDERS:
        mcp_server.parse_check_args(["--paper", "x", "--llm-provider", provider])
    for provider in mcp_server.HALLUCINATION_PROVIDERS:
        mcp_server.parse_check_args(
            ["--paper", "x", "--check-hallucinations", "--hallucination-provider", provider]
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"paper": ""},
        {"paper": "   "},
        {"paper": "x", "llm_provider": "chatgpt"},  # interactive login would block stdio
        {"paper": "x", "llm_provider": "nope"},
        {"paper": "x", "check_hallucinations": True, "hallucination_provider": "vllm"},
    ],
)
def test_invalid_input_raises_tool_error(kwargs):
    paper = kwargs.pop("paper")
    with pytest.raises(mcp_server.ToolInputError):
        mcp_server.build_check_argv(paper, **kwargs)


def test_parse_errors_raise_instead_of_exiting():
    with pytest.raises(mcp_server.ToolInputError):
        mcp_server.parse_check_args(["--paper", "x", "--llm-provider", "nope"])


def test_run_check_paper_uses_cli_pipeline_and_keeps_stdout_clean(monkeypatch, capsys):
    seen = {}

    async def fake_analyze(args):
        seen["args"] = args
        print("noise that must not reach the MCP stream")
        return {"paper_title": "T", "summary": {"total_refs": 1}, "references": [{"title": "R"}]}

    monkeypatch.setattr("backend.cli._analyze_paper", fake_analyze)
    out = asyncio.run(
        mcp_server.run_check_paper(mcp_server.build_check_argv("1706.03762"), include_references=False)
    )
    assert seen["args"].paper == "1706.03762"
    assert out == {"paper_title": "T", "summary": {"total_refs": 1}}
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "noise" in captured.err


def test_stdout_log_handlers_are_moved_to_stderr():
    import io
    import logging

    fake_stdout = io.StringIO()
    handler = logging.StreamHandler(fake_stdout)
    root = logging.getLogger()
    root.addHandler(handler)
    try:
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(sys, "stdout", fake_stdout)
            mcp_server._route_logging_to_stderr()
        assert handler.stream is sys.stderr
    finally:
        root.removeHandler(handler)


def test_run_verify_reference_uses_shared_classifier(monkeypatch):
    calls = {}

    class FakeChecker:
        def __init__(self, **kwargs):
            calls["init"] = kwargs

        def verify_reference(self, reference):
            calls["reference"] = reference
            return (
                {"title": "Attention Is All You Need", "year": 2017, "authors": ["A. Vaswani"]},
                [{"warning_type": "year", "warning_details": "Year mismatch"}],
                "https://arxiv.org/abs/1706.03762",
            )

    monkeypatch.setattr(
        "refchecker.checkers.enhanced_hybrid_checker.EnhancedHybridReferenceChecker",
        FakeChecker,
    )
    out = mcp_server.run_verify_reference(
        {"title": "Attention Is All You Need", "authors": ["A. Vaswani"], "year": 2016, "doi": None}
    )
    # Empty fields are dropped before verification.
    assert "doi" not in calls["reference"]
    assert out["verified_url"] == "https://arxiv.org/abs/1706.03762"
    assert out["verified"]["year"] == 2017
    # Severity stays split: the warning must not be folded into errors. The
    # classifier normalizes rows to error_type + is_warning, as in the WebUI.
    assert out["errors"] == []
    assert [(w["error_type"], w["is_warning"]) for w in out["warnings"]] == [("year", True)]
    assert out["status"] == "warning"


def test_verify_reference_requires_title():
    with pytest.raises(mcp_server.ToolInputError):
        mcp_server.run_verify_reference({"title": "", "authors": ["A"]})


def test_server_registers_tools():
    pytest.importorskip("mcp")
    server = mcp_server.build_server()
    tools = asyncio.run(server.list_tools())
    assert {t.name for t in tools} == {"check_paper", "verify_reference", "list_ai_detectors"}
    check = next(t for t in tools if t.name == "check_paper")
    # mcp 2.x calls the field input_schema; 1.x calls it inputSchema.
    schema = getattr(check, "input_schema", None) or getattr(check, "inputSchema")
    assert schema["required"] == ["paper"]
    assert all(t.annotations.read_only_hint if hasattr(t.annotations, "read_only_hint")
               else t.annotations.readOnlyHint for t in tools)
