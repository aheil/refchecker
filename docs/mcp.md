# MCP server

RefChecker includes an [MCP](https://modelcontextprotocol.io) server, so AI agents such as Claude Code, Claude Desktop or an IDE assistant can check references as a tool. It runs locally over stdio.

The server is an adapter with no checking logic of its own. `check_paper` runs the same pipeline as the Web UI and `refchecker-webui check` (`ProgressRefChecker`), with the same defaults, so results match those paths.

## Install

```bash
pip install 'academic-refchecker[mcp,llm]'
```

The `mcp` extra installs the MCP SDK and the Web UI dependencies the pipeline needs. `llm` installs the LLM provider SDKs used for reference extraction.

## Configure a client

API keys are read from the server's environment. They are never tool arguments, so they don't appear in agent transcripts.

Claude Code:

```bash
claude mcp add refchecker \
  --env ANTHROPIC_API_KEY=sk-ant-... \
  --env SEMANTIC_SCHOLAR_API_KEY=... \
  -- refchecker-mcp
```

Claude Desktop and other clients that use a JSON config:

```json
{
  "mcpServers": {
    "refchecker": {
      "command": "refchecker-mcp",
      "env": {
        "ANTHROPIC_API_KEY": "sk-ant-...",
        "SEMANTIC_SCHOLAR_API_KEY": "..."
      }
    }
  }
}
```

The server also loads a `.env` file from the repository root, like `refchecker-webui`. The local databases are configured with the same environment variables as the Web UI server (`REFCHECKER_DATABASE_DIRECTORY`, `REFCHECKER_DB_PATH`, ...).

## Tools

| Tool | What it does | Equivalent |
|---|---|---|
| `check_paper` | Checks every reference of one paper: an arXiv id or URL, or a local PDF, `.tex`, `.bib` or text file. Optional hallucination, citation-order, retraction and missing-citation checks. | `refchecker-webui check --json` |
| `verify_reference` | Checks one citation given its title, authors, year, venue, DOI and URL. | Re-verify one reference in the Web UI |
| `list_ai_detectors` | Lists the local AI-text detectors and which are installed. | `refchecker-webui check --list-detectors --json` |

`check_paper` returns the same JSON document as `refchecker-webui check --json`. Pass `include_references: false` to get only the summary counts and extra analyses, which keeps large bibliographies out of the agent's context.

## Limits

- **No AI-text detection.** It needs explicit consent and is advisory only, so it's left to the Web UI and the `check` command.
- **No `chatgpt` provider.** Signing in to it may need an interactive browser login, which would block the stdio connection. Use another provider, or `refchecker-webui check`.
- **No progress updates.** A full check can take several minutes, and the client sees nothing until it finishes.
- **Local stdio only.** There is no HTTP transport or multi-user mode yet. The server can read any local file path the client passes to `check_paper`.
