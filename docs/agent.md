# The TokIO research agent

A chat agent (terminal UI or plain REPL) that answers research questions with real data and routes every claim through TokIO's tests. The statistics in the main README need none of this.

## What it can do today (v0)

- Pull daily OHLCV price history for any ticker (Yahoo Finance, no key)
- Pull recent SEC filings for any ticker (EDGAR, no key)
- Rank the real S&P 500 by trailing return, with optional GICS sector
  filtering -- handles open-ended asks like "what are the best performing
  stocks" without requiring you to already know a ticker or sector
- Test whether a simple technical condition (a big daily move, a gap at the
  open, unusual volume) actually predicts what happens next -- fetches,
  buckets, and runs the test in one call, not via the model eyeballing
  raw numbers -- using Hodrick standard errors that handle overlapping
  forward windows exactly, with a circular-shift randomization test as a
  second opinion
- Compare a whole grid of thresholds and horizons in one call ("which drop
  size works best?"), corrected for having searched the grid, so the agent
  can't p-hack by testing variants one at a time and reporting the winner
- Run a two-sided permutation test comparing any two groups of numbers you
  already have -- studentized, so it stays honest when one group is much
  noisier than the other -- with automatic multiple-testing correction
  across everything tested in the session
- Chat with it via a full-screen terminal UI with a persistent sidebar (new chat, chat list, usage, settings), or a plain-text REPL (`tokio-ai-plain`); it decides when to call which tool
- Multiple named, disk-persisted chats -- start a new one from the sidebar, click back into old ones, each keeps its own multiple-testing correction history so resuming picks up exactly where you left off
- A usage view showing real token/request counts for the current chat (not a dollar cost -- the free tier has none)
- A settings screen for the model (free-text override; only the default is verified to support tool-calling) and tool-call permissions (auto-approve, or confirm every call)

## TUI layout

Sidebar on the left (new chat, chat list, usage/settings buttons), chat on
the right -- click-driven like a normal chat app, not a keybindings-only
REPL. A few shortcuts still exist for the same actions:

| Key | Action |
|---|---|
| `Ctrl+N` | New chat |
| `Ctrl+U` | Usage (tokens, requests, this chat) |
| `Ctrl+O` | Settings (model, tool permissions) |
| `Ctrl+C` | Quit |

Textual's built-in command palette is intentionally disabled -- it defaults
to `Ctrl+P`, which collided with this app's own bindings, and its "change
theme" command has no visible effect here since the CSS uses fixed colors
rather than Textual's theme-variable system (a real, working theme switcher
is planned, not built yet).

## Install and run

The research agent (the statistics above need none of this):

```bash
pip install "tokio-ai[agent]"
cp .env.example .env   # or just set the env vars directly
# fill in OPENAI_API_KEY (a free key from https://build.nvidia.com works out of the box)
# and TOKIO_AI_USER_AGENT in .env
tokio-ai
```

```
> Pull AAPL's price history and tell me the most recent closing price.
> Get NVDA's recent 10-K and 10-Q filings.
```

## Architecture

- `tokio_ai/rigor/` -- pure-Python statistics engine (studentized
  permutation testing, circular-shift randomization for time-ordered data,
  multiple-testing correction, session-level test ledger). Fully unit
  tested, zero dependencies beyond the standard library, and its
  false-positive rate is measured rather than assumed
  ([`docs/calibration.md`](docs/calibration.md), reproducible via
  `scripts/calibration_study.py`).
- `tokio_ai/tools/` -- data ingest (Yahoo price history, SEC EDGAR filings,
  a bundled real S&P 500 + GICS sector snapshot) and the agent-facing
  screening/pattern-testing/hypothesis-testing tools.
- `tokio_ai/agent/` -- the OpenAI-compatible tool-use loop (works against
  any provider with that API shape; defaults to NVIDIA's free NIM catalog),
  system prompt, and tool schemas. Pure logic, no I/O or presentation
  concerns -- both entry points below are just views over the same `Agent`.
- `tokio_ai/tui.py` -- the default full-screen terminal UI (`tokio-ai`),
  built with [Textual](https://textual.textualize.io/): a fixed banner,
  scrollable chat log, an input box, and modal screens for chat
  browsing/usage/settings, all dark-themed.
- `tokio_ai/cli.py` -- plain-text REPL fallback (`tokio-ai-plain`), for
  scripting, piping, or terminals that don't support a full-screen TUI.
- `tokio_ai/chat_store.py` -- local chat persistence, one JSON file per
  chat under `~/.tokio_ai/chats/` (no database dependency). Stores the raw
  message history plus the `TestLedger` state, so resuming a chat resumes
  its multiple-testing correction too, not just the transcript.

**On language choice:** this is pure Python for now. The rigor engine (many
permutation-test iterations over numeric arrays) is the one part of this
codebase that's a plausible candidate for a Rust extension if it ever
becomes an actual measured bottleneck -- but the agent loop is I/O-bound on
LLM API calls, not local compute, so a polyglot rewrite ahead of a real
performance problem would just be added build complexity for no benefit.
Python first, optimize what's proven slow, not what looks slow.

## Status

Early and under active development. The rigor engine and data-ingest tools
are tested against live sources. The agent loop has been verified
end-to-end against NVIDIA's free NIM catalog (`nvidia/nemotron-3-super-120b-a12b`
by default) -- real tool calls, real data, correct multi-turn answers.
Free-tier models do get retired: the previous default went dark on
2026-08-26. If you get an HTTP 410 "end of life" error, set `TOKIO_AI_MODEL`
to another tool-calling model from https://build.nvidia.com.

**Known limitation:** the free tier has inconsistent latency (observed
anywhere from ~5s to 90s+ for the same model/prompt shape). That's the
tradeoff for "runs with zero-cost credentials out of the box." If you have
a paid OpenAI-compatible key with better SLAs, point `OPENAI_BASE_URL` /
`OPENAI_API_KEY` / `TOKIO_AI_MODEL` at it and nothing else changes.

Earlier versions asked the agent to manually crunch raw price history inline
for "does X predict Y"-style questions, which was unreliable on any LLM
backend (not specific to this one) -- that kind of bucketing belongs in a
Python tool, not the model's own token-by-token reasoning over a big JSON
blob. `test_return_pattern` and `top_performing_stocks` now do that
fetch+compute work in Python for the common cases (a technical condition
predicting forward returns; ranking stocks by trailing performance). If you
ask something shaped differently enough that neither tool fits, the model
may still fall back to reasoning over raw data by hand -- treat that path
as unreliable until there's a dedicated tool for it.

### Example

```
> Test whether AAPL days that gap up more than 2% at the open tend to keep
  drifting up over the next 5 trading days, using 10 years of history.

Not significant (p=0.089). Over 2016-08-18 to 2026-08-17 there were 76 days
with a gap above 2%, and they averaged -1.29% over the next 5 trading days
versus baseline -- so the point estimate does lean toward gap-fade rather
than continuation, but not by enough to separate from chance.

Worth flagging: those 76 days have 2.68x the return variance of the other
2,430. That is the condition selecting volatile days, and it is exactly the
case where a naive test overstates significance -- this one reported
p=0.0042 on the same data before v0.3.0.
```

That second paragraph is the whole point of the project. The interesting
answer was not the pattern; it was the reason to distrust the pattern.
