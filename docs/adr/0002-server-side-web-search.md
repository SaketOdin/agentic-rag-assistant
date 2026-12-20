# ADR 0002: Web search through Anthropic's server-side tool, behind a port

**Status:** Accepted

## Context
Some questions need live external information (vendor status pages, release notes). We need
search results with quotable passages and URLs so answers can cite and verify them, plus
allow/deny-domain control.

## Options
1. A third-party search API (key management, HTML fetching, extraction we'd have to build).
2. Anthropic's server-side `web_search_20260318` tool added directly to the research loop.
3. The same server tool, but called from a focused sub-request behind a `WebSearch` port; the
   research loop sees an ordinary client tool called `web_search`.

## Decision
Option 3.

## Consequences
* (+) Search, fetching and passage selection run on Anthropic's side; `allowed_domains` /
  `blocked_domains` map directly from config.
* (+) Results are normalised into the same `Evidence` type as documents and API results, so
  assembly, citation and verification treat all sources the same way.
* (+) The port makes it testable: `FakeWebSearch` serves fixtures in tests and the offline eval;
  `ClaudeWebSearch` is tested against responses built from the SDK's own block types.
* (+) The research loop's message history stays free of server-tool blocks, which keeps the
  manual loop simple.
* (-) One extra model call per web search (latency and tokens) and the per-search fee.
* (-) Only cited passages carry text (search hits themselves are encrypted), so evidence quality
  depends on the sub-agent quoting its sources. The prompt asks it to.
* Defence in depth: the domain policy is re-applied to returned URLs locally.
