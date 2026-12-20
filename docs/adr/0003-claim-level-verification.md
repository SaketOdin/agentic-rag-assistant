# ADR 0003: Claim-level verification with a deterministic pre-check

**Status:** Accepted

## Context
Citations alone don't stop hallucinations: a model can cite a real passage that doesn't say what
the sentence claims. We want each statement in the answer to be backed by the evidence it cites,
and an honest "not found" otherwise.

## Options
1. Trust the generator's citations.
2. Ask the model to self-check its whole answer in one pass.
3. Generate the answer as atomic claims with citations, then verify each claim against *only*
   its cited passages; re-query or remove what fails.

## Decision
Option 3, in two layers:
* `precheck` (code): a claim with no citation, or citing a number not in the context, is
  unsupported without a model call.
* Model verifier (structured output): `supported` / `unsupported` + reason per remaining claim;
  a claim the verifier omits counts as unsupported.
* One repair round: unsupported claims become a re-query instruction in the research
  conversation; compose and verify run again on the enlarged context.
* `finalize` keeps supported claims only, renumbers citations, and states what was not found or
  withheld. Nothing supported -> "not found", never the unsupported text.

## Consequences
* (+) Answers degrade to "partial" or "not found" rather than to confident errors.
* (+) Verdicts are recorded per claim in the trace and counted in Prometheus.
* (-) Extra call(s) per answer. The verifier sees only cited passages, so its prompt is small.
* (-) The verifier is the same model family as the generator. The eval's faithfulness metric is
  computed independently (lexical support) so we don't grade the system with its own verifier.
