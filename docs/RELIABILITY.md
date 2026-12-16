# Milestone 6 reliability checks

## What the baseline establishes

The offline summary of `index/evaluation/run-9pi9gvz4/` found 7 official citation hits across 15 eligible tickets. Retrieval traces for those 15 tickets contained at least one expected source for 14 tickets. That gap shows that retrieval coverage and citation use differ. It does not assign blame for each missed citation. The baseline recorded 12 `verified_but_not_used` entries, two `no_supported_public_action` entries, and eight manual responses needing clarification. An unused verified source can be redundant or unsuitable for the chosen plan.

Two provider HTTP 504 responses left usage and cost unknown. The saved artifacts show the timeouts. They do not establish whether prompt length or provider conditions caused them.

## Changes

- **Clarity:** The model identifies details that change the safe next step separately from optional follow-up. Python honors named blockers, even when a model also marks the case clear. When only optional details are named, Python can reconcile an unclear flag if it can verify a usable next step. Clarification placeholders remain available for cases with blockers.
- **Public guidance:** The shared wording catalogue covers more reviewed scenarios from the historical knowledge base and module notes, such as price-list dates, print options, supplier messages, tool returns, and payslip filters. New actions require a supporting cue and context within the same selected passage. Unsupported actions and uncited plans still fall back. The role-based view continues to show only approved text and suppresses restricted repairs for unauthorized viewers.
- **Prompt:** The model receives compact historical symptoms and labeled resolution passages. It gets up to three query-ranked passages from each module note. Full duplicated source text, repeated action descriptions, and retrieval scores were removed from the request. Error codes and configuration keys remain. Evidence verification uses the same selected passages the model received, so a real but unsent passage cannot support a citation. Query vocabulary and the passage limit can still miss relevant context.
- **Deadline:** SDK timeouts are sent in milliseconds. The configured attempt timeout remains 12 seconds by default, with a 10-second provider minimum and a 14.5-second shared ticket budget. The service skips SDK setup when the remaining budget is already too short. It makes at most one transient retry and only when a valid request and its backoff fit. Gemini 3.1 Flash-Lite already defaults to minimal thinking, so the model and thinking settings stay the same. [Gemini thinking settings](https://ai.google.dev/gemini-api/docs/thinking#thinking-levels) · [Google Gen AI SDK](https://googleapis.github.io/python-genai/genai.html)

## Offline prompt size comparison

The comparison used the four synthetic smoke tickets and the same deterministic keyword-only retrieval before and after the change. Each total sums the system text, serialized prompt data, and compact schema characters. It excludes HTTP framing and is not a provider token count.

| Synthetic ticket | Milestone 5 | Compact prompt | Compact prompt and simplified wire schema |
| --- | ---: | ---: | ---: |
| T-91001 | 26,703 | 8,203 | 7,610 |
| T-91002 | 17,930 | 8,150 | 7,557 |
| T-91003 | 21,786 | 7,802 | 7,209 |
| T-91004 | 31,190 | 8,083 | 7,490 |
| **Mean** | **24,402.25** | **8,059.50** | **7,466.50** |

The baseline's 18 reported input counts averaged 4,127.5 tokens, with a maximum of 6,027. The new provider token counts, latency, and quality require a live run to measure. The benchmark intentionally forces keyword-only retrieval to hold source selection stable. Its `ImportError` warning is expected for this command and does not diagnose the normal hybrid installation.

## Gemini HTTP 400 investigation

Compared with Milestone 5 at `7fae90e`, Milestone 6 changed the system prompt and evidence payload. The only structural change to the generated response schema was the nested action enum growing from 15 to 26 keys. The model, MIME type, output limit, SDK retry settings, timeout conversion, and minimum timeout guard were unchanged. The SDK tests check both the transport timeout and the integer `X-Server-Timeout` header, including the 10-second boundary.

The expanded enum is a plausible cause because Gemini can reject complex structured-output grammars with HTTP 400. Saved run `run-6qr2sa64` records categories but omits provider error details, so the exact live cause remains unconfirmed. The production schema now leaves those action items as strings. The model still gets the supported action keys in its evidence, and Python still enforces the full action enum, passage grounding, and final prediction schema. [Gemini structured output limits](https://ai.google.dev/gemini-api/docs/structured-output#limitations)

Run one synthetic request with your existing Gemini settings exported. It uses the production SDK client and generation configuration and has no automatic retry. It reports the model, effective timeout, schema fingerprint, and sanitized provider error details.

```bash
python -m solution.gemini_diagnostic --single-request
```

A live evaluation stops early after two consecutive invalid requests or an explicit exhausted-quota response. An aborted run saves only the attempted predictions and an internal abort record. It cannot replace official metrics. Transient rate limits still use the existing budget-bounded retry policy.

## Verification

From the repository root in Git Bash, run the tests, synthetic character count, and read-only baseline diagnostics.

```bash
python -m pytest -q
python -m solution.prompt_sizes
python -m solution.evaluation_diagnostics --run-dir index/evaluation/run-9pi9gvz4
```

The offline diagnostic reports preliminary scores, observed retrieval coverage, manual-routing reasons, latency, and known and unknown costs. Tickets without retrieval traces are excluded from the observed retrieval rates and counted separately. The command never publishes submission metrics or updates saved artifacts.

To verify the revised pipeline live, use the existing evaluation command with your locally configured Gemini key, prices, and candidate name. A successful run writes a new internal run directory. If any cost is unknown, the official all-ticket average remains unavailable and no new metrics are published. [Official evaluation instructions](EVALUATION.md)
