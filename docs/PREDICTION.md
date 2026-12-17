# Milestone 3 prediction

Run these commands from the repository root in your Git Bash Python 3.10 environment. Copy the example settings once, then edit `.env` locally and set `MODEL_API_KEY`. Use the prices for your chosen model and billing tier in USD per million tokens. Leave either price blank if it is unknown. [Gemini pricing](https://ai.google.dev/gemini-api/docs/pricing)

```bash
python -m pip install -r requirements.txt
python -m pytest -q
test -f .env || cp .env.example .env
```

After editing `.env`, load it and run a synthetic batch:

```bash
set -a
source ./.env
set +a
python -m solution index --tickets data/tickets/past_tickets.json
python -m solution.prediction_smoke > my_tickets.jsonl
python -m solution predict --input my_tickets.jsonl --output predictions.jsonl
```

The smoke generator produces four schema-valid tickets. The output has one prediction per valid input in the same order. Malformed input lines are reported by line number. The command still processes any valid lines, writes their predictions, and returns exit code 1 if it encountered invalid lines. Per-ticket model or retrieval failures produce a manual prediction, with a short status in `debug`.

## From ticket to prediction

1. The CLI opens one retriever and one Gemini service per batch. For each ticket, it retrieves historical tickets and module notes using the ticket text and the optional portal module hint.
2. Gemini receives the ticket fields and a bounded set of source passages. The model separates blocking information from optional follow-up details and selects passage references for the evidence it uses. The request timeout defaults to 12 seconds. Gemini rejects deadlines below 10 seconds. There is at most one transient retry, and only if a valid deadline and any waiting period fit in the remaining 14.5-second ticket budget. [Gemini structured output](https://ai.google.dev/gemini-api/docs/structured-output)
3. Python verifies source IDs, source types, and passage references against the retrieved context. A checked excerpt can also establish a passage. A bad optional quote is discarded when a valid passage independently supports the source. Citation relevance comes from retrieval scores, and similar ticket IDs come from cited historical tickets. `debug.grounding` lists retrieved IDs and scores, the number of model selections, accepted citation IDs, and rejection reasons. A retrieved candidate may still be irrelevant to the issue.
4. Python assembles the final prediction, records telemetry and validates it against the assignment's `prediction.schema.json`. For a clear ticket with a grounded plan, overall confidence combines 65% retrieval relevance and 35% model assessment. An unclear ticket or a ticket without a supported plan receives zero solution confidence. These are heuristic scores.

## Public and restricted content

Ticket and source text are untrusted input. Gemini has no tools, and its answer cannot supply arbitrary public wording. The app writes public steps from an approved list, builds rewrites from missing-information placeholders, and suppresses public citation excerpts. A selected developer source requires technical routing. Detailed repairs come from a cited historical developer record and are written only to `technical_solution`. The public part uses a fixed escalation message. If no supported technical repair is available, the prediction can still escalate with an empty technical solution.

The raw predictions file is an internal artifact that may contain restricted repairs. Keep it with authorized staff. Role-based display is a later milestone. The selected ticket and knowledge-base excerpts are sent to Gemini, including historical technical context when relevant. The smoke generator uses synthetic ticket content.

The approved actions intentionally cover common, safe ERP checks. A valid issue without enough context or a supported action goes to manual review. It can still be classified as a standard support request under R1. An exact excerpt confirms that the source contains the information. Its applicability to a new ticket still depends on the assessment.

## Telemetry

- Latency covers per-ticket retrieval, prompting, API attempts and final validation. Batch setup, input reading and writing the output file are outside this timing. The request budget helps target the assignment's latency goal. Measure end-to-end performance with your own live run.
- Input tokens come from Gemini's prompt count. Output tokens include candidate tokens and any separately reported thinking tokens. Cost is an estimate using the configured rates, without cache discounts or other billing adjustments.
- The schema requires numeric telemetry fields, so `-1` marks an unavailable count or cost. A successful retry keeps the counts Gemini returned, with unknown total cost if an earlier attempt had no usage report. A ticket processed without an API call uses known zero API tokens and cost.
- The test suite uses mocked Gemini and embedding responses. For a live smoke run, use a valid key and confirm the predictions include observed token counts. [Gemini usage metadata](https://ai.google.dev/api/generate-content#UsageMetadata)
