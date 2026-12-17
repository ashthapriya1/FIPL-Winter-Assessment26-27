# Official evaluation

Run from the repository root with the same Python environment and Gemini configuration used for `predict`. Export your Gemini key and set `MODEL_INPUT_USD_PER_MILLION` and `MODEL_OUTPUT_USD_PER_MILLION` for the selected model and billing tier. These prices are USD per million tokens. Set `CANDIDATE_NAME` to your own name for the submission file.

```bash
export CANDIDATE_NAME='Your full name'
python -m pytest -q
python -m solution evaluate --gold data/tickets/practice_tickets.json --out submission/metrics.json
```

After your independently written report is present, run the assignment's submission check.

```bash
python validation/validate_submission.py --submission submission/
```

## Official metrics

The evaluator follows [the assignment's metric definitions](../validation/VALIDATION.md). It rounds each submitted metric to four decimal places.

| Metric | Calculation |
| --- | --- |
| Solvability accuracy | Correct `solvable_by_ai.value` classifications divided by the number of evaluated tickets. |
| Clarity F1 | The positive class is **unclear** (`is_clear = false`). Use `2 × TP / (2 × TP + FP + FN)`. |
| Technical routing F1 | The positive class is **requires a developer** (`requires_technical_team = true`). Use the same F1 formula. |
| Citation hit rate | Among tickets with at least one gold source ID, count a hit if any prediction citation ID matches. Divide hits by the number of eligible tickets. Return zero when no ticket is eligible. |
| Average estimated cost | Sum estimated USD costs and divide by the number of evaluated tickets. Every ticket needs a known cost. A local model or a confirmed no-call prediction can have a known zero cost. |

F1 is 1.0 when both gold and prediction contain zero positives. It is 0.0 when the prediction has zero positives and the gold has some. Diagnostic precision and recall are zero when their own denominators are zero. An empty dataset cannot produce valid submission metrics.

## Prediction and scoring

The evaluator validates the dataset and unique ticket IDs, then passes only the `input` objects to one instance of the same pipeline used by `predict`. That pipeline reuses its retriever and embedding model across tickets. The scorer receives gold labels after the predictions have been generated. It checks that prediction IDs match the dataset in order. Gold labels and reference solutions never enter retrieval or Gemini.

Manual fallbacks stay in the evaluated population. An unexpected exception, malformed prediction, or mismatched prediction ID produces the standard manual fallback for the expected ticket, with unknown usage if none could safely be observed. Diagnostics distinguish legitimate manual routing from API, validation, and other failures. A pipeline that cannot initialize normally still records manual fallbacks but does not publish official metrics.

## Cost and timing limits

Gemini cost is estimated from returned input and output token counts and the configured rates. Missing pricing, missing token counts, or an attempt with unreported usage can make cost unknown. The current predictor records that as `-1`, which the evaluator treats as unavailable. If any ticket's cost is unknown, the command preserves the internal run, exits with an error, and leaves any previous metrics file intact. The assignment requires an all-ticket average and its schema has no unavailable value. A subtotal for known costs is recorded separately. Reported token totals use observed counts, with unknown fields and incomplete attempts counted separately.

Ticket latency comes from the prediction pipeline. It includes retrieval, Gemini calls, and prediction assembly, and excludes batch startup and file output. The evaluator reports mean, median, and nearest-rank P95 over measured tickets. The share within 15 seconds uses all tickets and is unavailable if any latency is missing.

## Internal artifacts

Every completed scoring run writes to its own directory under the Git-ignored `index/evaluation/` location. `predictions.jsonl` contains full internal predictions and may contain restricted developer fixes. `tickets.jsonl` contains per-ticket matches and telemetry. `diagnostics.json` contains aggregate diagnostics, including confusion matrices, available module accuracy, failures, latency, tokens, and cost coverage. Keep all three private. Terminal progress reports counts without ticket or gold text.

Only the official metrics document is written to the requested submission path. It is validated against [the supplied metrics schema](../data/schema/metrics.schema.json) before replacing the destination. The run does not generate the report.
