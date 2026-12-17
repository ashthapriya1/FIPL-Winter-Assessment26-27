# Ticket access control

The `view` command applies the assignment's role and ticket-assignment rules to an internal prediction. It returns a JSON view for one ticket.

## Role permissions

| Viewer | Direct or manual ticket | Technical ticket |
| --- | --- | --- |
| Client | Approved troubleshooting steps or manual status | A fixed technical escalation message |
| Support or functional staff | Approved troubleshooting steps or manual status | A short non-technical status based on the ticket's module |
| Developer without a matching assignment | Same view as support staff | Same view as support staff |
| Assigned developer | Same view as support staff | The short status, any approved public steps, and the restricted fix when present |

Technical content is granted only when the role is exactly `developer`, both identities are non-blank, and the strings match exactly. The comparison is case-sensitive and preserves whitespace. The prediction must also explicitly mark the ticket `technical_restricted` and set `requires_technical_team` to true. Contradictory records are handled conservatively. Role, user, and assignment claims within prediction or ticket data have no effect.

## Safe view construction

The renderer builds a new object with named fields. For direct and manual views it can carry over the module and clarity and solvability flags. It displays only exact matches from the approved public step and missing-information lists. Summaries and rewrites come from templates. It suppresses raw reasons, rewrites, citation quotes, retrieval information, and debug fields. The assigned developer view adds only the typed root cause, repair steps, and optional affected components. Unknown nested fields are excluded even for the assigned developer.

Source IDs and similar ticket IDs are kept in the internal prediction for traceability. Historical IDs can identify or help locate restricted records if another system exposes a source lookup, so this viewer omits them for every role. The viewer never retrieves or renders raw historical source records. A future source endpoint needs its own record-level authorization. [OWASP guidance on lookup IDs and static resources](https://cheatsheetseries.owasp.org/cheatsheets/Authorization_Cheat_Sheet.html)

The reader validates the entire UTF-8 JSONL file before returning a view. It rejects malformed JSON, invalid predictions, and duplicate IDs even if the requested ticket appears earlier in the file. Diagnostics go to stderr and give a line number where applicable without quoting record contents. Success writes one JSON object to stdout. The file is opened for reading and left intact.

## CLI examples

Run these commands from the repository root with the project's Python environment active. To try the documented example without calling Gemini, make a JSONL copy of the supplied example in the ignored local index directory.

```bash
mkdir -p index
python -c 'from pathlib import Path; import json; print(json.dumps(json.loads(Path("examples/prediction.example.json").read_text(encoding="utf-8"))))' > index/view-example.jsonl
python -m solution view --predictions index/view-example.jsonl --ticket-id T-90001 --role client
python -m solution view --predictions index/view-example.jsonl --ticket-id T-90001 --role support
python -m solution view --predictions index/view-example.jsonl --ticket-id T-90001 --role functional
python -m solution view --predictions index/view-example.jsonl --ticket-id T-90001 --role developer --user dev_18 --assigned-to dev_17
python -m solution view --predictions index/view-example.jsonl --ticket-id T-90001 --role developer --user dev_17 --assigned-to dev_17
python -m pytest -q tests/test_access_control.py
```

## Threat model and production boundary

This CLI demonstrates authorization using simulated trusted inputs. Anyone who can run it can supply both developer identity arguments. Anyone who can read the prediction JSONL can bypass the view and read the original prediction. Keep raw prediction files and historical sources internal and out of public web directories or download links.

A production server must authenticate the viewer, obtain their role and identity from server-side context, look up the assignment for the requested ticket in the database, and verify access to the ticket itself. Perform that check on every request, including requests for historical evidence. CLI filtering does not authenticate users or enforce production ticket ownership. [OWASP authorization guidance](https://cheatsheetseries.owasp.org/cheatsheets/Authorization_Cheat_Sheet.html)
