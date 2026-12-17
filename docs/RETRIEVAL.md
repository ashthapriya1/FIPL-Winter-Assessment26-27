# Milestone 2 retrieval

From the repository root in Git Bash, with your Python 3.10 environment active, run the following commands.

```bash
python -m pip install -r requirements.txt
python -m pytest -q
python -m solution index --tickets data/tickets/past_tickets.json
python -m solution.retrieval_smoke
```

The first hybrid build may download the public MiniLM model into the Hugging Face cache. It runs on the CPU and requires no API key. If the model cannot load or encode text, the retriever reports **keyword-only** mode and continues with BM25. A later run can upgrade a keyword-only index when the model becomes available.

## How ranking works

1. Each historical ticket or module note becomes one searchable document. The ticket text includes the issue and resolution, and its metadata keeps the original identifiers, module, resolution details and resolver role. The notes and resolved historical tickets are the only inputs to the index.
2. BM25+ ranks sources with shared query tokens. Case-insensitive tokenization keeps identifiers such as `FIN-AP-217` and `finance.ap.REOPEN_FLAG` whole.
3. MiniLM turns each document and query into a vector. The retriever normalizes the vectors and uses their dot product to calculate cosine similarity. It gives sources with positive similarity a semantic rank. MiniLM truncates long input, so BM25 also searches the full text of longer notes. [MiniLM model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
4. Reciprocal Rank Fusion adds a contribution based on each source's position in the two lists. Exact matches against the recorded error codes and configuration keys receive a configurable bonus, once per category. A matching portal module adds a small bonus to existing candidates. Source ID breaks ties. The final 0–1 relevance score is a ranking signal. [Reciprocal Rank Fusion paper](https://cormack.uwaterloo.ca/cormack/cormacksigir09-rrf.pdf)

## Use the retriever from Python

```python
from solution.retriever import HybridRetriever

retriever = HybridRetriever(exact_match_boost=0.4)
results = retriever.search("Supplier bill raises FIN-AP-217", portal_module="finance", top_k=3)
print(retriever.mode)
for evidence in results:
    print(evidence.id, evidence.source_type, evidence.relevance)
```

Reuse one retriever for a batch of queries. Each result has the full source text and metadata for internal use. The smoke script prints only the source IDs and scores.

The CLI writes `index/retrieval.npz`. It checks a fingerprint of the source data, the model name and revision, and the index format before reusing the saved vectors. A stale cache is rebuilt and replaced after the new archive is complete. BM25 initializes from the source text when the retriever opens. The unit tests use a fake embedding model and require no network.
