# Token Usage and Cost Analysis

Full-dataset agent run that produced the submitted `output.csv` (500 requests). The agent in `code/main.py` is a deterministic, stdlib-only program with no LLM/API calls; this evaluator likewise makes no model calls. Usage of the separate coding assistant used during development is not part of this run and is not counted.

| model provider | model name | model calls | input tokens | output tokens | total tokens | est. cost (USD) |
|---|---|---:|---:|---:|---:|---:|
| none (deterministic agent) | none | 0 | 0 | 0 | 0 | 0.00 |

- Requests in run: 500
- Total model calls: 0
- Total tokens: 0 (input 0 + output 0)
- Average tokens per request: 0.00
- Estimated total cost: $0.00
- Estimated cost per request: $0.00

Per-model breakdown: the single row above is the complete breakdown -- no model was called. There is no nondeterminism from a model in this run; results are fully reproducible with `python3 code/main.py`. No API keys or credentials are used or stored.
