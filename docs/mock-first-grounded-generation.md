# Mock-first grounded generation

This milestone adds a provider-neutral adapter contract without making cloud
calls or introducing credentials. `MockExtractiveAdapter` is deterministic
and offline. It demonstrates the call boundary and the behavior expected from
a future Bedrock-compatible adapter.

## Contract

`generate_grounded_answer(index, question, adapter)` retrieves bounded
evidence, calls the adapter, and validates its output. A result is one of:

- `grounded`: non-empty answer is a verbatim substring of every cited
  evidence passage and every citation resolves to the retrieved source/offset.
- `evidence_fallback`: the adapter fails or returns malformed/unsupported
  output; the service returns a retrieved passage with its source citation.
- `abstained`: retrieval finds no evidence or the evidence budget cannot fit
  any passage.

The mock returns the first retrieved passage verbatim. It does not establish
semantic relevance or entailment. String containment verifies provenance
against supplied text, not that the text answers the question. Production
semantic validation, prompt-injection defenses, provider timeouts, structured
provider schemas, and human review remain future work.

## Run locally

```bash
python -m unittest -v test_grounded_generation
python -m unittest discover -v
```

No API keys, network access, model downloads, or cloud resources are required.
