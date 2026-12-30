# Energy RAG Assistant

A local Python RAG prototype for fictional energy operations documents. It provides BM25 lexical retrieval by default, optional Amazon Titan embeddings with a persistent SQLite vector index, source-aware evidence, a loopback HTTP API, a reproducible retrieval benchmark, and optional Claude generation through Amazon Bedrock. It is not a production deployment.

## Quick start

Python 3.9+; the retrieval module and its tests use only the standard library. The core retrieval demo has no API key, model download, cloud account or paid service requirement.

Clone the repository and run the complete local validation:

```bash
git clone https://github.com/Charan-polineni/energy-rag-assistant.git
cd energy-rag-assistant
python -m unittest discover -v
python benchmark.py
python benchmark.py --expand
```

The benchmark prints Hit Rate@3 and MRR@3 for the five labeled synthetic questions, plus out-of-scope query behavior. The fixture is intentionally small; use it to reproduce the baseline, not to infer production retrieval quality.

```bash
python -m unittest -v test_retrieval
```

```python
from retrieval import retrieve

passages = ["Inspect pump pressure", "Review weather forecast", "Pump maintenance"]
print(retrieve("pump pressure", passages, k=2))
```

Expected result: `[("Inspect pump pressure", 2), ("Pump maintenance", 1)]`.

## Optional local text corpus

The CLI, HTTP API, and Titan vector-index builder use fictional examples by default. To ingest an authorized local text corpus, set `ENERGY_RAG_DOCS_DIR` to a directory containing UTF-8 `.txt` files (nested directories are supported). The loader uses sorted relative source IDs, skips symlinks and non-text files, rejects invalid UTF-8, and enforces limits of 1,000 files, 1 MB per file, and 10 MB total. Empty corpora are rejected.

Example on macOS/Linux:

```bash
export ENERGY_RAG_DOCS_DIR=./private-corpus
python demo.py "pump pressure"
python api.py --port 8080
```

PowerShell:

```powershell
$env:ENERGY_RAG_DOCS_DIR="./private-corpus"
python demo.py "pump pressure"
```

The corpus is read locally and is not copied into the repository. Keep confidential or employer data out of this public demo. These limits reduce accidental resource use; they are not malware scanning or a complete document-security boundary. When using Titan retrieval, rebuild the local vector index after changing the corpus.

## Run the local demo

```sh
python demo.py "pump pressure"
```

The demo searches three fictional maintenance records and prints matching
evidence as JSON lines. Each result includes the source filename, its
zero-based word offset and the passage. Try `--max-chars 100` to see how
the evidence budget can exclude a passage. The command exits with status
1 if nothing matches or fits. It runs locally without packages, API keys
or model calls.

![Energy RAG Assistant architecture](docs/architecture.svg)

*The pipeline returns verbatim source passages with offsets. If no suitable evidence fits the configured budget, it abstains instead of inventing an answer.*

To demonstrate domain vocabulary expansion, run
`python demo.py "photovoltaic production" --expand`. The optional flag
maps the two query terms to “solar” and “output” while preserving the
original terms. Both the demo and benchmark share these illustrative aliases.

## Run the local HTTP demo

Start the dependency-free server in a terminal:

```bash
python api.py --port 8080
```

From another terminal:

```bash
curl http://127.0.0.1:8080/health
curl -X POST http://127.0.0.1:8080/v1/answer \
  -H 'Content-Type: application/json' \
  -d '{"query":"pump pressure"}'
```

The answer endpoint returns a structured JSON result containing `status`,
`answer`, `citations` (source filename, zero-based word offset and verbatim
passage), and `reason`. With evidence, the answer is the retrieved passage text,
not generated advice. With no matching or budget-fitting evidence, the status
is `abstained` and the answer is null. Optional fields: `expand` (default false),
`k` (1–5, default 3), and `max_chars` (0–4000, default 4000). The character
budget applies to the serialized evidence, not the entire HTTP response.

```mermaid
flowchart LR
    Q[JSON question] --> V[Validate input]
    V --> B[BM25 and optional aliases]
    B --> E[Bounded evidence]
    E --> A[Verbatim passages and citations]
    E --> N[Abstain if no evidence fits]
```

The server is bound to 127.0.0.1 and accepts requests up to 8 KiB, with a
1000-character query limit. It has no authentication, TLS, production rate
limiting, or entitlement checks. Do not expose this reference server on a
network or use confidential operational documents. No external API calls or credentials are needed for this dependency-free demo.

## Measure retrieval on the demo data

Run `python benchmark.py` to score BM25 on five labeled questions and two
out-of-scope queries. Hit rate@3 is the share with the expected source in the
top three. MRR@3 rewards putting that source earlier and scores a miss as zero.

The synthetic benchmark returns 0.80 for both metrics. Both out-of-scope
queries return no hits. The missed query, “photovoltaic production,” illustrates
a limitation of lexical matching: the sample record uses “solar” and “output.”
Run `python benchmark.py --expand` to repeat the benchmark with those aliases.
These results describe a small local fixture. The optional aliases are explicit, one-hop mappings, not semantic embeddings; expanded results should be measured rather than assumed to improve general retrieval.

## Continuous validation

The Python validation workflow runs the dependency-free test suite and both benchmark modes on Python 3.9 and 3.12 for pull requests and pushes to main. Benchmark output is informational; the small synthetic fixture is not a production quality gate.

## Retrieval behavior

The ranker lowercases text, extracts ASCII alphanumeric tokens, and scores passages by the frequency of distinct query terms. Zero-overlap passages are excluded; ties preserve input order. An empty query returns no results. The result limit must be positive.

## Source-aware retrieval (BM25)

```python
from source_index import SourceIndex

index = SourceIndex({
    "pump-manual.txt": "Inspect pump pressure before starting.",
    "weather.txt": "Review the wind forecast.",
})
for hit in index.search("pump pressure"):
    print(hit.passage.source, hit.passage.start_word, hit.passage.text)
```

The index chunks named documents into overlapping word windows and ranks
them with BM25 (term rarity, frequency saturation, and length normalization).
Each result preserves the source ID and zero-based word offset; these
can be used to locate supporting passages. Scores are ranking signals,
not confidence probabilities. No matches returns an empty list.

Run all dependency-free tests with `python -m unittest discover -v`.

## Bounded evidence for generation

```python
from context import build_evidence

bundle = build_evidence(index.search("pump pressure"), max_chars=2000)
print(bundle.text)
print(bundle.citations)
```

This helper packages complete retrieved passages into JSON lines, keeps stable
source citations, and skips duplicate or oversized entries. Empty evidence
means a downstream assistant should abstain or retrieve more suitable passages.
The budget measures serialized characters, not model tokens. Treat document
text as untrusted data; serialization alone does not prevent prompt injection.

## Limitations and next steps

- Lexical matching misses synonyms and can favor repetitive passages.
- Scores are not calibrated confidence estimates.
- The default path is offline BM25 and evidence-only. Optional Bedrock modes provide Titan embeddings with local SQLite vector retrieval and Claude extractive generation. Semantic entailment verification, authentication and production deployment are not implemented.
- Future work: richer evaluation datasets, hybrid retrieval, and grounded answer generation with abstention.

Use synthetic or authorized documents only; do not commit operational secrets or confidential data.

## Grounded generation: offline default and optional Bedrock adapter

The `/v1/grounded-answer` route uses a deterministic mock by default, so the complete API and citation-validation path can be tested without credentials or cloud costs. Run `python -m unittest -v test_grounded_generation test_bedrock_adapter`. See [the generation contract and limitations](docs/mock-first-grounded-generation.md).

Start the local API and exercise the offline route:

```sh
curl -X POST http://127.0.0.1:8080/v1/grounded-answer \\\
  -H 'Content-Type: application/json' \\\
  -d '{"query":"pump pressure"}'
```

An optional Amazon Bedrock Claude adapter is also implemented below. It is selected with `ENERGY_RAG_GENERATION_PROVIDER=bedrock`; it is deliberately extractive and subject to the same citation validator and evidence-only fallback. The offline mock remains the default. Tests use fake clients and do not make AWS calls.

## Optional live Amazon Bedrock generation

The default provider remains the deterministic offline mock. To enable a live Claude call through Amazon Bedrock, install the optional SDK and configure AWS credentials using your normal AWS profile, IAM role, or environment-based credential chain:

```bash
python -m pip install -r requirements-bedrock.txt
export ENERGY_RAG_GENERATION_PROVIDER=bedrock
export AWS_REGION=us-east-1
# Optional override; default is Claude 3.5 Haiku on Bedrock
export BEDROCK_MODEL_ID=anthropic.claude-3-5-haiku-20241022-v1:0
python api.py --port 8080
```

On Windows PowerShell, use `$env:ENERGY_RAG_GENERATION_PROVIDER="bedrock"` and `$env:AWS_REGION="us-east-1"`. The AWS identity needs permission to invoke the selected Bedrock model in that region. Do not commit AWS keys or other credentials.

The live adapter sends the retrieved evidence to Claude and asks it to select one complete verbatim passage. The existing citation validator remains authoritative: generated paraphrases, unsupported citations, malformed responses, and provider failures are rejected and fall back to evidence-only output. This is intentionally conservative extractive generation; it does not yet claim semantic entailment or free-form synthesis. Live Bedrock calls can incur AWS charges. The offline test suite uses a fake Bedrock client and makes no cloud calls.

## Optional semantic retrieval with Titan embeddings

The default retriever remains dependency-free BM25. To build a local SQLite vector index using Amazon Titan Text Embeddings V2, install the optional Bedrock SDK, configure AWS credentials and a region, and run:

```bash
python -m pip install -r requirements-bedrock.txt
export AWS_REGION=us-east-1
python build_vector_index.py
export ENERGY_RAG_RETRIEVAL_PROVIDER=bedrock
python api.py --port 8080
```

The builder embeds the fictional demo passages and stores vectors locally in `data/energy_vectors.sqlite3`. The API embeds each query with the same Titan model and ranks stored passages by cosine similarity while preserving source names and word offsets. Override `BEDROCK_EMBEDDING_MODEL_ID` or `ENERGY_RAG_VECTOR_DB` if needed. Rebuild the index when the source documents or embedding model changes. Titan embedding requests and Claude generation requests can incur separate AWS charges. Unit tests use deterministic fake embeddings and do not call AWS.

The local SQLite store is intentionally small and single-node; it is not a managed vector database. The project now demonstrates an optional embedding/vector retrieval path, but does not claim production scale, semantic entailment verification, or a deployed service.


## Compare retrieval before and after a change

Run `python retrieval_regression.py --demo` to compare two fictional document
versions with different alias settings. The overall hit rate is 0.8 in both
runs, but the wind query loses its expected source and the solar query gains
one. The command exits with code 1 because a labeled source was lost.

For local UTF-8 text corpora, provide two directories and a JSON object mapping
each question to its expected relative source ID, for example
`{"pump pressure": "pump.txt"}`.

```bash
python retrieval_regression.py --baseline-dir before --candidate-dir after --labels labels.json
```

Use `--expand-baseline` or `--expand-candidate` to enable the demo aliases
for either run. `--k` defaults to 3. Exit code 0 means no labeled source was
lost, 1 means at least one was lost, and 2 indicates invalid input. The report
includes ranks and gains as well as losses. It checks source retrieval for
positive labels only. It does not evaluate answer quality or abstention.

## Public energy retrieval benchmark

Run `python eia_benchmark.py` to compare BM25, local hashed lexical embeddings
and reciprocal rank fusion on 32 EIA articles and 64 labeled questions.
See [the methodology, source attribution and measured results](benchmarks/eia/README.md)
and [the per-question report](benchmarks/eia/results.json).
The embedding baseline uses no pretrained semantic model or cloud service.

## Design decisions

Use BM25 as the offline baseline so retrieval can be inspected without credentials. The hashed vector comparison is lexical. Optional Titan and Claude adapters demonstrate an AWS integration path and can incur charges.

A trained embedding model and a larger independently labeled question set would better assess semantic retrieval. Production deployment would also need authentication, authorization, observability and managed infrastructure.


## Optional FastAPI and LangGraph interface

Run the offline API with `python -m pip install -r requirements-api.txt` followed by `python -m uvicorn fastapi_app:app --host 127.0.0.1 --port 8080`. See the [setup, routing diagram, tests and local Docker instructions](docs/fastapi-workflow.md).
