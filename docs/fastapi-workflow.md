# Optional FastAPI and LangGraph interface

The default application uses the local BM25 index and a deterministic mock
generator. It does not need AWS credentials or make model calls.

```sh
python -m pip install -r requirements-api.txt
python -m uvicorn fastapi_app:app --host 127.0.0.1 --port 8080
```

Open http://127.0.0.1:8080/docs for the interactive API. The routes are
`GET /health`, `POST /v1/answer` and `POST /v1/grounded-answer`.
For example, submit `{"query":"pump pressure"}` to either POST route.
Optional fields are `k` (1–5), `max_chars` (0–4000) and `expand` (boolean).
Invalid fields and out-of-range values receive HTTP 422. Request bodies are
buffered with an 8 KiB maximum; larger bodies receive HTTP 413.

```mermaid
flowchart LR
    A[8 KiB body limit] --> B[FastAPI request validation]
    B --> C[LangGraph route]
    C --> D[Evidence-only answer]
    C --> E[Grounded answer and citation validation]
    D --> F[JSON response]
    E --> F
```

The graph routes requests to the existing answer functions. It does not
implement autonomous agents or semantic entailment checks. The grounded route
uses the mock adapter by default. Applications can inject an index and adapter
through `create_app`; a live provider may incur charges.

Run the optional integration tests after installing the dependencies.

```sh
python -m unittest -v test_fastapi_app
```

To run the local container:

```sh
docker build -f Dockerfile.api -t energy-rag-api .
docker run --rm -p 127.0.0.1:8080:8080 energy-rag-api
```

This is a local demonstration. It has no authentication, authorization, TLS
or production rate limiting. The body limit bounds request buffering but is
not a substitute for upstream connection, concurrency or rate controls. Keep
the port bound to localhost and use synthetic or authorized data. Add these
controls before exposing the service to a network.
