# EIA retrieval benchmark

This snapshot contains text from 32 U.S. Energy Information Administration
Energy Explained articles, collected on 2026-12-29. The source URLs are in
`sources.json`. Images, tables, navigation and scripts were excluded.
The article text is attributed to EIA. See [EIA's reuse guidance](https://www.eia.gov/about/copyrights_reuse.php)
for the public-domain policy and exceptions for third-party material.

The 64 hand-written questions each identify one intended source. Questions
were written after reading the source topics and often share vocabulary with
their target. Some related articles may also answer a question. These labels
are a small illustrative set and should not be treated as independent expert
judgments or a measure of production accuracy.

From the repository root, run

```sh
python eia_benchmark.py
python eia_benchmark.py --output benchmarks/eia/results.json
```

The comparison chunks documents using the existing SourceIndex defaults.
BM25 ranks passages and retains the first occurrence of each source. The
embedding baseline uses deterministic hashed word and character-trigram
features with cosine similarity. It is a lexical vector representation,
not a pretrained semantic model. Hybrid retrieval combines the top 50 source
rankings from both methods using reciprocal rank fusion with constant 60.
Hit rate and MRR are measured at the requested source cutoff (default 3).
The JSON report includes every query's rank or null for a miss.

This benchmark uses no cloud calls, API keys or paid services. Optional
Bedrock embeddings in the main application may incur AWS charges. Results
here do not evaluate generated answers, abstention or model quality.

## Measured results

| Method | Hit rate@3 | MRR@3 | Misses |
| --- | ---: | ---: | ---: |
| BM25 | 0.9844 | 0.9167 | 1 |
| Hashed lexical embedding | 0.9844 | 0.8464 | 1 |
| Hybrid RRF | 1.0000 | 0.9115 | 0 |

BM25 missed the steam-in-a-nuclear-station question. The hashed vector
baseline missed the kilowatt versus kilowatt-hour question. Hybrid recovered
both at the cutoff, while its MRR was slightly below BM25 on this set.
See `results.json` for all ranks and the exact questions.
