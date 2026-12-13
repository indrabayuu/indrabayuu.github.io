---
layout: project
title: Tengran
pitch: One Rust binary for Indonesian and English search plus personalized recommendations, with no separate database, Python or GPU.
status: In progress
date: 2026-12-13 10:00:00 +0700
image: /assets/post/tengran/cover.jpg
role: Author
highlights:
  - Hybrid BM25 and dense search for mixed Indonesian and English queries
  - Recommendations from implicit ALS, with a popularity fallback for cold starts
  - One process with local storage and CPU inference
stack: [Rust, SQLite, Tantivy, USearch, OpenVINO]
---

Most Indonesian shops and apps get search from a hosted service built for English, or they stitch together a search engine, a vector database and a Python model server. Tengran packs that into one process. It takes structured JSON over HTTP and handles mixed-language queries such as `sepatu running ringan`.

> Open source under Apache-2.0: [github.com/indrabayuu/tengran](https://github.com/indrabayuu/tengran). It is still in progress, and the current release is `v0.1.0`.
{: .prompt-info }

## How it fits together

![Tengran architecture](/assets/post/tengran/tengran.png){: w="700" }

Documents go through a background job queue, so writes are durable and idempotent. SQLite holds the documents and events, Tantivy builds the BM25 index and USearch holds the vectors. The embedding model, Bekko a25m, runs on CPU through OpenVINO, so the box needs no GPU.

> Run one server process per data directory. The first start downloads and verifies the pinned embedding model, so wait for `/health/ready` before indexing.
{: .prompt-tip }

## Search

A collection declares its searchable text, filterable fields, field weights, synonyms and which fields to embed. Each request picks a mode:

- `lexical`: BM25 with Indonesian and English stemming, protected terms, quoted phrases and bounded fuzzy matching for typos
- `dense`: semantic similarity over 384, 256, 128 or 64 dimensions
- `hybrid`: both lists merged by weighted reciprocal rank fusion

Filters decide eligibility before ranking, and every result says why it matched (`lexical_match`, `semantic_match`). Synonyms are yours to define, for example mapping `sepatu lari` to `running shoes`.

```sh
curl -X POST "$TENGRAN_URL/v1/collections/products/search" \
  -H "Authorization: Bearer $TENGRAN_KEY" \
  -H 'Content-Type: application/json' \
  -d '{"query": "running shoes ringan", "mode": "hybrid", "limit": 10,
       "filters": {"must": [{"field": "active", "op": "eq", "value": true}]}}'
```

## Recommendations

The app sends interaction events, and the collection decides how much each one counts. A click can be a small signal that fades with a 14-day half-life, a purchase can weigh 10 with a 90-day half-life, and a favorite stays until cleared. Once there is enough evidence, Tengran trains an ALS model in the background. A new model only goes live if it passes a temporal validation check. Between full fits, new interactions update the user factors, and new users or collections without a model get popularity-based results. The response reports `strategy` and `fallback_reason`, so you can tell the two apart.

## Latency

Warm hybrid search over synthetic bilingual records, measured through the HTTP API on an Apple M1 with 8 GiB RAM:

| Documents | Concurrent requests | Median | p95 | Peak memory |
| --- | --- | --- | --- | --- |
| 50,013 | 1 | 70 ms | 149 ms | 742 MiB |
| 100,013 | 1 | 131 ms | 140 ms | 780 MiB |
| 100,013 | 4 | 349 ms | 533 ms | 780 MiB |

> These are small runs on a shared development host. A small deployment can start with 2 CPU cores and 4 GiB RAM, but that has not been validated as a minimum. Document length, traffic, indexing and training decide what your workload needs.
{: .prompt-warning }

## Operations

> The API secret is shown once when you create the key. Save it, and keep it in your backend.
{: .prompt-danger }

API keys are scoped to a collection and to `read`, `write`, `events`, `recommend` or `admin` actions. Backup and restore are built into the CLI, and actor erasure removes a user's identity from stored events.

```sh
tengran keys create --global --actions admin --data-dir ./data
tengran serve --data-dir ./data
tengran backup create --output ./backup --data-dir ./data
```
