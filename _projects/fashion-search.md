---
layout: project
title: Fashion Search Engine
pitch: Hybrid search for a luxury fashion catalog, built around a SPLADE model I fine-tuned on fashion queries.
status: Delivered
date: 2026-11-02 10:00:00 +0700
image: /assets/post/fashion-search/cover.jpg
role: Lead engineer
highlights:
  - Text, photo and assisted search in one engine
  - Fine-tuned SPLADE model, about 9 ms per query
  - Hard filters never bend, and the live catalog has the final word
stack: [Python, FastAPI, Qdrant, PostgreSQL, SPLADE, ONNX]
---

This engine serves a luxury fashion retailer, and it is the retrieval part of a larger CRM system. Fashion search is awkward for keyword engines. Customers type brand names without spaces, describe colour and material loosely, or send a photo. Store staff search with a customer's wishes in mind, and those wishes come with a budget and a size.

## How a query is answered

![Search pipeline](/assets/post/fashion-search/search.png){: w="700" }

The engine first reads what the query commits to: brand, category, colour, size, budget. Then several retrievers work in parallel. Dense text vectors capture meaning. A sparse model matches vocabulary and expands it. Image embeddings handle photos. Fuzzy and exact SKU lookup catch typos and product codes. Their rankings are merged with rank fusion.

The search index only suggests candidates. Every result is checked against the live catalog in the main database before it is shown. A product has to be active and have a valid price for the requested size and budget. Hard filters such as brand or budget are never relaxed. Products that miss a soft preference, for example a different colour, go to a separate alternatives list with the reason attached, so the customer sees why.

> Hard filters such as brand or budget are never relaxed to fill a result list. A short list that is correct beats a long one that is not.
{: .prompt-tip }

## The fine-tuned sparse model

Dense vectors are good at meaning and weaker at exact names, which matter a lot in fashion. A sparse SPLADE model keeps keyword precision and adds related terms, so "sunglasses" can also match "eyewear". Off-the-shelf models know little about luxury fashion, so I trained one.

![SPLADE training](/assets/post/fashion-search/splade.png){: w="700" }

Training ran in two stages. The first used a general e-commerce relevance dataset to learn what a search query is. The second used about 8,400 fashion judgments built from the retailer's own catalog, to learn brands, product types and local phrasing. The model was then exported to ONNX for serving. On held-out queries it scores about 76% nDCG@10 when reranking candidate products, and a query takes around 9 ms.

> The 76% nDCG@10 is for reranking a candidate set. Retrieving from the whole catalog with the sparse model alone scores much lower, at about 35%, which is why it runs next to the dense and image retrievers and not alone.
{: .prompt-warning }

## Evaluation

The engine has a frozen benchmark of 2,298 cases covering text, photo, assisted search, similar products and store-visit flows, each run at three speed presets. Every case ran without an error, and no case returned a product that broke a hard filter. Median latency is roughly 0.3 to 0.9 seconds depending on the preset and the task. 
> The labels are synthetic and only part of the catalog is judged. Use the scores to compare changes, not as absolute recall.
{: .prompt-warning }
