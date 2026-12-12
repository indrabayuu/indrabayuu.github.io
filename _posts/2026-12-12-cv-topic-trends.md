---
title: Ten years of computer vision research, read with BERTopic and an LLM
description: Topic modeling on 21,000 CVPR, ICCV and WACV papers from 2013 to 2023, with Gemini turning keyword lists into readable topic names
date: 2026-12-12 09:30:00 +0700
categories: [Research]
tags: [nlp,bertopic,lda,llm,gemini,computer-vision,topic-modeling]
media_subpath: /assets/post/cv-topic-trends
image:
  path: /thumbnail.jpg
  alt: An aurora seen from the International Space Station
comments: true
mermaid: true
---

## Introduction

Computer vision moves fast. A reviewer judging novelty, or a researcher picking a direction, needs to know what is popular, what faded, and what is still steady. Reading thousands of papers per year is not an option, so we asked whether topic modeling can show the shape of a field.

This post summarizes our paper in *Jurnal ELTIKOM* (June 2026), written with Setio Basuki, Zamah Sari and Masatoshi Tsuchiya. We analyzed CVPR, ICCV and WACV papers from 2013 to 2023.

## Problem

Topic modeling has been used to track trends in cybersecurity, IoT, blockchain, medicine and more. For computer vision the picture is thin. Only two earlier studies covered it, and we saw four gaps:

1. Few studies look at computer vision on its own.
2. The big conferences are rarely used as the source.
3. Most studies stop at keyword lists, and newer tools like LLMs are not used to make topics readable.
4. Nobody compared topics found from titles against topics found from abstracts.

A list like "object, model, method, approach, dataset" does not tell a reader anything about a field. We wanted topics that read like real research areas.

## Method

```mermaid
flowchart TB
    d[("21,146 papers<br/>CVPR, ICCV, WACV<br/>2013-2023")] --> pre[Preprocessing]
    pre --> t[Titles]
    pre --> a[Abstracts]
    t & a --> bt["BERTopic<br/>(Cohere embeddings)"]
    t & a --> lda[LDA]
    bt --> kw[Topic keywords]
    lda --> kw
    kw --> llm["Gemini<br/>topic labels"]
    kw --> ev["Evaluation<br/>coherence + human judgment"]
```

### Data

21,146 papers from the Computer Vision Foundation open access archive: CVPR, ICCV and WACV between 2013 and 2023. We used only titles and abstracts.

![Papers per conference and year](distribution-conferences.png)

### Topic models

We ran two models on each conference and year, once on titles and once on abstracts:

- LDA, the classic probabilistic model. It is fast and it needs the number of topics in advance.
- BERTopic, which embeds each document (we used Cohere embeddings), clusters the embeddings, then extracts keywords for each cluster.

### Making topics readable

Keywords such as "federated, client, privacy, gradient" are understandable to an expert but not friendly. We sent each keyword list to Gemini 1.5 Pro and asked it for a short topic name. The LLM only touches the keywords, never the full papers.

### Evaluation

Two checks. Internal validity is the coherence score for 1 to 10 topics. External validity is human judgment of whether the keywords describe real computer vision topics. To see how the field changed, we grouped years into early (2013 to 2015), middle (2016 to 2019) and recent (2020 to 2023).

## Results

### BERTopic beats LDA

BERTopic reached higher peak coherence than LDA for every conference.

![Coherence of BERTopic and LDA on abstracts](coherence-abstract.png)
_Coherence on abstracts for 1 to 10 topics. Solid blue lines are BERTopic and dotted red lines are LDA._

Human judgment agreed. LDA on titles returned generic words such as "method", "model", "approach" and "dataset", which could describe any machine learning paper. BERTopic returned terms specific to computer vision, like "tracking", "optical flow" or "pose estimation". LDA became more competitive on abstracts, but its keywords stayed on the surface with little variation.

### Abstracts tell more than titles

A title has 10 to 20 words and an abstract up to 250, so abstracts give the models more to work with. Trends were easier to read from abstracts for both methods.

### How the field moved

The BERTopic keywords show the shift clearly:

- Early years (2013 to 2015): classic image processing, such as deblurring and denoising in CVPR 2013 and 2014, saliency and gaze in CVPR 2015, and tracking and detection.
- Middle years (2016 to 2019): deep learning takes over. Visual question answering and image description appear in 2016, then neural architecture topics, reinforcement learning, and vision plus language.
- Recent years (2020 to 2023): federated learning and privacy show up across CVPR and ICCV, alongside continual learning in 2021, plus transformers and generative models.

![Topic frequency over time on abstracts](overtime-abstract-1.png)
_Topic frequency over time with Gemini-generated labels. Generative and self-supervised topics grow fastest, with "Zero shot learning with generative models" rising steeply toward 2023._

### The LLM helps, with a warning

Gemini labels made the topics much easier to read, and the labels agree with the keyword-level trends. The paper lists real limits. Labels depend on the prompt, the same prompt can give different labels on different runs, and the LLM sees only keywords so it can lose context. Fixing temperature and passing some representative document text to the model are the obvious improvements.

The paper also points at a next step: topics tell you what a field studies, but researchers also want the algorithms, datasets and scores behind them. Combining topic modeling with information extraction could produce a live leaderboard per topic.

## Paper and code

- Paper: [Detecting Research Evolution and Trends in the Computer Vision Domain using Topic Modeling and Large Language Models](https://doi.org/10.31961/eltikom.v10i1.2098), Jurnal ELTIKOM, Vol. 10 No. 1, 2026, pp. 24-36.
- Code, data and notebooks: [indrabayuu/research](https://github.com/indrabayuu/research/tree/main/cv-topic-trends). The Gemini scripts were written for an early SDK version and may need updates to run today.
