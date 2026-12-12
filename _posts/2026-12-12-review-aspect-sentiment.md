---
title: Predicting review sentiment from citation functions
description: Can a paper's citations predict whether a reviewer will praise its replicability or criticize its clarity? Results from 7 review aspects on ICLR papers
date: 2026-12-12 09:20:00 +0700
categories: [Research]
tags: [nlp,xgboost,peer-review,sentiment-analysis,citation-function,iclr]
media_subpath: /assets/post/review-aspect-sentiment
image:
  path: /thumbnail.jpg
  alt: The main reading room of a large library
comments: true
mermaid: true
---

## Introduction

A peer review is more than a score. At ICLR, reviewers also mark each paper as positive or negative on a set of aspects: motivation, originality, clarity, soundness, substance, replicability and meaningful comparison. Those marks say where a paper is strong and where it falls short.

This post summarizes a paper in *Kinetik* (November 2024) by Setio Basuki, Zamah Sari, Masatoshi Tsuchiya and me. It is a companion to the [citation count paper](/posts/citation-count/), and it reuses the same features to ask a different question: can we guess a reviewer's sentiment on each aspect by looking only at the paper?

## Problem

Reviewing does not scale. Submissions keep growing, reviewers get fewer and more tired, and personal bias creeps in. Work on technology-assisted peer review tries to ease that by predicting paper quality, final decisions or review scores.

Two weaknesses show up in the existing work. Reviews and final decisions do not always agree. And many models use the review text itself as input, which defeats the purpose: if a reviewer has already written the review, the tool saves nothing. A useful tool has to work from the paper's content.

So the task here is to predict the positive or negative sentiment of each review aspect from the paper alone.

## Method

```mermaid
flowchart LR
    p[("5,156 papers<br/>ICLR 2017-2020")] --> f["Citation functions and<br/>predictors extraction"]
    r[("5,156 peer review results<br/>(text and sentiment)")] --> a["Aspect sentiment extraction<br/>from review text"]
    f --> d[("Final dataset for predicting<br/>review aspect sentiment")]
    a --> d
    d --> train[("Training data")]
    d --> test[("Testing data")]

    subgraph xgb ["XGBoost settings"]
        direction TB
        m1["1. Original data + Chi-square"]
        m2["2. + Oversampling"]
        m3["3. + Hyperparameter tuning"]
    end

    train --> ml[ML algorithm] --> model[ML model]
    xgb -.-> ml
    test --> model
    model --> ev["Performance evaluation<br/>Accuracy and top-feature analysis"]
```

### Data

The data is ICLR 2017 to 2020 with its reviews. The sentiment of each aspect comes from the review results. Not every paper has a value for every aspect, and the summary aspect was missing from the dataset altogether, so we ended up with seven aspects and different paper counts for each.

Each paper has one to three reviewers. To avoid noisy labels we kept only papers where the reviewers agreed. Two positive marks for clarity were kept, one positive and one negative were dropped.

| Aspect | Positive | Negative | Total |
|---|---|---|---|
| Motivation | 734 | 150 | 884 |
| Originality | 571 | 291 | 862 |
| Clarity | 425 | 447 | 872 |
| Soundness | 447 | 446 | 893 |
| Substance | 286 | 560 | 846 |
| Replicability | 34 | 471 | 505 |
| Meaningful comparison | 118 | 595 | 713 |

### Features

The features come from citation functions, the reason behind each citation, such as definition, use, extend, weakness or dominant. There are three predictors:

- Citing sentences: sentences with a citation mark, labeled into 18 functions, plus a count of citing sentences.
- Regular sentences: the same labels applied to sentences without a citation mark.
- Reference-based: counts from the reference list, such as recent references and papers from specific venues.

A fourth predictor combines the three.

### Models

XGBoost classifier with Chi-square feature selection and an 80/20 split, run in three settings: the original data, with random oversampling, and with oversampling plus hyperparameter tuning per aspect.

## Results

Best accuracy for each aspect:

| Aspect | Accuracy |
|---|---|
| Replicability | 97.74% |
| Motivation | 94.03% |
| Meaningful comparison | 93.93% |
| Originality | 85.21% |
| Substance | 79.94% |
| Clarity | 61.22% |
| Soundness | 61.11% |

Balancing the data helps a lot. The original data gave the lowest accuracy in every aspect. Oversampling raised it, and tuning the XGBoost hyperparameters gave the final improvement.

The aspects that tie closely to citations are easy to predict. A reviewer's view on meaningful comparison follows from sentences that compare, contrast, build on, use or extend earlier work, and those are exactly the citation functions the model sees. The best predictor for Replicability was the regular sentence predictor with 17 attributes, and the combination predictor was best for five of the seven aspects.

Clarity and soundness are close to a coin flip. Whether a paper is well organized and easy to follow depends on the whole text, and sentence-level citation labels cannot capture that. Soundness depends on the experiments and analysis, which citations say little about.

Across the best models, reference-based features appeared most often among the important features (89 times), followed by regular sentences (83) and citing sentences (65).

The practical takeaway for authors is mild but real: the way you cite earlier work is visible to reviewers, so cite deliberately. For the next step we plan to use the same labeling scheme to predict citation counts, which became the [citation count paper](/posts/citation-count/).

## Paper and code

- Paper: [Predicting the Sentiment of Review Aspects in the Peer Review Text using Machine Learning](https://doi.org/10.22219/kinetik.v9i4.2042), Kinetik, Vol. 9 No. 4, 2024, pp. 409-420.
- Code, data and notebooks: [indrabayuu/research](https://github.com/indrabayuu/research/tree/main/review-aspect-sentiment).
