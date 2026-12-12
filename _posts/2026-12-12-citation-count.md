---
title: Predicting citation counts from why authors cite
description: A paper's future citations are partly written in its own citing sentences. A citation-function model on ICLR papers reaches 98% accuracy on high, medium and low groups
date: 2026-12-12 09:10:00 +0700
categories: [Research]
tags: [nlp,xgboost,bert,scientometrics,citation,peer-review,iclr]
media_subpath: /assets/post/citation-count
image:
  path: /thumbnail.jpg
  alt: A barred spiral galaxy photographed by Hubble
comments: true
mermaid: true
---

## Introduction

When an author cites a paper, they have a reason. Maybe they are defining a concept, building on the cited work, using its dataset, pointing out a weakness, or claiming to beat it. Researchers call this the *citation function*: the intent behind a citation.

This post summarizes a paper from our group at Universitas Muhammadiyah Malang with Toyohashi University of Technology, presented at ICAICTA 2024. Our question was whether those intents, read from the text of a paper, can predict how many citations the paper will receive a year after it is published.

## Problem

Peer review is overloaded. Over 3 million articles are published every year, reviewers are tired, and the time spent reviewing papers that end up rejected adds up to millions of hours. Tools that help reviewers judge a paper's likely impact could take some of that load.

There is plenty of work on citation count prediction, mostly using metadata, altmetrics or network features. As far as we could find, nobody had used the reason behind a citation as the main predictor, even though it says a lot about how a paper positions itself. We also chose to predict the count one year after publication, because earlier studies show the first years of citations are a good indicator of long-term impact.

## Method

```mermaid
flowchart LR
    iclr[("ICLR 2017-2020<br/>5,156 papers")] -->|keep accepted only| acc[("1,722 accepted papers")]
    ss[Semantic Scholar API] -->|citations 1 year after publication| tgt["Target: citation count"]
    acc --> tgt

    acc --> cs["Citing sentence features<br/>(20: BERT labels by citation function)"]
    acc --> rs["Regular sentence features<br/>(20: same labels, non-citing text)"]
    acc --> rf["Reference-based features<br/>(24: venue / type counts of references)"]
    cs & rs & rf --> comb["Combination<br/>(64 features)"]

    tgt --> norm["Normalize to scale 1-10"]
    cs & rs & rf & comb --> norm
    norm --> grp["Group by target:<br/>low 1-3 · medium 4-6 · high ≥7"]

    grp --> reg["Regression per group<br/>Feature selection + XGBoost Regressor"]
    grp --> clf["Classification low / medium / high<br/>Feature selection + XGBoost<br/>(oversampling on training data)"]
    reg --> m1["RMSE, MAE"]
    clf --> m2[Accuracy]
```

### Data

The dataset is ICLR 2017 to 2020, 5,156 submissions. We kept only the 1,722 accepted papers, since the goal is to predict impact for papers that get published. Citation counts came from the Semantic Scholar API, collected one year after each paper's publication date so that papers from different years are comparable.

### Features

Three groups of predictors, all derived from citation functions:

1. Citing sentence features. Every sentence with a citation mark is labeled by a BERT-based model into 18 citation functions, such as definition, use, extend, weakness, and dominant. Two more features (other, and the count of citing sentences) make 20.
2. Regular sentence features. The same labeling applied to sentences without a citation mark, again 20 features.
3. Reference-based features. 24 counts taken from the reference list: total references, references from the last three years, arXiv papers, and papers from venues such as NeurIPS, ICML, CVPR and ACL.

The combination predictor uses all 64.

*Citing paper dominant*, the feature that matters most later, marks a sentence where the paper claims to do better than the work it cites, like "our method surpasses BM3D by 0.7 dB".

### Targets and models

Citation counts range from zero to thousands, so we scaled the target to 1 to 10 and split papers into low (1 to 3), medium (4 to 6) and high (7 and above). Then two tasks:

- Regression with XGBoost Regressor inside each group, scored by RMSE and MAE.
- Classification of low, medium and high with XGBoost, scored by accuracy. The classes are imbalanced, so we oversampled the training data by randomly duplicating minority-class papers.

Both used Chi-square feature selection.

## Results

### Classification

| Predictor | Original data | Oversampled |
|---|---|---|
| Citing sentence | 92.33% | 97.55% |
| Regular sentence | 92.33% | 98.22% |
| Reference-based | 92.64% | 97.78% |
| Combination | 92.64% | 98.33% |

Oversampling moved every predictor by about five points. The combination predictor is best at 98.33% but needs 55 features, while the regular sentence predictor gets 98.22% with only 18.

### Regression

Within each group, errors are on the 1 to 10 scale:

- High-count papers: RMSE 0.37 and MAE 0.32 with the citing sentence predictor, which is where the model works best.
- Low-count papers: RMSE about 0.65 and MAE about 0.5, best with the regular sentence or reference-based predictors.
- Medium-count papers: RMSE between 0.76 and 0.88, MAE between 0.57 and 0.67.

### Which features matter

The feature that keeps coming back is *citing paper dominant*. It is rare in the data, since few sentences claim superiority outright, yet it shows up among the top ten features in the low and high regression groups and in every classification setup. Four of the top ten features in both groups reflect dominance, either of the citing paper or of the cited one. Other strong signals were cited paper success, cited paper weakness, citing paper use and citing paper future work.

This fits how computer science papers are written: authors often state that their work beats earlier methods, and those claims carry information about the paper's later impact.

### What's next

We want to test whether the same features can find "sleeping beauty" papers, which sit unnoticed for years before getting cited a lot.

## Paper and code

- Paper: [Predicting Citation Counts with Machine Learning: A Citation Function Approach](https://doi.org/10.1109/ICAICTA63815.2024.10763344), 11th International Conference on Advanced Informatics: Concept, Theory and Application (ICAICTA), IEEE, 2024.
- Code, data and notebooks: [indrabayuu/research](https://github.com/indrabayuu/research/tree/main/citation-count).
- Companion post: [Predicting review sentiment from citation functions](/posts/review-aspect-sentiment/), which uses the same features on peer-review aspects.
