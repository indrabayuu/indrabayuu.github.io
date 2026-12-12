---
title: Detecting mental health frames in Indonesian tweets
description: A BERT model that sorts Indonesian tweets about mental health into seven frames, and how GPT-4 paraphrasing lifted accuracy from 80% to 92%
date: 2026-12-12 09:00:00 +0700
categories: [Research]
tags: [nlp,bert,indobert,twitter,mental-health,gpt-4,topic-modeling]
media_subpath: /assets/post/mental-health-frames
image:
  path: /thumbnail.jpg
  alt: A group therapy circle
comments: true
mermaid: true
---

## Introduction

People talk about mental health on X (Twitter) all the time, and reported mental health problems in Indonesia rose during COVID-19. A tweet can be a joke about burnout, a question about whether an online consultation is worth the money, or an argument against the idea that seeing a psychologist means something is wrong with you. All of them contain the words "mental health", and they are very different conversations.

This post summarizes a paper I wrote with Nico Ardia Effendy and Setio Basuki, published in *Khazanah Informatika* in February 2025. We built a model that reads an Indonesian tweet and tells you which *frame* of the mental health conversation it belongs to.

## Problem

Earlier Indonesian studies on this topic were mostly sentiment analysis: positive, neutral or negative, with at most three classes, and mostly classical machine learning. A sentiment label cannot tell you whether people are asking for help, complaining about cost, or pushing back on stigma. As far as we could find, nobody had built a classifier or run topic detection on mental health frames in Indonesian text.

We borrowed the frames from Pavlova and Berkers, who studied how Twitter defines mental health, and added one label of our own:

| Frame | What the tweet is about |
|---|---|
| Awareness | Personal awareness of mental health, including mental illness |
| Feelings and Problematization | Expressing feelings such as anxiety or stress |
| Classification | Naming conditions, symptoms or diagnoses |
| Accessibility and Funding | Access to and the cost of mental health services |
| Stigma | Society's stigma toward mental health problems |
| Service | Seeking or offering help |
| Youth | Mental health problems of teenagers |
| Others | Anything that fits none of the above |

"Others" matters because real tweets are messy. A tweet like "Glad to hear you're in an office that's better for your physical and mental health" mentions the keyword but belongs to no frame. Dropping those tweets would hide how the data really looks.

Two examples from the dataset: "Jangan remehkan mental health issue" ("Do not underestimate mental health issues") is Awareness, and "stop berpikir kl org yg ke psikolog itu punya masalah mental health" ("Stop thinking that people who go to a psychologist have mental health issues") is Stigma.

## Method

```mermaid
flowchart LR
    raw[("29,068 raw tweets")] -->|random selection| unl[("3,828 tweets<br/>unlabeled")]
    frames["Frames (Pavlova & Berkers, 2020):<br/>Accessibility and Funding · Awareness · Classification ·<br/>Feelings and Problematization · Service · Stigma · Youth<br/>+ Others"] -.-> lab
    unl --> lab["Manual labeling<br/>3,828 tweets labeled"]
    lab --> pre[Data preprocessing]
    lab -->|paraphrase each tweet| gpt[GPT-4] --> aug[Augmented data]

    pre --> topic
    pre --> s1
    pre --> s2
    aug --> s3

    subgraph topic ["Topic detection (paper only)"]
        direction TB
        t1[LDA]
        t2[LSI]
        t3[HDP]
    end
    topic --> kw[Keyword analysis]

    subgraph cls ["Classification"]
        direction TB
        s1["Stage 1<br/>Others vs. non-Others"]
        s2["Stage 2<br/>7 frames"]
        s3["Stage 3<br/>7 frames + augmented data"]
    end
    tech["BoW / TF-IDF / n-grams<br/>FastText / GloVe / BPE<br/>BERT"] -.-> cls
    cls --> eval[Performance evaluation]
```

### Data

We collected 29,068 Indonesian tweets from 2020 to 2023 using the keywords "kesehatan mental" and "mental health". Labeling all of them was not realistic, so two people labeled a random sample. Some tweets used vocabulary neither of us could interpret, and we dropped them, which left 3,828 labeled tweets.

![Label distribution of the 3,828 labeled tweets](distribution-8-class.png)
_Label distribution. Stigma has only 98 tweets, while Others has 1,152._

### Preprocessing

Lowercase everything, remove tags, links, punctuation and emojis, expand slang (for example "krn" to "karena", "dmn" to "dimana") using a colloquial Indonesian lexicon, then remove stop words.

### Models

We compared three families:

- Classical representations (BoW, TF-IDF, 2-grams, 3-grams) trained with a neural network.
- Non-contextual embeddings (FastText, BPE, GloVe) fed into a BiLSTM.
- Contextual embeddings from two pretrained models: `indolem/indobert-base-uncased`, trained on general Indonesian text, and `indolem/indobertweet-base-uncased`, trained on Indonesian tweets.

All experiments used a 90/10 train and test split.

### Three stages

Stage 1 is a binary task, Others against the seven frames. Stage 2 classifies the seven frames on the original data. Stage 3 repeats stage 2 with augmented data. The labeled set is imbalanced, so we asked GPT-4 to paraphrase tweets from the five thinnest frames (Classification, Accessibility and Funding, Service, Stigma and Youth). That brought the data to 7,028 rows.

![Label distribution after GPT-4 augmentation](distribution-augmented.png)
_After augmentation, the five thin frames are much closer to the big ones._

### Topic detection

Separately, we ran LDA, LSI and HDP on the tweets of each frame and read the top 10 keywords. Each keyword was marked related, neutral or unrelated to the frame's definition.

## Results

IndoBERTweet was the best model in every stage.

| Stage | Task | Accuracy | Macro F1 |
|---|---|---|---|
| 1 | Others vs. rest | 81% | 73% |
| 2 | 7 frames, original data | 80% | 73% |
| 3 | 7 frames, with augmentation | 92% | 91% |

Some details behind that table:

- The Twitter-trained IndoBERTweet beat the general IndoBERT in every stage. In stage 1, general IndoBERT reached 70% accuracy against 81% for IndoBERTweet. Tweets are short and informal, and a model that has read tweets handles that better.
- Augmentation helped nearly every model. TF-IDF went from 71% to 86% and general IndoBERT from 67% to 87%, so much of the jump comes from the data.
- Compared with earlier Indonesian studies that reported 58% to 91% accuracy on two or three labels, our 92% covers seven labels. The comparison is rough because the datasets and tasks differ.

For topic detection, LDA gave the most useful keywords: the highest number of related words and none that were unrelated. LSI found almost as many related words but also many neutral ones. HDP did worst, with the most neutral and unrelated words. LDA's keywords were still dominated by "mental" and "health" plus frame-specific words such as "counseling" and "psychologist" for Service. Looking at single words can mislead, and a topic model that works on phrases or n-grams is the natural next step.

## Paper and code

- Paper: [Automatic Categorization of Mental Health Frame in Indonesian X (Twitter) Text using Classification and Topic Detection Techniques](https://doi.org/10.23917/khif.v10i2.3328), Khazanah Informatika, Vol. 10 No. 2, 2025.
- Code, data and notebooks: [indrabayuu/research](https://github.com/indrabayuu/research/tree/main/mental-health-frames). Account handles were removed from the shared data. The topic detection code is not in the repository.
