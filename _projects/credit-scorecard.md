---
layout: project
title: Vehicle-Loan Credit Scorecard
pitch: Credit risk scorecards for vehicle-backed loans at a regional lender, trained and deployed end to end on Altair RapidMiner.
status: Delivered
date: 2026-12-01 10:00:00 +0700
image: /assets/post/credit-scorecard/cover.jpg
role: Lead Engineer
highlights:
  - Separate scorecards per data source and vehicle type
  - Chronological split with an out-of-time test
  - Output is approve, review or reject, tuned on risk limits
stack: [Altair RapidMiner, Python, H2O, Logistic regression]
---

A regional lender gives loans against cars and motorbikes. Credit officers decide on each application by hand, and the lender wanted a score to back that decision. I built the models from scratch on Altair RapidMiner, from the first dataset to a service the loan system can call.

> This is a private project for a client. The page describes the approach and leaves the data, features and results out.
{: .prompt-info }

## Problem

The score had to be simple enough for a credit officer to understand. That ruled out one large model. The lender asked for fewer than ten features per model and for three outcomes: approve, review or reject. Every applicant has a different amount of history, so I built separate scorecards for each data source, such as the applicant's profile, the vehicle used as collateral and the credit bureau record. Each source has its own car and motorbike version.

## Method

![Scorecard pipeline](/assets/post/credit-scorecard/scorecard.png){: style="width:100%;max-width:520px;height:auto;display:block;margin:1rem auto" }

The unit of analysis is a loan cycle. A loan is eligible when it has run long enough to show how the borrower pays and has exactly one car or motorbike as collateral. The target looks at both the first months and the most recent months of repayment and takes the worse one, so a borrower who paid well and then stopped is not labelled good. The classes are good and not good.

Data is split by time, with the oldest loans in training, the next in testing and the newest held out as an out-of-time set. A random split would let the model see the future, which is not how a scorecard is used.

Each feature is binned with an optimal binning method that limits the number of bins and the minimum share of loans in each one, and then converted to weight of evidence. Missing values and categories that were never seen in training get their own bins, so a new value at scoring time never breaks the model. One regional risk feature is a smoothed default rate by area. It is fitted with cross-fitting on the training set, so a loan's own outcome does not leak into its own feature.

The model is a logistic regression, trained in RapidMiner with cross-validation. The intercept is recalibrated on the test set and the coefficients are turned into integer points, on a scale where a fixed number of points doubles the odds. Cutoffs for review and approve are searched on the test set under two limits, one on how many good borrowers are rejected and one on how many not-good borrowers are approved.

## Results

Discrimination is modest. On the out-of-time set, AUC falls between roughly 0.6 and 0.7 across the scorecards, and the collateral scorecards are the weakest. Repayment depends on much that no application form captures, and the scorecards are consistent with that.

The out-of-time check also shows where the models lean on the past. A few motorbike scorecards drifted between the training period and the newest loans. The smallest segment, which has only a few hundred out-of-time rows, shows the largest gap between predicted and observed rates. A large share of applications lands in the review band, so the tool narrows the officers' work and does not replace them.

> A scorecard with an AUC around 0.65 is still useful when the decision is a three-way triage. It would not be good enough to approve or reject every application on its own.
{: .prompt-warning }

## Deployment

Each scorecard runs as a REST service on the RapidMiner server, next to endpoints that return the points table for an applicant. A small admin front end wraps the services, and filling in the application data automatically from the loan system is a planned addition.
