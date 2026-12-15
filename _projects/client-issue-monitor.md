---
layout: project
title: Client Issue Monitor
pitch: A tool that reads project chat groups, spots client issues with an LLM and tracks each one until it is resolved.
status: Active
date: 2026-08-10 10:00:00 +0700
image: /assets/post/client-issue-monitor/cover.jpg
role: Lead Engineer
highlights:
  - Issues are detected, classified and de-duplicated from live chat
  - Postgres is the only database, and it also runs the job queue
  - An offline eval harness checks every prompt change before it ships
stack: [Bun, TypeScript, Hono, PostgreSQL, React, LLM]
---

A services company runs many client projects, and most of the day-to-day conversation with clients happens in chat groups. A complaint that appears at 4 pm on a Friday can sit unseen until Monday. This tool listens to those groups and turns the conversation into a list of issues that someone is responsible for. I built it from scratch, and it runs in production.

> This is a private internal tool. The page describes the approach and leaves the implementation out.
{: .prompt-info }

## How a message becomes an issue

![Issue pipeline](/assets/post/client-issue-monitor/monitor.png){: style="width:100%;max-width:440px;height:auto;display:block;margin:1rem auto" }

A message gateway passes each new chat message to the engine, which checks a shared secret and stores it. From there everything is a job in the database. An LLM works in three stages. Triage decides whether a batch of messages contains anything worth tracking. Classify gives the issue a type and a priority. Resolve decides whether a new message closes an issue that is already open. Before it creates anything, the model can search the open issues, so the same complaint raised twice in two batches ends up as one issue.

Around the LLM there is ordinary business logic. The tool knows working hours, so it does not count a weekend as silence. It detects when the team has replied, tracks the time limit for each priority, and flags issues that nobody has answered. If a message tags a manager, the issue is escalated, and a project can have several managers who are all tagged. Each project also gets a digest posted to its team chat.

## One database, no broker

The queue is a table in Postgres. Workers claim jobs with `FOR UPDATE SKIP LOCKED`, hold a lease while they work and retry with exponential backoff. A job that keeps failing is marked dead so someone can look at it. Each job carries an idempotency key, which means a webhook delivered twice does not produce two issues. The dashboard gets live updates through Postgres LISTEN/NOTIFY and server-sent events.

A broker would have been one more service to run and monitor, and the load here does not need one. Jobs, issues and users live in the same database, so a stuck job can be inspected with a plain SQL query.

> Moving the queue into the database only works because the workload is small. Chat traffic for a set of project groups is a good fit. A high-volume event stream would not be.
{: .prompt-warning }

## When the LLM or the database fails

Failures are classified. A rate limit or a timeout is retried. When the account runs out of credit, the pipeline pauses and the lost batches are backfilled once it is topped up, so no message is skipped silently. The worker also survives a dropped database connection, with process guards and restart policies, because a monitoring tool that dies quietly is worse than none.

## Evals before prompts change

Prompts for classification drift in odd ways, so every change is checked offline. The harness replays golden datasets of recorded conversations, with a hash check that stops a dataset from changing without notice. It matches predicted issues to expected ones with a greedy overlap score and runs lints on the datasets themselves. A full run costs a couple of cents. The tool drops media-only messages, so the scores are a floor.

The dashboard covers the open, resolved and closed counts over a date range, the issue list with filters kept in the URL, and project, group and contact management. Message retention is configurable, and evidence files such as spreadsheets and PDFs go to object storage.
