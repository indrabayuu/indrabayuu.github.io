---
layout: project
title: AI Engineering Workspace
pitch: An internal platform where engineering teams share context with AI agents. I worked on the agent runtime and the QA hub.
status: Active
date: 2026-07-06 10:00:00 +0700
image: /assets/post/ai-engineering-workspace/cover.jpg
role: Contributor
highlights:
  - Agents run in their own sandbox with a network egress policy
  - Runs stream over a replayable event log, so a dropped connection loses nothing
  - A test script becomes official only after a published run passes
stack: [Python, FastAPI, LangGraph, NestJS, Rust, Tauri, PostgreSQL]
---

The platform gives a company's engineering teams a shared home for the things an AI agent needs to do useful work: a searchable knowledge base, a task backlog, specifications, a QA tool and a desktop app that runs coding agents. A team of engineers builds it. I worked on two parts, the agent runtime and the QA hub, and on a share of the web app and desktop app around them.

> This is a private internal platform. The page describes the approach and leaves the implementation out.
{: .prompt-info }

## Agent runtime

The platform server used to call the language model itself. That made every agent feature depend on server internals, so we moved agent execution into a separate Python service and removed the model code from the server.

![Agent runtime](/assets/post/ai-engineering-workspace/runtime.png){: style="width:100%;max-width:600px;height:auto;display:block;margin:1rem auto" }

Each run gets its own sandbox with a workspace directory. The sandbox has a network policy with a default action and allow and deny rules, so a run can only reach what its task needs. The runtime also handles admission control, so too many runs cannot start at once, and a reaper cleans up sandboxes that were left behind. The agent harness around the model covers the loop, tools, sub-agents, skills, retries and token accounting, and the model for each agent type is picked through a settings page.

Clients talk to the runtime over a WebSocket with a versioned message format. Every event is written to the database before it is sent. A client that loses its connection reconnects with the last event it saw and gets everything after that point. Old events are pruned later. A long agent run no longer depends on one connection staying up.

Runs also have to survive failures on our side. The service keeps working when a database connection drops, closes runs that were left open, and saves a draft when a run fails midway. Changes are checked with eval suites that include judges and a gate. We also replaced a reviewer agent with deterministic approval checks.

## QA hub

The QA hub holds stories, scenarios and test cases, and groups them into cycles and regressions. Cases can be run as mobile flows, browser scripts or API flows. Reports are rendered as PDF packages.

![QA loop](/assets/post/ai-engineering-workspace/qa.png){: style="width:100%;max-width:300px;height:auto;display:block;margin:1rem auto" }

Agents do the repetitive part of the work. An agent writes a case from a story, validates the script, runs it and heals it when a run fails. A script only counts as official once a published run passes, so a script an agent wrote but nobody has run cannot end up in a regression suite. The desktop app exposes the QA tools to the agent over a local MCP listener, and a deny list keeps the platform's own credentials out of QA sessions.

> An agent that tests software should not see the credentials of the platform it is working on. The deny list is part of the design, and the prompt does not carry it.
{: .prompt-tip }

After the redesign, the QA skills were rewritten into one core skill with thin task skills on top.
