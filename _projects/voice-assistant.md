---
layout: project
title: Mobile Banking Voice Assistant
pitch: A voice agent inside a mobile banking app that understands what the customer wants, takes them to the right screen and never moves money on its own.
status: Active
date: 2026-12-01 10:00:00 +0700
image: /assets/post/voice-assistant/cover.jpg
role: Lead engineer
highlights:
  - Low latency Indonesian voice conversation
  - Read-only by design, the customer always confirms
  - Evaluated on cheap models first to keep cost down
stack: [Python, LiveKit, Amazon Transcribe, MCP, DeepEval]
---

Many companies now add AI to their products, and a voice assistant is turning into a standard feature. Banking is a harder setting for it. The assistant has to understand what a customer means, answer quickly and stay inside strict compliance rules.

> This is a private project for a bank. The page describes the approach and leaves the implementation out.
{: .prompt-info }

## Why a cascaded voice pipeline

I chose the classic chain of speech to text, an LLM, then text to speech instead of a single speech-to-speech model. It costs less per conversation, and the text in the middle lets the agent hand work to other LLMs, such as an advisor model or specialised workers. LiveKit provides the real-time layer. Its SDKs on the app and the server make low latency audio easy and still allow low level customisation.

![Voice pipeline](/assets/post/voice-assistant/voice.png){: w="700" }

## The voice stack

- Speech recognition has to cope with noisy places and with Indonesian, which few providers handle well. Amazon Transcribe gave the best accuracy for Indonesian in my tests.
- Turn detection decides whether the customer has finished, is still talking or has paused to think. Without it the assistant either interrupts people or waits too long.
- Text to speech has to sound natural, respond fast and speak Indonesian. I picked a third party provider for this.
- Replies are kept short. This makes the conversation feel better and also lowers the synthesis bill.

> Test speech recognition on real Indonesian audio recorded in noisy places before you pick a provider. Accuracy differs a lot between vendors.
{: .prompt-tip }

## The agent

The model is only as useful as what it sees, so most of the work is about controlling its context.

- Tools appear only when needed. Extra tools are exposed after the agent calls a related skill, so the model never faces one huge tool list.
- The conversation is compacted automatically past a threshold, and old tool messages of low value are dropped.
- Small steering messages are injected as `system` messages to nudge the agent toward the likely next step.
- An MCP server sits inside the bank's own backend. It can be adapted to each bank's services and gives the agent richer information without custom glue in the agent.
- Prompt caching is always on.

> Give the model less to look at. A short, relevant context beats a long one in both cost and behaviour.
{: .prompt-tip }

## Safety and compliance

![Guardrail flow](/assets/post/voice-assistant/guard.png){: w="700" }

> The agent has read-only access to every tool. It cannot start a transaction.
{: .prompt-danger }

When a customer says they want to transfer money, the assistant opens the transfer screen in the existing banking app and fills in the account, amount and type. The customer reviews it and confirms with the usual authentication, the same as without a voice assistant. The same mechanism opens forms for loans or deposits and collects the details they need.

> Personal data is redacted before it reaches the model or the logs, to meet compliance requirements.
{: .prompt-warning }

## Evaluation

I wrote a set of scenarios and run them with DeepEval. The loop starts on a small, cheap model and tunes tool definitions, the system prompt and skills until behaviour is right. Then the model moves up to a medium one and finally the target model. A setup that works on a small model should only get better on a larger one, and each tuning round stays inexpensive.

> Tune on the cheapest model first and move up only when behaviour is right. Prompts and tools that hold up on a small model rarely break on a larger one.
{: .prompt-tip }

![Evaluation loop](/assets/post/voice-assistant/eval.png){: w="700" }
