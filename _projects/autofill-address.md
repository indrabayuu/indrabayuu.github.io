---
layout: project
title: Autofill Address
pitch: A small API that turns a messy Indonesian address typed in one box into clean, structured fields.
status: Delivered
date: 2026-08-17 10:00:00 +0700
image: /assets/post/autofill-address/cover.jpg
role: Developer
highlights:
  - One free-text input, full structured address out
  - Checked against a geocoding service
  - Phone numbers normalised to international format
stack: [Go, LLM, MySQL]
---

Checkout forms with six address fields lose customers. This service lets users paste the whole address, for example a name, street, city, postcode and phone number in one line, and returns the pieces: street, kelurahan, kecamatan, kabupaten, province, postcode and phone number.

![Autofill flow](/assets/post/autofill-address/autofill.png){: w="700" }

An LLM reads the text and extracts the fields. A geocoding check then validates and completes the administrative regions, which is where Indonesian addresses usually go wrong.

> LLM output is a first guess. The geocoding check validates it before the service returns anything.
{: .prompt-warning } Phone numbers are converted to international format. The service is a single Go binary with one endpoint and a health check.

> It needs an LLM API key, a geocoding API key and a MySQL database. All three are set through environment variables, so no secret lives in the code.
{: .prompt-info }
