---
layout: project
title: Fashion CRM
pitch: A CRM that helps store staff remember customers, follow up on time and know who to contact when a new product arrives.
status: Delivered
date: 2026-09-15 10:00:00 +0700
image: /assets/post/fashion-crm/cover.jpg
role: Lead engineer
highlights:
  - Store visits become structured customer memory
  - Product to customer targeting with a reason for each match
  - Separate roles for store staff and administrators
stack: [Python, FastAPI, React, TypeScript, PostgreSQL]
---

In a luxury store, the relationship matters more than the single sale. A customer asks about a bag, says the budget is tight this month and leaves. Whether that conversation leads to a sale later often depends on whether someone remembers it. This CRM is built for that. It serves a luxury fashion retailer and runs with a dashboard for store staff and administrators.

## What it does

![CRM flow](/assets/post/fashion-crm/crm.png){: w="700" }

- Staff record a store visit: what the customer wanted, the budget, the brands they like and how they reacted to products. A visit can include reference photos.
- Each visit feeds a customer profile with a timeline of visits, purchases and app activity, plus follow-ups with deadlines so none are forgotten.
- Search inside a visit uses the customer's stated needs, so staff can find suitable products while the customer is still in the store.
- When a new product arrives, the system finds customers whose earlier interest fits it. Each customer is labelled as a match or a weak match, with a short explanation that points back to the visit it came from.
- Staff can contact customers directly from the profile, and campaigns respect each customer's contact preferences.

## Business rules that shape it


> A recommendation has to say why. Staff do not act on a score they cannot explain, so every positive reason is tied to something the customer actually said.
{: .prompt-tip }

> Search is a hint, not a record. Customer identity, purchases and permissions come from the main database, never from the search index.
{: .prompt-info }

- Superadmins manage stores, team accounts, audit logs, search tuning and visit options. Store workers see only the stores they are assigned to.
- Failed background updates raise a notification and can be retried from an admin page, so a hiccup does not quietly leave data out of date.
- The interface supports English and Indonesian.

> The search side of this system is described in [Fashion Search Engine](/projects/fashion-search/).
{: .prompt-info }
