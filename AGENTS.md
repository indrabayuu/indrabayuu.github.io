# AGENTS.md

Personal blog at https://indrabayuu.github.io. Jekyll + `jekyll-theme-chirpy` 7.6 (gem, `~> 7.6`), deployed to GitHub Pages by `.github/workflows/pages-deploy.yml`.

## Layout

| Path | Purpose |
|---|---|
| `_posts/` | All posts: Articles and Research. `YYYY-MM-DD-slug.md` |
| `_projects/` | Project entries (collection, `/projects/:name/`). Empty for now |
| `_tabs/` | Sidebar pages: `articles`, `research`, `projects`, `about` (`order` sets position) |
| `_layouts/` | `section` (Articles and Research lists), `projects`, `project`, `home` |
| `_includes/` | `post-card`, `project-card`, `section-badge` |
| `assets/post/<slug>/` | Per-post images. Folder name matches the post slug |
| `assets/css/jekyll-theme-chirpy.scss` | Site style overrides on top of the theme |
| `categories.html`, `tags.html` | Redirects to `/articles/`. Theme breadcrumbs link here, and CI fails without them |

Do not edit `_site/` or `.jekyll-cache/`. `Gemfile.lock` is gitignored.

## Run locally

System Ruby is 2.6 and too old. Use the container:

```sh
podman run -d --rm --name blog-dev -p 4000:4000 -v "$PWD":/srv -w /srv ruby:3.3 \
  sh -c 'bundle install && bundle exec jekyll s -H 0.0.0.0'
```

- Site is at http://localhost:4000 once the build finishes.
- File changes are not always picked up. Run `podman restart blog-dev` after edits and wait for HTTP 200.
- Stop with `podman stop blog-dev`.

Run the CI check before pushing:

```sh
JEKYLL_ENV=production bundle exec jekyll b -d /tmp/_site
bundle exec htmlproofer /tmp/_site --disable-external --ignore-urls "/^http:\/\/localhost/"
```

## Write a post

Front matter:

```yaml
---
title: Post title
description: One-line summary
date: 2026-01-31 10:00:00 +0700
categories: [Article]        # or [Research]; exactly one
tags: [lowercase, hyphenated]
media_subpath: /assets/post/<slug>
image:
  path: /thumbnail.jpg       # relative to media_subpath
  alt: Short description
comments: true
---
```

- Category decides the section. `Article` shows on Articles, `Research` on Research. No other categories.
- Timezone is `+0700` (Asia/Jakarta).
- Tags feed the topic chips on section pages. Reuse existing tags before adding one.
- Add `math: true` for LaTeX. Add `mermaid: true` only if the post has a mermaid block.
- Images: `![alt](file.png){: w="700" }`. Put files in `assets/post/<slug>/`.
- Cover: 16:9 works best, license-free or self-made. Save as `thumbnail.jpg`.
- Last-modified date is set from git history by `_plugins/posts-lastmod-hook.rb`. Do not set it by hand.

### Research posts

Order: Introduction, Problem, Method, Results, then "Paper and code" with the DOI and a link to the repo folder. Keep it semi formal and in English. Use numbers from the paper's tables, not from prose that disagrees with them.

### Style

- Plain, direct English. No em dashes, bold labels, "not just X but Y", forced triads or staged openers. Run the `humanizer` skill on new prose.
- Diagrams: render to PNG and embed. Do not rely on live mermaid, which is hard to read at article width.

## Add a project

Create `_projects/<name>.md`, layout `project`:

```yaml
---
layout: project
title: Name
pitch: One-line pitch
status: Active               # Active | Delivered | In progress | Archived
date: 2026-01-31 10:00:00 +0700   # projects list newest first
role: My role
image: /assets/post/<name>/cover.jpg
highlights: [short bullet, short bullet]
stack: [Python, Rust]
---
```

## Git

- Conventional Commits, terse, imperative, subject at most 50 chars: `feat(research): add paper write-up`, `fix(ci): ...`, `style:`, `docs:`, `chore:`.
- Body only when the why is not obvious.
- Commit in logical batches. Push only when asked.
- Branch is `main`. Pushing triggers build, htmlproofer and deploy. A push that changes no files (for example a force-push after rewriting author emails) skips the workflow, and the branch-based Pages build then publishes the raw files. Re-run `Build and Deploy` manually to recover.

## Rules

- Do not remove `categories.html` and `tags.html` unless the Chirpy category and tag pages are also gone.
- Keep the Chirpy look. Prefer small overrides in `assets/css/jekyll-theme-chirpy.scss` over copying theme files.
- Do not commit secrets, `.env` files or personal contact details beyond what is already in `_config.yml`.
- Check that every new asset path resolves, since htmlproofer fails on broken internal links and images.
