# Contributing to ML Guide

Thank you for helping keep **ML Guide** accurate, high-signal, and up to date!

## What Belongs Here

We welcome resources with lasting educational or engineering value across:

- Classical Machine Learning, Deep Learning, Statistics, and MLOps
- LLMs, Reasoning Models, Post-Training, RAG, MCP, Agents, and Evaluations
- Vibe Coding and Agentic Software Engineering workflows & tooling
- Quantitative Finance & ML
- Multi-language ML ecosystems (Python, R, Julia, Go, Java, C#, Swift, C++, JS, Erlang, etc.) and Portuguese/Spanish/French resources

Please **avoid** submitting SEO listicles, promotional affiliate links, paywalled blogspam, or unmaintained wrapper repos.

## Entry Format

Match the existing style of the target page inside `docs/`:

- **Tables** (used for flagship Courses, Articles, and Tools): include title + canonical URL, provider/author, concise 1-line takeaway, and metadata tags (`Level`, `Cost`, `Lang`).
- **Annotated bullet lists**:

  ```markdown
  - **[Resource Name](https://canonical.url/)** — Concise 1-line takeaway explaining why it matters. `Free` `EN`
  ```

- Keep entries sorted alphabetically within each list (except ordered study paths and chronological landmark paper tables).

## URL Hygiene Rules

1. Always use `https://` when supported.
2. Remove tracking/session query parameters (`utm_*`, `ref=`, `ref_=`, `pf_rd_*`, `qid=`, `?si=`, Google redirect wrappers).
3. Normalize English Amazon book links to `https://www.amazon.com/dp/<ASIN>/`.
4. Confirm every new link loads cleanly before opening a PR.

## Workflow & Checks

- Add content directly to the appropriate page under `docs/` — avoid duplicating full link lists inside `README.md`.
- Preserve a single trailing newline at the end of every file.
- Pull requests automatically run:
  - **Markdown linting** (`.github/workflows/markdownlint.yml`)
  - **Link checking** via `lychee` (`.github/workflows/link-checker.yml`)
