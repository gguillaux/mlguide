# AGENTS.md

Instructions for AI coding agents contributing to `mlguide`.

## Repository Layout (Single Source of Truth)

- `README.md` — GitHub landing hub only (hero header, badges, Mermaid roadmap, table linking to `docs/*`, compact starter picks). Do **not** duplicate full resource lists here.
- `docs/index.md` — MkDocs Material homepage (uses sibling relative links such as `courses.md`, **not** `docs/courses.md`).
- `docs/learning-paths.md` — Role-based ordered study paths.
- `docs/courses.md` — Online courses, MOOCs, graduate programs, and certifications.
- `docs/articles.md` — Engineering essays, field guides, and classic ML/DS articles.
- `docs/books-and-papers.md` — Books (AI/LLM, core textbooks, strategy, multi-language) and landmark papers.
- `docs/tools-and-libraries.md` — LLM/agent/eval/coding tools, ML libraries, cloud free tiers, and archived legacy tools.
- `docs/finance-ml.md` — Dedicated Quantitative Finance & ML track (avoid duplicating its entries across other pages; cross-link instead).
- `docs/labs.md` — Client-side interactive quant & ML simulators (`docs/javascripts/labs.js`).
- `docs/communities.md` — Practitioners, labs, blogs, newsletters, GitHub repos, meetups, podcasts, X/Twitter, and YouTube channels.
- `mkdocs.yml` — Material for MkDocs configuration; keep `nav` in sync if adding/renaming files in `docs/`.

## Editing Rules

1. **Preserve existing value:** Never delete valid existing resources (especially Quant Finance, multi-language books, and `PT-BR` entries) unless clearly dead; move retired tools/orgs into the relevant `<details>` archive block.
2. **Never fabricate URLs:** Verify new URLs against official sources before adding them.
3. **URL hygiene:** Use `https://` wherever supported, strip tracking parameters (`utm_*`, `ref=`, `ref_=`, `pf_rd_*`, `qid=`, `?si=`, `google.com/url?`), and normalize English Amazon URLs to `https://www.amazon.com/dp/<ASIN>/`.
4. **Consistent metadata & casing:** Use backticked tags (`Free`, `Paid`, `EN`, `PT-BR`, `ES`, `FR`) and canonical brand casing (`PyTorch`, `scikit-learn`, `MLflow`, `MXNet`, `OpenAI`, `DeepMind`).
5. **Formatting:** Follow `.markdownlint.json`, keep lists alphabetized where appropriate, and end every file with a single newline.
6. **HTML blocks in MkDocs:** Always add `markdown="1"` (or `markdown`) on any HTML container (`<div>`, `<details>`) that wraps Markdown syntax so Python-Markdown parses it properly.

## Verification

Before completing edits, check:

- All relative links resolve (`README.md` uses `docs/*.md`; `docs/*.md` uses sibling `*.md`).
- Zero tracking/redirect URLs, zero schemeless links, and zero duplicate URLs within the same file.
- `mkdocs.yml` and `.github/workflows/*.yml` are valid YAML and `.markdownlint.json` is valid JSON.
