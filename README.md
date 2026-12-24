<div align="center">

# ML Guide

**A curated, multi-language knowledge hub for Machine Learning, LLMs, and Vibe / Agentic Coding.**

[![Awesome](https://awesome.re/badge.svg)](https://awesome.re)
[![Deploy Docs](https://github.com/gguillaux/mlguide/actions/workflows/deploy-docs.yml/badge.svg)](https://github.com/gguillaux/mlguide/actions/workflows/deploy-docs.yml)
[![Link Checker](https://github.com/gguillaux/mlguide/actions/workflows/link-checker.yml/badge.svg)](https://github.com/gguillaux/mlguide/actions/workflows/link-checker.yml)
[![Markdown Lint](https://github.com/gguillaux/mlguide/actions/workflows/markdownlint.yml/badge.svg)](https://github.com/gguillaux/mlguide/actions/workflows/markdownlint.yml)
[![License: CC0-1.0](https://img.shields.io/badge/License-CC0_1.0-lightgrey.svg)](LICENSE)
[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](CONTRIBUTING.md)

</div>

This repository centralizes high-signal courses, articles, books, papers, libraries, and communities across **four core tracks**: Classical ML & Deep Learning, Large Language Models & Agents, Vibe Coding & Agentic Software Engineering, and Quantitative Finance — with strong multi-language and Portuguese (`PT-BR`) coverage. Browse the searchable docs site at **[gguillaux.github.io/mlguide](https://gguillaux.github.io/mlguide/)**.

---

## Learning Roadmap

```mermaid
flowchart LR
    A["Classical ML & Stats"] --> B["Deep Learning Foundations"]
    B --> C["LLM Internals & Post-Training"]
    C --> D["Agentic Systems & Evals"]
    E["Vibe Coding (Prototyping)"] --> F["Agentic Engineering (Production)"]
    D <--> F
    B --> G["Quant Finance & ML"]
```

---

## Explore the Guide

| Section | What You'll Find |
| :--- | :--- |
| **[Learning Paths](docs/learning-paths.md)** | Ordered roadmaps for ML Engineers, LLM/Agent Engineers, Vibe Coders → Agentic Engineers, and Quant Finance practitioners |
| **[Courses](docs/courses.md)** | 2024–2026 LLM, Agent, MCP, and Vibe Coding courses alongside classic ML, DL, MLOps, degrees, and certifications |
| **[Articles & Field Guides](docs/articles.md)** | Engineering essays, foundational academic articles (Sutton, Karpathy, Olah, Anthropic), evals, and agentic coding guides |
| **[Books & Papers](docs/books-and-papers.md)** | Modern AI engineering & multi-language ML books plus 45+ landmark papers (ML, DL, CV, LLMs, RL, agents, causal inference) |
| **[Tools & Libraries](docs/tools-and-libraries.md)** | Modern ML, LLM inference, agent, MCP, eval, and AI coding tools, plus cloud free tiers and archived legacy libraries |
| **[Quant Finance & ML](docs/finance-ml.md)** | Dedicated track for financial ML books, execution papers, XVA, AAD, theses, degrees, certifications, and quant communities |
| **[Interactive Labs](docs/labs.md)** | Client-side simulators for Markowitz Efficient Frontier, Black-Scholes/Greeks/AAD, and IRS CVA exposure profiles |
| **[Communities & Media](docs/communities.md)** | Practitioners, research labs, blogs, GitHub reference repos, meetups, podcasts, X/Twitter, and YouTube channels |

---

## Featured Starter Picks (2026 Edition)

| Track | Start Here |
| :--- | :--- |
| **Classical ML & DL** | [Machine Learning Specialization](https://www.coursera.org/specializations/machine-learning-introduction) · [Practical Deep Learning for Coders](https://course.fast.ai) |
| **LLMs & Agents** | [Hugging Face LLM Course](https://huggingface.co/learn/llm-course) · [Building Effective Agents](https://www.anthropic.com/engineering/building-effective-agents) |
| **Vibe → Agentic Coding** | [Vibe Coding 101 with Replit](https://www.deeplearning.ai/short-courses/vibe-coding-101-with-replit/) · [Claude Code Best Practices](https://www.anthropic.com/engineering/claude-code-best-practices) |
| **Quant Finance & ML** | [Advances in Financial Machine Learning](https://www.amazon.com/dp/B079KLDW21/) · [Quantitative Risk Management](https://qrmtutorial.org/) |

---

## Docs Site (MkDocs Material)

Browse the live site at **[https://gguillaux.github.io/mlguide/](https://gguillaux.github.io/mlguide/)**. The `docs/` folder is configured for [Material for MkDocs](https://squidfunk.github.io/mkdocs-material/) via [`mkdocs.yml`](mkdocs.yml) with light/dark mode, instant search, and Mermaid rendering:

```bash
pip install mkdocs-material
mkdocs serve
```

Automated deployment to GitHub Pages is configured in [`.github/workflows/deploy-docs.yml`](.github/workflows/deploy-docs.yml).

---

## Contributing & Maintenance

- **Suggest a resource:** Open a [Resource Suggestion issue](.github/ISSUE_TEMPLATE/resource-suggestion.yml) or submit a pull request.
- **Submission guidelines:** Read [`CONTRIBUTING.md`](CONTRIBUTING.md) for format, URL hygiene, and quality standards.
- **AI coding agents:** Read [`AGENTS.md`](AGENTS.md) before modifying repository files.
- **Automated checks:** Weekly & PR link validation via [`lychee`](.github/workflows/link-checker.yml) and formatting checks via [`markdownlint`](.github/workflows/markdownlint.yml).
- **Author:** [gguillaux](https://gguillaux.github.io/ggx/)
- **License:** Dedicated to the public domain under [CC0-1.0](LICENSE).
