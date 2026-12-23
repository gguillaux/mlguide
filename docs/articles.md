# 📝 Articles & Field Guides

Essential essays, architectural blueprints, and practitioner field guides covering LLM engineering, context engineering, agentic workflows, evaluations, vibe coding, and classic ML/DS lessons.

---

## LLM, Context Engineering & Agent Systems (2024–2026)

| Article / Guide | Author / Source | Key Takeaway |
| :--- | :--- | :--- |
| **[Building Effective Agents](https://www.anthropic.com/engineering/building-effective-agents)** | Anthropic Engineering | Canonical distinction between deterministic *workflows* (chaining, routing, parallelization, evaluator-optimizer) and autonomous *agents* — start simple. |
| **[Effective Context Engineering for AI Agents](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents)** | Anthropic Engineering | Moves beyond prompt engineering to managing the finite attention budget (*context rot*), compaction, subagent isolation, and tool design. |
| **[Demystifying Evals for AI Agents](https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents)** | Anthropic Engineering | How to evaluate multi-turn, state-changing agents with environment-based grading harnesses instead of brittle string checks. |
| **[Effective Harnesses for Long-Running Agents](https://www.anthropic.com/engineering/effective-harnesses-for-long-running-agents)** | Anthropic Engineering | Initializer vs. coding-agent pattern and durable file-based handoffs for cross-session continuity. |
| **[What We Learned from a Year of Building with LLMs](https://applied-llms.org/)** | Applied LLMs (Yan, Bischof, Frye, Husain, Liu, Shankar) | Practical lessons from production builders spanning prompting, RAG, evals, fine-tuning, and operational strategy. |
| **[Patterns for Building LLM-based Systems & Products](https://eugeneyan.com/writing/llm-patterns)** | Eugene Yan | End-to-end engineering patterns: evals, RAG, fine-tuning, caching, guardrails, and defensive UX. |
| **[AI Evals: Everything You Need to Know](https://hamel.dev/blog/posts/evals/)** | Hamel Husain & Shreya Shankar | Trace-first error analysis, axial coding for failure modes, code-based assertions, and validating LLM-as-a-judge ([FAQ](https://hamel.dev/blog/posts/evals-faq/)). |
| **[Agents](https://huyenchip.com/2025/01/07/agents)** | Chip Huyen | Systems-level breakdown of planning, tool use, memory, failure modes, and real-world agent evaluation. |
| **[Understanding Reasoning LLMs](https://magazine.sebastianraschka.com/p/understanding-reasoning-llms)** | Sebastian Raschka (*Ahead of AI*) | Clear technical guide to test-time compute scaling, RLVR, distillation, and DeepSeek-R1 style reasoning models. |
| **[LLM Powered Autonomous Agents](https://lilianweng.github.io/posts/2023-06-23-agent/)** | Lilian Weng | Influential literature-backed synthesis of planning, memory, and tool-use architectures. |
| **[The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/)** | Jay Alammar | The classic visual walkthrough of self-attention and Transformer architecture. |
| **[The Illustrated DeepSeek-R1](https://newsletter.languagemodels.co/p/the-illustrated-deepseek-r1)** | Jay Alammar | Visual intuition for how reinforcement learning produces emergent reasoning traces in LLMs. |

---

## Vibe Coding & Agentic Software Engineering (2025–2026)

> **Vibe Coding vs. Agentic Engineering**
>
> - **Vibe Coding** works best for *hackathons, throwaway prototypes, and personal MVPs*: prompt in natural language, iterate quickly, and optimize for speed over reading every line.
> - **Agentic Engineering** applies to *production software*: write a clear spec first (`spec.md` / plan), isolate tasks, inspect diffs, run automated tests and linters as executable checks, and keep human ownership of architecture and security.

| Article / Guide | Author / Source | Key Takeaway |
| :--- | :--- | :--- |
| **[Not All AI-Assisted Programming Is Vibe Coding](https://simonwillison.net/2025/Mar/19/vibe-coding)** | Simon Willison | Defines the crisp boundary: accepting unreviewed code is vibe coding; reviewing, testing, and owning AI-assisted code is software engineering. |
| **[Vibe Engineering](https://simonwillison.net/2025/oct/7/vibe-engineering/)** | Simon Willison | Explores how experienced engineers apply rigorous QA, architecture, and tooling while orchestrating coding agents. |
| **[What Is Agentic Engineering?](https://simonwillison.net/guides/agentic-engineering-patterns/what-is-agentic-engineering/)** | Simon Willison | Clarifies the shift from single-turn autocomplete to delegating multi-step engineering tasks to autonomous coding agents. |
| **[Agentic Engineering Patterns](https://simonwillison.net/guides/agentic-engineering-patterns/)** | Simon Willison | Living field guide of repeatable patterns for working safely and effectively with coding agents (TDD, git, subagents, verification). |
| **[Agentic Engineering](https://addyosmani.com/blog/agentic-engineering/)** | Addy Osmani | Practical guide to moving from consumer-grade vibe coding to reliable, team-ready agentic software delivery. |
| **[My LLM Coding Workflow Going into 2026](https://addyosmani.com/blog/ai-coding-workflow/)** | Addy Osmani | Spec-first planning, task decomposition, reviewable PR-sized iterations, and managing AI-introduced technical debt. |
| **[Claude Code: Best Practices for Agentic Coding](https://www.anthropic.com/engineering/claude-code-best-practices)** | Anthropic Engineering | Persistent repo memory (`CLAUDE.md`), giving agents executable verification checks, context compaction, and permission guardrails. |

---

## Foundational Academic Essays & Research Articles

| Year | Article / Essay | Author / Source | Key Takeaway |
| :---: | :--- | :--- | :--- |
| 2015 | **[Understanding LSTM Networks](https://colah.github.io/posts/2015-08-Understanding-LSTMs/)** | Christopher Olah | Iconic visual explanation of gating and long-range memory in sequence models. |
| 2015 | **[The Unreasonable Effectiveness of Recurrent Neural Networks](https://karpathy.github.io/2015/05/21/rnn-effectiveness/)** | Andrej Karpathy | Classic accessible demonstration of character-level sequence modeling. |
| 2019 | **[The Bitter Lesson](http://www.incompleteideas.net/IncIdeas/BitterLesson.html)** | Rich Sutton | Why general methods leveraging computation consistently outperform human-engineered domain heuristics over time. |
| 2019 | **[A Recipe for Training Neural Networks](https://karpathy.github.io/2019/04/25/recipe/)** | Andrej Karpathy | Disciplined step-by-step debugging and training methodology to avoid silent neural net bugs. |
| 2020 | **[Zoom In: An Introduction to Circuits](https://distill.pub/2020/circuits/zoom-in/)** | Chris Olah et al. (Distill) | Foundational essay launching modern mechanistic interpretability of neural circuits. |
| 2021 | **[A Mathematical Framework for Transformer Circuits](https://transformer-circuits.pub/2021/framework/index.html)** | Nelson Elhage et al. (Anthropic) | Decomposes attention heads, residual streams, and induction heads in Transformers. |
| — | **[Rules of Machine Learning: Best Practices for ML Engineering](https://developers.google.com/machine-learning/guides/rules-of-ml)** | Martin Zinkevich (Google) | 43 pragmatic engineering rules for shipping and iterating on production ML systems. |

---

## Classic ML, Data Science & Engineering (English)

- **[Amazon's Machine Learning University Goes Public](https://www.amazon.science/latest-news/machine-learning-course-free-online-from-amazon-machine-learning-university)** — Announcement opening Amazon's internal ML courses to the public. `EN`
- **[Cornell - Machine Learning Can Predict Market Behavior](https://news.cornell.edu/stories/2020/08/study-machine-learning-can-predict-market-behavior)** — Research highlight on ML models forecasting financial market behavior. `EN`
- **[Data Science and the Art of Persuasion](https://hbr.org/2019/01/data-science-and-the-art-of-persuasion)** — Harvard Business Review on communicating insights and driving executive adoption. `EN`
- **[Four Ways Data Science Goes Wrong and How Test-Driven Data Analysis Can Help](https://www.predictiveanalyticsworld.com/machinelearningtimes/four-ways-data-science-goes-wrong-and-how-test-driven-data-analysis-can-help/6947/)** — Applying test-driven principles to avoid silent data bugs. `EN`
- **[HBR - Data Scientist: The Sexiest Job of the 21st Century](https://hbr.org/2012/10/data-scientist-the-sexiest-job-of-the-21st-century)** — Historic 2012 essay defining the modern data scientist role. `EN`
- **[HBR - What Great Data Analysts Do — and Why Every Organization Needs Them](https://hbr.org/2018/12/what-great-data-analysts-do-and-why-every-organization-needs-them)** — Case for disciplined exploratory analysis and decision support. `EN`
- **[Kedro — McKinsey's Open-Source Data Science Framework](https://kedro.org/)** — Software engineering principles for reproducible data pipelines. `EN`
- **[Ludwig (Uber Open-Source Repo)](https://github.com/ludwig-ai/ludwig)** — Declarative, low-code deep learning framework originally built at Uber. `EN`
- **[Neuropod (Uber ATG Inference Engine)](https://github.com/uber/neuropod)** — Multi-framework deep learning inference engine repository. `EN`
- **[Open-Sourcing Polynote: An IDE-Inspired Polyglot Notebook](https://netflixtechblog.com/open-sourcing-polynote-an-ide-inspired-polyglot-notebook-7f929d3f447)** — Netflix Tech Blog on reproducible Scala/Python notebooks. `EN`
- **[Tech Skills of Tomorrow: Machine Learning](https://www.pluralsight.com/blog/machine-learning/tech-skills-tomorrow-machine-learning)** — Overview of foundational skills for ML practitioners. `EN`
- **[Tracking Social Issues and Topics in Presidential Speeches](https://tlfvincent.github.io/2015/10/23/presidential-speech-topics/)** — Applied NLP topic modeling case study. `EN`
- **[Zero-Shot Learning: An Introduction](https://www.learnopencv.com/zero-shot-learning-an-introduction/)** — Conceptual overview of classifying unseen classes without labeled examples. `EN`

---

## Portuguese Articles (`PT-BR`)

- **[A melhor forma de adotar a IA](https://hbrbr.com.br/a-melhor-forma-de-adotar-a-ia/)** — Harvard Business Review Brasil guide on organizational AI adoption. `PT-BR`
- **[Analisando dados com KNIME](https://medium.com/@datalivre/descubra-a-plataforma-de-an%C3%A1lise-de-dados-knime-8218ccbea431)** — Hands-on introduction to visual data analytics with KNIME. `PT-BR`

---

<details markdown="1">
<summary><strong>Historical / Archived Articles (2020–2021)</strong></summary>

- **How to Build a Machine Learning Project in Elixir** (`dzone.com/articles/how-to-build-a-machine-learning-project-in-elixir`) — Removed (`410 Gone`).

</details>
