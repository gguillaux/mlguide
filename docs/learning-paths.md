# 🗺️ Learning Paths

Four structured, role-based roadmaps to help you navigate this guide from fundamentals to production systems. Check off each step as you go — your progress is saved automatically in your browser (`localStorage`).

---

```mermaid
flowchart LR
    subgraph P1["Path 1: Classical ML & DL"]
        M1["Math, Stats & Python"] --> M2["ML Foundations"] --> M3["Deep Learning"] --> M4["MLOps & Production"]
    end
    subgraph P2["Path 2: LLM & Agentic AI"]
        L1["LLM Mental Models"] --> L2["Open Models & Fine-Tuning"] --> L3["Pretraining / Post-Training"] --> L4["Agents, MCP & Evals"]
    end
    subgraph P3["Path 3: Vibe to Agentic Coding"]
        V1["Software 3.0 & Vibes"] --> V2["Rapid Prototyping"] --> V3["Spec-First Workflows"] --> V4["Agentic Engineering"]
    end
    subgraph P4["Path 4: Quant Finance & ML"]
        Q1["Python for Finance"] --> Q2["Financial ML & Risk"] --> Q3["Execution & Research"] --> Q4["Degrees & Communities"]
    end
    M3 --> L1
    M2 --> Q2
    L4 <--> V4
```

---

=== "Path 1: Classical ML & DL"

    For engineers and analysts building a rock-solid foundation in statistics, tabular ML, neural networks, and production systems.

    - [ ] **Math, Stats & Statistical Learning** — Read [An Introduction to Statistical Learning (ISLR / ISLP)](https://www.statlearning.com/) (`Free PDF + Python & R labs`) and [Think Stats](https://greenteapress.com/wp/think-stats-2e/).
    - [ ] **Visual Intuition** — Watch [3Blue1Brown](https://www.youtube.com/channel/UCYO_jab_esuFRV4b17AJtAw) and [StatQuest](https://www.youtube.com/@statquest).
    - [ ] **Core Machine Learning** — Complete the updated Python [Machine Learning Specialization](https://www.coursera.org/specializations/machine-learning-introduction) or Google's [Machine Learning Crash Course](https://developers.google.com/machine-learning/crash-course).
    - [ ] **Tabular Modeling Practice** — Master `scikit-learn`, `XGBoost`, `LightGBM`, `CatBoost`, and `Optuna` (see [Tools & Libraries](tools-and-libraries.md)).
    - [ ] **Deep Learning (Top-Down & Bottom-Up)** — Take [Practical Deep Learning for Coders (fast.ai)](https://course.fast.ai) and [Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero).
    - [ ] **Deep Learning Textbook & Lectures** — Pair with [Dive into Deep Learning (D2L)](https://d2l.ai/index.html) or [MIT 6.S191](https://introtodeeplearning.com).
    - [ ] **Production ML & MLOps** — Study [Made With ML](https://madewithml.com), [Full Stack Deep Learning](https://fullstackdeeplearning.com), and *Designing Machine Learning Systems* in [Books & Papers](books-and-papers.md).

=== "Path 2: LLM & Agentic AI"

    For developers and ML engineers moving from API wrappers to deep model understanding, reliable agents, and systematic evaluation.

    - [ ] **Architecture Intuition** — Read [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/) and [The Illustrated DeepSeek-R1](https://newsletter.languagemodels.co/p/the-illustrated-deepseek-r1).
    - [ ] **Foundational Papers** — Read [Attention Is All You Need](https://arxiv.org/abs/1706.03762) and [DeepSeek-R1](https://arxiv.org/abs/2501.12948) in [Books & Papers](books-and-papers.md).
    - [ ] **Applied Open-Source LLMs** — Complete the [Hugging Face LLM Course](https://huggingface.co/learn/llm-course) and pair with *AI Engineering* or *Hands-On LLMs*.
    - [ ] **Internals from Scratch** — Work through [Stanford CS336: Language Modeling from Scratch](https://cs336.stanford.edu) and inspect [nanochat](https://github.com/karpathy/nanochat).
    - [ ] **Post-Training & Reasoning** — Practice SFT, DPO, and RL alignment with [a smol course](https://github.com/huggingface/smol-course) and [Understanding Reasoning LLMs](https://magazine.sebastianraschka.com/p/understanding-reasoning-llms).
    - [ ] **Agent Design & Context Engineering** — Read [Building Effective Agents](https://www.anthropic.com/engineering/building-effective-agents), [Effective Context Engineering for AI Agents](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents), and [Agents (Chip Huyen)](https://huyenchip.com/2025/01/07/agents).
    - [ ] **Hands-On Agents & MCP** — Complete the [UC Berkeley LLM Agents MOOC](https://agenticai-learning.org), [Hugging Face AI Agents Course](https://huggingface.co/learn/agents-course), and [Hugging Face MCP Course](https://huggingface.co/learn/mcp-course).
    - [ ] **Production Evals & Reliability** — Study [AI Evals: Everything You Need to Know](https://hamel.dev/blog/posts/evals/), [Demystifying Evals for AI Agents](https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents), [What We Learned from a Year of Building with LLMs](https://applied-llms.org/), and [Patterns for Building LLM-based Systems](https://eugeneyan.com/writing/llm-patterns).

=== "Path 3: Vibe → Agentic Coding"

    For builders shipping faster with AI coding agents — starting from rapid prototypes and graduating to spec-driven, test-verified production engineering.

    - [ ] **Shift Your Mental Model** — Read [Not All AI-Assisted Programming Is Vibe Coding](https://simonwillison.net/2025/Mar/19/vibe-coding) and [Vibe Engineering](https://simonwillison.net/2025/oct/7/vibe-engineering/).
    - [ ] **Rapid Prototyping (MVPs)** — Take [Vibe Coding 101 with Replit](https://www.deeplearning.ai/short-courses/vibe-coding-101-with-replit/) and experiment with Replit Agent, v0, or Bolt.new (see [Tools & Libraries](tools-and-libraries.md)).
    - [ ] **Disciplined Agentic Workflows** — Read [What Is Agentic Engineering?](https://simonwillison.net/guides/agentic-engineering-patterns/what-is-agentic-engineering/), [Agentic Engineering Patterns](https://simonwillison.net/guides/agentic-engineering-patterns/), [Agentic Engineering (Addy Osmani)](https://addyosmani.com/blog/agentic-engineering/), and [My LLM Coding Workflow Going into 2026](https://addyosmani.com/blog/ai-coding-workflow/).
    - [ ] **Coding Agent Best Practices** — Study [Claude Code: Best Practices for Agentic Coding](https://www.anthropic.com/engineering/claude-code-best-practices).
    - [ ] **Skills & MCP Integration** — Complete [Claude Code: A Highly Agentic Coding Assistant](https://www.deeplearning.ai/short-courses/claude-code-a-highly-agentic-coding-assistant/), [Agent Skills with Anthropic](https://www.deeplearning.ai/short-courses/agent-skills-with-anthropic/), and [MCP: Build Rich-Context AI Apps with Anthropic](https://www.deeplearning.ai/short-courses/mcp-build-rich-context-ai-apps-with-anthropic/).
    - [ ] **Continuous Mastery** — Explore self-paced developer tracks on [Anthropic Academy](https://anthropic.skilljar.com).

=== "Path 4: Quant Finance & ML"

    For quants, traders, and data scientists applying mathematics, statistics, and machine learning to portfolios, derivatives, execution, and risk. Full details live in **[Quant Finance & ML](finance-ml.md)**.

    - [ ] **Classical Quantitative Foundations** — Read Markowitz (*Portfolio Selection* / Efficient Frontier), Sharpe (CAPM), Black-Scholes, Merton, Fama-French, and Bachelier's 1900 thesis; pair with *Hull*, *Shreve*, and [MIT 18.S096](https://ocw.mit.edu/courses/18-s096-topics-in-mathematics-with-applications-in-finance-fall-2013/).
    - [ ] **Financial ML, Risk & Backtesting** — Study *Advances in Financial Machine Learning*, *Machine Learning for Asset Managers*, *Quantitative Risk Management*, plus PBO, Deflated Sharpe Ratio, Hierarchical Risk Parity (HRP), and Gu-Kelly-Xiu.
    - [ ] **Microstructure, Execution & Tooling** — Dive into Almgren-Chriss, Avellaneda-Stoikov, and OFI; practice with [QuantLib](https://www.quantlib.org/), [PyPortfolioOpt](https://pyportfolioopt.readthedocs.io/), [Riskfolio-Lib](https://github.com/dcajasn/Riskfolio-Lib), [QuantConnect / LEAN](https://www.quantconnect.com/docs/), and the [Kenneth R. French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html).
    - [ ] **XVA & AAD Optimization** — Master counterparty/funding/capital adjustments (*Gregory*, *Green*, *Brigo*, Piterbarg, Burgard-Kjaer) and fast `O(1)` Monte Carlo Greeks via reverse-mode AAD (*Savine*, *Griewank & Walther*, Giles & Glasserman, Capriotti); explore [Open Source Risk Engine (ORE)](https://opensourcerisk.org/) and [XAD](https://github.com/auto-differentiation/xad).
    - [ ] **Experiment in the Interactive Labs** — Explore the [Markowitz, Black-Scholes/AAD, and IRS CVA simulators](labs.md).
    - [ ] **Credentials & Communities** — Pursue [CFA](https://www.cfainstitute.org), [FRM](https://www.garp.org), [CQF](https://www.cqf.com/), [ARPM](https://www.arpm.co), or [WorldQuant MScFE](https://wqu.org/programs/mscfe); follow [Thalesians](https://thalesians.com/), [Man AHL Technology](https://www.man.com/technology), [AQR Research Insights](https://www.aqr.com/Insights), and [AQR - The Curious Investor](https://open.spotify.com/show/1xN5mg9TuhyZ5oYi68bgY5).
