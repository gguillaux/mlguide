(function () {
  const CANDIDATE_CHIPS = [
    "Open Source",
    "Free",
    "Paid",
    "CLI",
    "IDE",
    "Web",
    "Agents",
    "Serving",
    "Fine-Tuning",
    "RAG",
    "Evals",
    "Observability",
    "Tabular",
    "Deep Learning",
    "Data",
    "Free GPU",
    "PT-BR",
    "Beginner",
    "Intermediate",
    "Advanced",
    "Anthropic",
    "DeepLearning.AI",
    "Stanford",
    "Hugging Face",
    "Markowitz",
    "XVA",
    "AAD",
    "Transformer",
    "Reasoning",
    "CFA",
    "FRM",
    "CQF",
  ];

  const COURSE_PROVIDERS = [
    { re: /Stanford/i, name: "Stanford", url: "https://www.google.com/s2/favicons?domain=stanford.edu&sz=128", abbr: "SU" },
    { re: /UC Berkeley/i, name: "UC Berkeley", url: "https://www.google.com/s2/favicons?domain=berkeley.edu&sz=128", abbr: "UCB" },
    { re: /Hugging Face/i, name: "Hugging Face", url: "https://github.com/huggingface.png?size=128", abbr: "HF" },
    { re: /Anthropic/i, name: "Anthropic", url: "https://github.com/anthropics.png?size=128", abbr: "AN" },
    { re: /DeepLearning\.AI/i, name: "DeepLearning.AI", url: "https://github.com/deeplearning-ai.png?size=128", abbr: "DL" },
    { re: /Replit/i, name: "Replit", url: "https://github.com/replit.png?size=128", abbr: "RP" },
    { re: /Karpathy/i, name: "Andrej Karpathy", url: "https://github.com/karpathy.png?size=128", abbr: "AK" },
    { re: /Hamel Husain/i, name: "Hamel Husain", url: "https://github.com/hamelsmu.png?size=128", abbr: "HH" },
    { re: /Shreya Shankar/i, name: "Shreya Shankar", url: "https://github.com/shreyashankar.png?size=128", abbr: "SS" },
    { re: /fast\.ai/i, name: "fast.ai", url: "https://github.com/fastai.png?size=128", abbr: "FA" },
    { re: /\bMIT\b/i, name: "MIT", url: "https://www.google.com/s2/favicons?domain=mit.edu&sz=128", abbr: "MIT" },
    { re: /Goku Mohandas|Made With ML/i, name: "Made With ML", url: "https://github.com/GokuMohandas.png?size=128", abbr: "ML" },
    { re: /FSDL/i, name: "FSDL", url: "https://www.google.com/s2/favicons?domain=fullstackdeeplearning.com&sz=128", abbr: "FS" },
  ];

  function resolveProviders(providerText, fallbackHref) {
    const matches = [];
    COURSE_PROVIDERS.forEach((p) => {
      const m = p.re.exec(providerText);
      if (m) {
        matches.push({ idx: m.index, provider: p });
      }
    });
    matches.sort((a, b) => a.idx - b.idx);
    if (matches.length > 0) {
      return matches.slice(0, 2).map((m) => m.provider);
    }

    if (fallbackHref && /^https?:\/\//i.test(fallbackHref)) {
      try {
        const host = new URL(fallbackHref).hostname;
        const words = providerText
          .replace(/[^a-zA-Z0-9\s]/g, " ")
          .trim()
          .split(/\s+/)
          .filter(Boolean);
        const abbr =
          words.length >= 2
            ? `${words[0][0]}${words[1][0]}`.toUpperCase()
            : (words[0] || "CO").slice(0, 2).toUpperCase();
        return [
          {
            name: providerText,
            url: `https://www.google.com/s2/favicons?domain=${encodeURIComponent(host)}&sz=128`,
            abbr,
          },
        ];
      } catch (_) {
        return [];
      }
    }
    return [];
  }

  function createProviderThumbs(providers, sizeClass) {
    const wrap = document.createElement("span");
    wrap.className = `provider-thumbs ${sizeClass}`;
    providers.forEach((p) => {
      const img = document.createElement("img");
      img.className = "provider-thumb";
      img.src = p.url;
      img.alt = p.name;
      img.title = p.name;
      img.loading = "lazy";
      const swap = () => {
        if (img.dataset.mlgFallbackApplied === "1") return;
        img.dataset.mlgFallbackApplied = "1";
        const fb = document.createElement("span");
        fb.className = "provider-thumb-fallback";
        fb.title = p.name;
        fb.textContent = p.abbr;
        img.replaceWith(fb);
      };
      img.addEventListener("error", swap);
      if (img.complete && img.naturalWidth === 0) {
        swap();
      }
      wrap.appendChild(img);
    });
    return wrap;
  }

  function getSavedCourseView() {
    try {
      const v = window.localStorage.getItem("mlg-course-view");
      if (v === "cards" || v === "table") return v;
    } catch (_) {
      // Ignore storage errors
    }
    return "cards";
  }

  function saveCourseView(mode) {
    try {
      window.localStorage.setItem("mlg-course-view", mode);
    } catch (_) {
      // Ignore storage errors
    }
  }

  function enhanceTables() {
    const tables = document.querySelectorAll("article table");
    tables.forEach((table) => {
      if (table.dataset.mlgInit === "1" || table.classList.contains("no-enhance")) return;
      const tbody = table.querySelector("tbody");
      const thead = table.querySelector("thead");
      if (!tbody || !thead) return;
      const rows = Array.from(tbody.querySelectorAll("tr"));
      if (rows.length < 4) return;
      table.dataset.mlgInit = "1";

      const headers = Array.from(thead.querySelectorAll("th"));
      const isCourseTable =
        headers.length >= 4 &&
        headers[0].textContent.trim().toLowerCase() === "course" &&
        headers[1].textContent.trim().toLowerCase() === "provider";

      const fullText = rows.map((r) => r.textContent.toLowerCase()).join("\n");
      const matchingChips = CANDIDATE_CHIPS.filter((c) => fullText.includes(c.toLowerCase())).slice(0, 7);

      const controls = document.createElement("div");
      controls.className = "table-controls";

      const input = document.createElement("input");
      input.type = "search";
      input.className = "table-search";
      input.placeholder = isCourseTable ? "Filter courses..." : "Filter rows...";
      input.setAttribute("aria-label", "Filter table rows");
      controls.appendChild(input);

      let activeChip = "";
      if (matchingChips.length > 0) {
        const chipWrap = document.createElement("div");
        chipWrap.className = "table-chips";

        const allBtn = document.createElement("button");
        allBtn.type = "button";
        allBtn.className = "table-chip active";
        allBtn.textContent = "All";
        chipWrap.appendChild(allBtn);

        const chipBtns = [allBtn];
        matchingChips.forEach((label) => {
          const btn = document.createElement("button");
          btn.type = "button";
          btn.className = "table-chip";
          btn.textContent = label;
          btn.addEventListener("click", () => {
            activeChip = label.toLowerCase();
            chipBtns.forEach((b) => b.classList.toggle("active", b === btn));
            applyFilter();
          });
          chipBtns.push(btn);
          chipWrap.appendChild(btn);
        });

        allBtn.addEventListener("click", () => {
          activeChip = "";
          chipBtns.forEach((b) => b.classList.toggle("active", b === allBtn));
          applyFilter();
        });
        controls.appendChild(chipWrap);
      }

      const anchor = table.closest(".md-typeset__scrollwrap") || table;
      let courseGrid = null;
      const rowToCard = isCourseTable ? new Map() : null;

      if (isCourseTable) {
        courseGrid = document.createElement("div");
        courseGrid.className = "course-grid";

        rows.forEach((tr) => {
          const tds = tr.children;
          const courseLink = tds[0]?.querySelector("a");
          const providerCell = tds[1];
          const providerText = (providerCell?.textContent || "").trim();
          if (providerCell) {
            providerCell.dataset.sortKey = providerText;
          }
          const providers = resolveProviders(providerText, courseLink?.href || "");

          if (providerCell && providers.length > 0) {
            providerCell.innerHTML = "";
            const inlineWrap = document.createElement("div");
            inlineWrap.className = "provider-cell";
            inlineWrap.appendChild(createProviderThumbs(providers, "provider-thumbs--sm"));
            const nameSpan = document.createElement("span");
            nameSpan.className = "provider-name";
            nameSpan.textContent = providerText;
            inlineWrap.appendChild(nameSpan);
            providerCell.appendChild(inlineWrap);
          }

          const card = document.createElement("article");
          card.className = "course-card";

          const top = document.createElement("div");
          top.className = "course-card-top";
          if (providers.length > 0) {
            top.appendChild(createProviderThumbs(providers, "provider-thumbs--lg"));
          }

          const meta = document.createElement("div");
          meta.className = "course-card-meta";
          if (courseLink) {
            const titleLink = courseLink.cloneNode(true);
            titleLink.className = "course-card-title";
            titleLink.target = "_blank";
            titleLink.rel = "noopener noreferrer";
            meta.appendChild(titleLink);
          } else {
            const titleSpan = document.createElement("span");
            titleSpan.className = "course-card-title";
            titleSpan.textContent = (tds[0]?.textContent || "").trim();
            meta.appendChild(titleSpan);
          }
          const provSpan = document.createElement("span");
          provSpan.className = "course-card-provider";
          provSpan.textContent = providerText;
          meta.appendChild(provSpan);
          top.appendChild(meta);
          card.appendChild(top);

          if (tds[2]) {
            const focus = document.createElement("div");
            focus.className = "course-card-focus";
            focus.innerHTML = tds[2].innerHTML;
            card.appendChild(focus);
          }

          const badges = document.createElement("div");
          badges.className = "course-card-badges";
          const levelText = (tds[3]?.textContent || "").trim();
          const costText = (tds[4]?.textContent || "").trim();
          const langText = (tds[5]?.textContent || "").trim();

          if (levelText) {
            const b = document.createElement("span");
            b.className = "course-badge course-badge--level";
            b.textContent = levelText;
            badges.appendChild(b);
          }
          if (costText) {
            const b = document.createElement("span");
            const isFree = costText.toLowerCase().includes("free");
            b.className = `course-badge${isFree ? " course-badge--free" : ""}`;
            b.textContent = costText;
            badges.appendChild(b);
          }
          if (langText) {
            const b = document.createElement("span");
            b.className = "course-badge course-badge--lang";
            b.textContent = langText;
            badges.appendChild(b);
          }
          if (badges.children.length > 0) {
            card.appendChild(badges);
          }

          courseGrid.appendChild(card);
          rowToCard.set(tr, card);
        });

        anchor.parentNode.insertBefore(courseGrid, anchor.nextSibling);

        const viewToggle = document.createElement("div");
        viewToggle.className = "view-toggle";
        viewToggle.setAttribute("role", "group");
        viewToggle.setAttribute("aria-label", "Toggle course view");

        const cardsBtn = document.createElement("button");
        cardsBtn.type = "button";
        cardsBtn.className = "view-toggle-btn";
        cardsBtn.textContent = "Cards";

        const tableBtn = document.createElement("button");
        tableBtn.type = "button";
        tableBtn.className = "view-toggle-btn";
        tableBtn.textContent = "Table";

        function applyViewMode(mode) {
          const isCards = mode === "cards";
          cardsBtn.classList.toggle("active", isCards);
          tableBtn.classList.toggle("active", !isCards);
          cardsBtn.setAttribute("aria-pressed", String(isCards));
          tableBtn.setAttribute("aria-pressed", String(!isCards));
          courseGrid.style.display = isCards ? "" : "none";
          anchor.style.display = isCards ? "none" : "";
        }

        cardsBtn.addEventListener("click", () => {
          saveCourseView("cards");
          window.dispatchEvent(new CustomEvent("mlg-course-view-change", { detail: "cards" }));
        });
        tableBtn.addEventListener("click", () => {
          saveCourseView("table");
          window.dispatchEvent(new CustomEvent("mlg-course-view-change", { detail: "table" }));
        });
        window.addEventListener("mlg-course-view-change", (ev) => {
          if (courseGrid.isConnected) {
            applyViewMode(ev.detail);
          }
        });

        viewToggle.appendChild(cardsBtn);
        viewToggle.appendChild(tableBtn);
        controls.appendChild(viewToggle);
        applyViewMode(getSavedCourseView());
      }

      const countEl = document.createElement("span");
      countEl.className = "table-count";
      countEl.textContent = `${rows.length} / ${rows.length}`;
      controls.appendChild(countEl);

      function applyFilter() {
        const q = input.value.trim().toLowerCase();
        let visible = 0;
        Array.from(tbody.querySelectorAll("tr")).forEach((row) => {
          const text = row.textContent.toLowerCase();
          const show = (!q || text.includes(q)) && (!activeChip || text.includes(activeChip));
          row.style.display = show ? "" : "none";
          if (rowToCard && rowToCard.has(row)) {
            rowToCard.get(row).style.display = show ? "" : "none";
          }
          if (show) visible += 1;
        });
        countEl.textContent = `${visible} / ${rows.length}`;
      }

      input.addEventListener("input", applyFilter);
      anchor.parentNode.insertBefore(controls, anchor);

      // Sortable headers
      headers.forEach((th, colIdx) => {
        th.classList.add("mlg-sortable");
        let dir = 0;
        th.addEventListener("click", () => {
          dir = dir === 1 ? -1 : 1;
          headers.forEach((h) => {
            if (h !== th) h.classList.remove("asc", "desc");
          });
          th.classList.toggle("asc", dir === 1);
          th.classList.toggle("desc", dir === -1);

          const currentRows = Array.from(tbody.querySelectorAll("tr"));
          currentRows.sort((a, b) => {
            const ac = a.children[colIdx];
            const bc = b.children[colIdx];
            const av = (ac?.dataset.sortKey || ac?.textContent || "").trim();
            const bv = (bc?.dataset.sortKey || bc?.textContent || "").trim();
            const an = Number(av);
            const bn = Number(bv);
            if (!Number.isNaN(an) && !Number.isNaN(bn) && av !== "" && bv !== "") {
              return (an - bn) * dir;
            }
            return av.localeCompare(bv, undefined, { numeric: true, sensitivity: "base" }) * dir;
          });
          currentRows.forEach((r) => {
            tbody.appendChild(r);
            if (courseGrid && rowToCard && rowToCard.has(r)) {
              courseGrid.appendChild(rowToCard.get(r));
            }
          });
        });
      });
    });
  }

  function enhanceTaskLists() {
    const lists = document.querySelectorAll("article ul.task-list");
    lists.forEach((list, listIdx) => {
      if (list.dataset.mlgInit === "1") return;
      const checkboxes = Array.from(list.querySelectorAll('input[type="checkbox"]'));
      if (checkboxes.length === 0) return;
      list.dataset.mlgInit = "1";

      const keyBase = `mlg-task::${window.location.pathname}::${listIdx}`;
      const progress = document.createElement("div");
      progress.className = "path-progress";
      progress.innerHTML =
        `<div class="path-progress-header">` +
        `<span class="path-progress-label">0 / ${checkboxes.length} completed (0%)</span>` +
        `<button type="button" class="path-progress-reset">Reset</button>` +
        `</div>` +
        `<div class="path-progress-track"><div class="path-progress-fill"></div></div>`;

      const labelEl = progress.querySelector(".path-progress-label");
      const fillEl = progress.querySelector(".path-progress-fill");
      const resetBtn = progress.querySelector(".path-progress-reset");

      function updateProgress() {
        const done = checkboxes.filter((cb) => cb.checked).length;
        const pct = Math.round((done / checkboxes.length) * 100);
        labelEl.textContent = `${done} / ${checkboxes.length} completed (${pct}%)`;
        fillEl.style.width = `${pct}%`;
      }

      checkboxes.forEach((cb, idx) => {
        cb.disabled = false;
        cb.removeAttribute("disabled");
        const key = `${keyBase}::${idx}`;
        try {
          cb.checked = window.localStorage.getItem(key) === "1";
        } catch (_) {
          // Ignore storage errors (private mode, etc.)
        }
        cb.addEventListener("change", () => {
          try {
            window.localStorage.setItem(key, cb.checked ? "1" : "0");
          } catch (_) {
            // Ignore storage errors
          }
          updateProgress();
        });
      });

      resetBtn.addEventListener("click", () => {
        checkboxes.forEach((cb, idx) => {
          cb.checked = false;
          try {
            window.localStorage.removeItem(`${keyBase}::${idx}`);
          } catch (_) {
            // Ignore storage errors
          }
        });
        updateProgress();
      });

      list.parentNode.insertBefore(progress, list);
      updateProgress();
    });
  }

  function swapToFallback(img) {
    if (img.dataset.mlgFallbackApplied === "1") return;
    img.dataset.mlgFallbackApplied = "1";
    const fallback = document.createElement("div");
    fallback.className = "book-cover-fallback";
    const cat = document.createElement("span");
    cat.textContent = "Book";
    const title = document.createElement("span");
    title.textContent = (img.alt || "Untitled").slice(0, 46);
    fallback.appendChild(cat);
    fallback.appendChild(title);
    img.replaceWith(fallback);
  }

  function enhanceBookCovers() {
    document.querySelectorAll("img.book-cover").forEach((img) => {
      if (img.dataset.mlgInit === "1") return;
      img.dataset.mlgInit = "1";
      img.addEventListener("error", () => swapToFallback(img));
      if (img.complete && img.naturalWidth === 0) {
        swapToFallback(img);
      }
    });
  }

  function buildStackRecommendation(goal, runtime, eco) {
    const tools = [];
    const seen = new Set();
    function add(name, layer, why, url) {
      if (seen.has(name)) return;
      seen.add(name);
      tools.push({ name, layer, why, url });
    }

    if (goal === "LLM & Agent App") {
      if (eco === "TypeScript / Web") {
        add("Vercel AI SDK", "Agents", "Type-safe streaming, tool calling, and structured outputs for web apps.", "https://sdk.vercel.ai/");
        add("MCP", "Protocol", "Open standard connecting agents to external tools and data.", "https://modelcontextprotocol.io/");
        add("LanceDB", "RAG", "Serverless embedded vector database built on Apache Arrow.", "https://lancedb.com/");
        add("Promptfoo", "Evals", "CLI evals, prompt regression tests, and red-teaming in CI.", "https://github.com/promptfoo/promptfoo");
        add("Langfuse", "Observability", "Open-source tracing, prompt versioning, and cost analytics.", "https://langfuse.com/");
        return {
          tools,
          cmd: "npm install ai @ai-sdk/openai zod && npx promptfoo@latest init",
        };
      }
      if (eco === "Rust / C++") {
        add("Candle", "Serving", "Minimalist Rust ML framework for fast serverless LLM inference.", "https://github.com/huggingface/candle");
        add("llama.cpp", "Serving", "Portable C/C++ quantized inference for CPU and GPU targets.", "https://github.com/ggml-org/llama.cpp");
        add("Qdrant", "RAG", "High-performance Rust vector search engine with rich filtering.", "https://qdrant.tech/");
        add("MCP", "Protocol", "Standard tool and context protocol for agentic integrations.", "https://modelcontextprotocol.io/");
        add("LiteLLM", "Gateway", "Unified OpenAI-compatible proxy for routing across model providers.", "https://github.com/BerriAI/litellm");
        return {
          tools,
          cmd: "cargo add candle-core candle-transformers qdrant-client",
        };
      }
      add("PydanticAI", "Agents", "Type-safe Python agent framework with structured Pydantic outputs.", "https://github.com/pydantic/pydantic-ai");
      if (runtime === "Self-Hosted GPU") {
        add("vLLM", "Serving", "High-throughput PagedAttention serving with OpenAI-compatible API.", "https://github.com/vllm-project/vllm");
      } else if (runtime === "Laptop / Local" || eco === "Apple Silicon") {
        add(eco === "Apple Silicon" ? "MLX" : "Ollama", "Serving", eco === "Apple Silicon" ? "Native Apple Silicon unified-memory inference." : "One-command local runtime for open-weights LLMs.", eco === "Apple Silicon" ? "https://github.com/ml-explore/mlx" : "https://github.com/ollama/ollama");
      } else {
        add("LiteLLM", "Gateway", "Unified API gateway for OpenAI, Anthropic, Gemini, and self-hosted models.", "https://github.com/BerriAI/litellm");
      }
      add("Qdrant", "RAG", "Production vector search with hybrid filtering and payload indexes.", "https://qdrant.tech/");
      add("Langfuse", "Observability", "Open-source LLM tracing, datasets, and online evaluation metrics.", "https://langfuse.com/");
      add("Promptfoo", "Evals", "Automated CI regression tests, RAG scoring, and red-teaming.", "https://github.com/promptfoo/promptfoo");
      return {
        tools,
        cmd:
          runtime === "Self-Hosted GPU"
            ? "uv add pydantic-ai qdrant-client langfuse vllm"
            : eco === "Apple Silicon"
              ? "uv add pydantic-ai qdrant-client langfuse mlx-lm"
              : "uv add pydantic-ai litellm qdrant-client langfuse",
      };
    }

    if (goal === "Fine-Tuning") {
      if (eco === "Apple Silicon") {
        add("MLX", "Fine-Tuning", "Fast LoRA/QLoRA fine-tuning using Apple Silicon unified memory.", "https://github.com/ml-explore/mlx");
        add("Hugging Face", "Hub", "Curated datasets, tokenizers, and open-weights base models.", "https://huggingface.co/");
        add("TRL", "Alignment", "SFT, DPO, and GRPO training recipes integrated with Hub datasets.", "https://github.com/huggingface/trl");
        add("Inspect AI", "Evals", "Reproducible capability and safety evaluations after tuning.", "https://github.com/UKGovernmentBEIS/inspect_ai");
        add("uv", "Tooling", "Ultra-fast reproducible Python environment and lockfile manager.", "https://docs.astral.sh/uv/");
        return {
          tools,
          cmd: "uv add mlx-lm datasets huggingface-hub inspect-ai",
        };
      }
      add("Unsloth", "Fine-Tuning", "2x faster, low-VRAM LoRA and QLoRA training for open-weights LLMs.", "https://github.com/unslothai/unsloth");
      add("TRL", "Alignment", "Post-training library for SFT, DPO, PPO, and GRPO pipelines.", "https://github.com/huggingface/trl");
      add(runtime === "Cloud / Managed" ? "Modal" : "Axolotl", runtime === "Cloud / Managed" ? "Compute" : "Fine-Tuning", runtime === "Cloud / Managed" ? "Serverless on-demand H100/A100 GPUs with free starter credits." : "YAML-driven multi-GPU fine-tuning with packing and DeepSpeed.", runtime === "Cloud / Managed" ? "https://modal.com/" : "https://github.com/axolotl-ai-cloud/axolotl");
      add("Weights & Biases", "Tracking", "Live loss curves, artifact lineage, and checkpoint comparisons.", "https://wandb.ai");
      add("Inspect AI", "Evals", "Standardized benchmark suite to verify post-trained checkpoints.", "https://github.com/UKGovernmentBEIS/inspect_ai");
      return {
        tools,
        cmd: "uv add unsloth trl wandb inspect-ai && uv add --optional modal modal",
      };
    }

    if (goal === "Tabular & Classical ML") {
      if (eco === "Rust / C++") {
        add("Polars", "Data", "Rust-powered DataFrame engine with lazy query optimization.", "https://pola.rs");
        add("DuckDB", "Data", "In-process analytical SQL over Parquet and CSV datasets.", "https://duckdb.org");
        add("ONNX Runtime", "Serving", "Cross-platform C++/Rust runtime for low-latency model scoring.", "https://onnxruntime.ai/");
        add("Shogun", "ML", "Long-running open-source C++ machine learning toolbox.", "https://www.shogun-toolbox.org/");
        add("MLflow", "Tracking", "Open-source experiment tracking and model registry.", "https://mlflow.org/docs/latest/index.html");
        return {
          tools,
          cmd: "cargo add polars duckdb ort",
        };
      }
      add("Polars", "Data", "High-speed columnar DataFrames with lazy execution and Apache Arrow.", "https://pola.rs");
      add("DuckDB", "Data", "Fast local SQL engine for feature engineering on Parquet files.", "https://duckdb.org");
      add("LightGBM", "Tabular", "Industry-standard fast gradient boosting for structured data.", "https://lightgbm.readthedocs.io");
      add("Optuna", "Tuning", "Bayesian hyperparameter search with pruning and parallel workers.", "https://optuna.org");
      add(runtime === "Cloud / Managed" ? "MLflow" : "SHAP", runtime === "Cloud / Managed" ? "Tracking" : "Explainability", runtime === "Cloud / Managed" ? "Experiment tracking, artifact storage, and model registry." : "Game-theoretic local and global feature attributions.", runtime === "Cloud / Managed" ? "https://mlflow.org/docs/latest/index.html" : "https://shap.readthedocs.io/");
      return {
        tools,
        cmd: "uv add polars duckdb scikit-learn lightgbm xgboost optuna shap mlflow marimo",
      };
    }

    if (goal === "Vibe → Agentic Coding") {
      if (eco === "TypeScript / Web") {
        add("Cursor", "IDE", "AI-native IDE with multi-file edits, indexing, and agent mode.", "https://cursor.com");
        add("v0", "Web", "Instant React/Next.js UI prototyping directly from prompts.", "https://v0.dev");
        add("Bolt.new", "Web", "Zero-setup in-browser full-stack app generation and preview.", "https://bolt.new");
        add("Claude Code", "CLI", "Terminal-first agentic coding across repos, tests, and git.", "https://www.anthropic.com/claude-code");
        add("MCP", "Protocol", "Connect coding agents directly to docs, DBs, and CI tools.", "https://modelcontextprotocol.io/");
        return {
          tools,
          cmd: "npm install -g @anthropic-ai/claude-code && claude",
        };
      }
      add("Claude Code", "CLI", "Autonomous multi-file refactoring, tests, and git workflows.", "https://www.anthropic.com/claude-code");
      add("OpenCode", "CLI", "Open-source terminal coding agent with multi-provider and MCP support.", "https://opencode.ai/");
      add("Cline", "IDE", "Open-source VS Code coding agent with plan/act and MCP workflows.", "https://github.com/cline/cline");
      add("Gemini CLI", "CLI", "Open-source Google terminal agent with generous free usage tier.", "https://github.com/google-gemini/gemini-cli");
      add("Aider", "CLI", "Lightweight git-aware pair programmer for local repositories.", "https://aider.chat");
      return {
        tools,
        cmd: "npm install -g @google/gemini-cli && uv tool install aider-chat",
      };
    }

    // Local / Private AI
    if (eco === "Apple Silicon") {
      add("MLX", "Serving", "Apple Silicon native arrays and quantized LLM inference.", "https://github.com/ml-explore/mlx");
      add("Ollama", "Serving", "One-command local model downloads and OpenAI-compatible API.", "https://github.com/ollama/ollama");
      add("Docling", "RAG", "Local PDF, table, and layout parsing into clean Markdown/JSON.", "https://github.com/docling-project/docling");
      add("LanceDB", "RAG", "Zero-server local vector database persisted on disk.", "https://lancedb.com/");
      add("marimo", "Notebook", "Reactive pure-Python notebooks stored as clean git-friendly scripts.", "https://marimo.io/");
      return {
        tools,
        cmd: "brew install ollama && uv add mlx-lm docling lancedb marimo",
      };
    }
    if (eco === "TypeScript / Web") {
      add("Transformers.js", "Web", "Run embeddings, whisper, and small LLMs right inside the browser.", "https://huggingface.co/docs/transformers.js/");
      add("Ollama", "Serving", "Private local model server exposing an OpenAI-compatible endpoint.", "https://github.com/ollama/ollama");
      add("LanceDB", "RAG", "Embedded vector storage with native Node/TypeScript bindings.", "https://lancedb.com/");
      add("ONNX Runtime", "Serving", "WebGPU and WASM execution for fast client-side inference.", "https://onnxruntime.ai/");
      return {
        tools,
        cmd: "npm install @huggingface/transformers @lancedb/lancedb onnxruntime-web",
      };
    }
    add(eco === "Rust / C++" ? "llama.cpp" : "Ollama", "Serving", eco === "Rust / C++" ? "Portable C/C++ quantized GGUF inference on CPU and GPU." : "Zero-config local LLM server for private offline workflows.", eco === "Rust / C++" ? "https://github.com/ggml-org/llama.cpp" : "https://github.com/ollama/ollama");
    add("Docling", "RAG", "Private local parsing of PDFs, slides, and complex tables.", "https://github.com/docling-project/docling");
    add("Chroma", "RAG", "Lightweight embedded vector store for fast local RAG prototypes.", "https://www.trychroma.com/");
    add("Sentence-Transformers", "Embeddings", "Open-weights local embedding and reranking models.", "https://www.sbert.net/");
    add("Arize Phoenix", "Observability", "Self-hosted OpenTelemetry tracing and evaluation UI.", "https://github.com/Arize-ai/phoenix");
    return {
      tools,
      cmd:
        eco === "Rust / C++"
          ? "git clone https://github.com/ggml-org/llama.cpp && cmake -B llama.cpp/build llama.cpp"
          : "ollama pull qwen3:8b && uv add docling chromadb sentence-transformers arize-phoenix",
    };
  }

  function initStackBuilder() {
    const root = document.getElementById("stack-builder");
    if (!root || root.dataset.mlgInit === "1") return;
    root.dataset.mlgInit = "1";

    const groups = [
      {
        key: "goal",
        label: "Goal",
        options: [
          "LLM & Agent App",
          "Fine-Tuning",
          "Tabular & Classical ML",
          "Vibe → Agentic Coding",
          "Local / Private AI",
        ],
      },
      {
        key: "runtime",
        label: "Runtime",
        options: ["Cloud / Managed", "Self-Hosted GPU", "Laptop / Local"],
      },
      {
        key: "eco",
        label: "Ecosystem",
        options: ["Python", "TypeScript / Web", "Apple Silicon", "Rust / C++"],
      },
    ];

    const state = {
      goal: "LLM & Agent App",
      runtime: "Cloud / Managed",
      eco: "Python",
    };

    const controls = document.createElement("div");
    controls.className = "stack-controls";

    const result = document.createElement("div");
    result.className = "stack-result";

    function render() {
      const rec = buildStackRecommendation(state.goal, state.runtime, state.eco);
      result.innerHTML = "";

      const cards = document.createElement("div");
      cards.className = "stack-cards";
      rec.tools.forEach((t) => {
        const card = document.createElement("a");
        card.className = "stack-card";
        card.href = t.url;
        card.target = "_blank";
        card.rel = "noopener noreferrer";

        const header = document.createElement("div");
        header.className = "stack-card-header";
        const name = document.createElement("span");
        name.className = "stack-card-name";
        name.textContent = t.name;
        const layer = document.createElement("span");
        layer.className = "stack-card-layer";
        layer.textContent = t.layer;
        header.appendChild(name);
        header.appendChild(layer);

        const why = document.createElement("div");
        why.className = "stack-card-why";
        why.textContent = t.why;

        card.appendChild(header);
        card.appendChild(why);
        cards.appendChild(card);
      });

      const cmdWrap = document.createElement("div");
      cmdWrap.className = "stack-cmd-wrap";
      const cmdCode = document.createElement("code");
      cmdCode.className = "stack-cmd";
      cmdCode.textContent = rec.cmd;
      const copyBtn = document.createElement("button");
      copyBtn.type = "button";
      copyBtn.className = "stack-copy-btn";
      copyBtn.textContent = "Copy";
      copyBtn.addEventListener("click", () => {
        const onCopied = () => {
          copyBtn.textContent = "Copied!";
          copyBtn.classList.add("copied");
          window.setTimeout(() => {
            copyBtn.textContent = "Copy";
            copyBtn.classList.remove("copied");
          }, 1600);
        };
        if (navigator.clipboard && navigator.clipboard.writeText) {
          navigator.clipboard.writeText(rec.cmd).then(onCopied).catch(() => {
            onCopied();
          });
        } else {
          const ta = document.createElement("textarea");
          ta.value = rec.cmd;
          ta.style.position = "fixed";
          ta.style.opacity = "0";
          document.body.appendChild(ta);
          ta.select();
          try {
            document.execCommand("copy");
          } catch (_) {
            // Ignore clipboard fallback errors
          }
          document.body.removeChild(ta);
          onCopied();
        }
      });

      cmdWrap.appendChild(cmdCode);
      cmdWrap.appendChild(copyBtn);
      result.appendChild(cards);
      result.appendChild(cmdWrap);
    }

    groups.forEach((g) => {
      const row = document.createElement("div");
      row.className = "stack-group";

      const label = document.createElement("span");
      label.className = "stack-group-label";
      label.textContent = g.label;
      row.appendChild(label);

      const pills = document.createElement("div");
      pills.className = "stack-pills";
      const btns = [];

      g.options.forEach((opt) => {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = `stack-pill${state[g.key] === opt ? " active" : ""}`;
        btn.textContent = opt;
        btn.addEventListener("click", () => {
          state[g.key] = opt;
          btns.forEach((b) => b.classList.toggle("active", b === btn));
          render();
        });
        btns.push(btn);
        pills.appendChild(btn);
      });

      row.appendChild(pills);
      controls.appendChild(row);
    });

    root.innerHTML = "";
    root.appendChild(controls);
    root.appendChild(result);
    render();
  }

  function enhanceCourseLists() {
    const isCoursesPage =
      window.location.pathname.includes("/courses") ||
      (document.querySelector("article h1")?.textContent || "").includes("Courses");
    if (!isCoursesPage) return;

    document.querySelectorAll("article ul li").forEach((li) => {
      if (li.dataset.mlgListIcon === "1") return;
      if (li.closest("details") || li.closest("ul.task-list")) return;
      if (li.querySelector(":scope > ul")) return;

      const link = li.querySelector('a[href^="http"]');
      if (!link) return;
      li.dataset.mlgListIcon = "1";

      try {
        const host = new URL(link.href).hostname;
        const img = document.createElement("img");
        img.className = "course-list-thumb";
        img.src = `https://www.google.com/s2/favicons?domain=${encodeURIComponent(host)}&sz=64`;
        img.alt = "";
        img.loading = "lazy";
        img.addEventListener("error", () => img.remove());
        if (img.complete && img.naturalWidth === 0) {
          img.remove();
          return;
        }
        li.insertBefore(img, li.firstChild);
      } catch (_) {
        // Ignore malformed URLs
      }
    });
  }

  function initAll() {
    enhanceTables();
    enhanceCourseLists();
    enhanceTaskLists();
    enhanceBookCovers();
    initStackBuilder();
  }

  if (window.document$ && typeof window.document$.subscribe === "function") {
    window.document$.subscribe(initAll);
  } else {
    document.addEventListener("DOMContentLoaded", initAll);
  }
})();
