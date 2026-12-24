# 🛠️ Tools, Frameworks & Libraries

Modern 2026 ecosystem directory spanning LLMs, fine-tuning, RAG, agents, MCP, serving, evals, vibe/agentic coding, classical ML, multi-language libraries, and free GPU tiers. Every major table supports instant **search, filter chips, and column sorting**. Retired 2020–2021 tools are preserved in the collapsed archive at the bottom.

!!! tip "Looking for Quantitative Finance, XVA, or AAD engines?"
    Dedicated quant libraries (`QuantLib`, `ORE`, `PyPortfolioOpt`, `Riskfolio-Lib`, `NautilusTrader`, `Adept`, `CppAD`, `Enzyme`, `XAD`, and `QuantLib-Risks-Cpp`) live in [Quantitative Finance & ML](finance-ml.md) — and try their browser simulators in [Interactive Labs](labs.md).

---

## Modern AI & ML Stack Map

```mermaid
flowchart LR
  Data["1. Data & Notebooks<br/>uv · Polars · DuckDB · marimo"]
  Train["2. Training & Fine-Tuning<br/>PyTorch · JAX · Unsloth · TRL · Axolotl"]
  Serve["3. Inference & Serving<br/>vLLM · SGLang · Ollama · llama.cpp · LiteLLM"]
  Agent["4. RAG, Agents & MCP<br/>Qdrant · Docling · LangGraph · PydanticAI · MCP"]
  Eval["5. Evals & Observability<br/>Promptfoo · Inspect AI · Langfuse · Phoenix"]
  Code["Vibe & Agentic Coding<br/>Claude Code · Cursor · Cline · Gemini CLI · OpenCode"]

  Data --> Train --> Serve --> Agent --> Eval
  Code -.-> Data
  Code -.-> Train
  Code -.-> Agent
  Code -.-> Eval
```

---

## Interactive Stack Builder

Pick your **goal**, **runtime**, and **ecosystem** to get a curated 4–5 tool stack and a ready-to-copy starter command.

<div id="stack-builder" class="stack-builder"></div>

---

## Opinionated Starter Recipes

=== "Tabular & Classical ML"

    Fast, reproducible local stack for structured data, feature engineering, gradient boosting, tuning, and explainability.

    ```bash
    uv init tabular-ml && cd tabular-ml
    uv add polars duckdb scikit-learn lightgbm xgboost catboost optuna shap mlflow marimo
    uv run marimo edit
    ```

=== "Production LLM / Agent App"

    Typed agent orchestration backed by hybrid vector search, unified provider routing, tracing, and CI regression evals.

    ```bash
    uv init agent-app && cd agent-app
    uv add pydantic-ai langgraph litellm qdrant-client docling langfuse
    npx promptfoo@latest init
    ```

=== "Open-Weights Fine-Tuning"

    Low-VRAM LoRA / QLoRA / GRPO post-training workflow with experiment tracking and standardized post-train evaluation.

    ```bash
    uv init finetune-lab && cd finetune-lab
    uv add unsloth trl datasets huggingface-hub wandb inspect-ai
    ```

=== "Local / Private AI"

    Offline, privacy-first RAG and model serving on your laptop or Apple Silicon Mac with zero external API calls.

    ```bash
    # Download and serve an open-weights model locally
    ollama pull qwen3:8b

    # Add local document parsing, embeddings, vector DB, and tracing
    uv init private-rag && cd private-rag
    uv add docling sentence-transformers chromadb arize-phoenix
    ```

=== "Vibe → Agentic Coding"

    Pair a terminal coding agent with MCP tools and an AI-native IDE for spec-driven planning, editing, and test verification.

    ```bash
    # Pick one or more terminal agents
    npm install -g @anthropic-ai/claude-code
    npm install -g @google/gemini-cli
    uv tool install aider-chat
    ```

---

## LLM, Fine-Tuning, RAG, Agents, Serving & Evals

| Tool | Layer | Best For | License |
| :--- | :--- | :--- | :--- |
| **[Hugging Face](https://huggingface.co/)** | Hub / Models | Central ecosystem for open-weights models, datasets, `diffusers`, and `transformers` | `Open Source` / Hub |
| **[smolagents](https://github.com/huggingface/smolagents)** | Agents | Minimalist Hugging Face library for code-first agents with MCP support | `Open Source` |
| **[LangGraph](https://github.com/langchain-ai/langgraph)** | Agents | Stateful, cyclic graph orchestration for reliable multi-step agents | `Open Source` |
| **[PydanticAI](https://github.com/pydantic/pydantic-ai)** | Agents | Type-safe Python agent framework built around Pydantic validation | `Open Source` |
| **[DSPy](https://github.com/stanfordnlp/dspy)** | Agents | Declarative framework for programming and algorithmically optimizing LLM pipelines | `Open Source` |
| **[Model Context Protocol (MCP)](https://modelcontextprotocol.io/)** | Agents / Protocol | Open standard connecting LLMs and coding agents securely to external tools and data | `Open Source` |
| **[Unsloth](https://github.com/unslothai/unsloth)** | Fine-Tuning | High-speed, low-VRAM LoRA, QLoRA, and RL fine-tuning for open-weights LLMs | `Open Source` |
| **[TRL](https://github.com/huggingface/trl)** | Fine-Tuning | Post-training library for SFT, DPO, PPO, and GRPO alignment workflows | `Open Source` |
| **[Axolotl](https://github.com/axolotl-ai-cloud/axolotl)** | Fine-Tuning | YAML-driven multi-GPU fine-tuning supporting packing, LoRA, and DeepSpeed | `Open Source` |
| **[torchtune](https://github.com/pytorch/torchtune)** | Fine-Tuning | PyTorch-native library for authoring and running LLM fine-tuning recipes | `Open Source` |
| **[Triton](https://github.com/triton-lang/triton)** | Fine-Tuning / Kernels | Python-like language and compiler for writing custom high-speed GPU kernels | `Open Source` |
| **[vLLM](https://github.com/vllm-project/vllm)** | Serving | High-throughput, memory-efficient LLM serving engine (PagedAttention) | `Open Source` |
| **[SGLang](https://github.com/sgl-project/sglang)** | Serving | Fast structured generation and prefix-caching serving runtime (RadixAttention) | `Open Source` |
| **[Ollama](https://github.com/ollama/ollama)** | Serving | Simple local runtime for downloading and serving open-weights LLMs | `Open Source` |
| **[llama.cpp](https://github.com/ggml-org/llama.cpp)** | Serving | Portable C/C++ inference engine for quantized GGUF models on CPU and GPU | `Open Source` |
| **[LiteLLM](https://github.com/BerriAI/litellm)** | Serving / Gateway | Unified OpenAI-compatible SDK and proxy across 100+ LLM providers | `Open Source` |
| **[LlamaIndex](https://www.llamaindex.ai/)** | RAG | Data connectors, indexing, and workflows for context-augmented LLM apps | `Open Source` |
| **[Qdrant](https://qdrant.tech/)** | RAG / Vector DB | High-performance Rust vector search engine with payload filtering and hybrid search | `Open Source` |
| **[pgvector](https://github.com/pgvector/pgvector)** | RAG / Vector DB | Open-source vector similarity search extension right inside PostgreSQL | `Open Source` |
| **[LanceDB](https://lancedb.com/)** | RAG / Vector DB | Embedded, multimodal lakehouse vector database built on Apache Arrow | `Open Source` |
| **[Chroma](https://www.trychroma.com/)** | RAG / Vector DB | Developer-friendly embedded and server vector database for AI apps | `Open Source` |
| **[Docling](https://github.com/docling-project/docling)** | RAG / Parsing | Document parsing for PDFs, tables, slides, and layouts into clean Markdown/JSON | `Open Source` |
| **[Sentence-Transformers](https://www.sbert.net/)** | RAG / Embeddings | Widely used Python toolkit for open-weights embeddings and rerankers | `Open Source` |
| **[Promptfoo](https://github.com/promptfoo/promptfoo)** | Evals | CLI and framework for testing prompts, RAG pipelines, red-teaming, and evals in CI | `Open Source` |
| **[Inspect AI](https://github.com/UKGovernmentBEIS/inspect_ai)** | Evals | Reproducible LLM and agent capability evaluation framework | `Open Source` |
| **[Langfuse](https://langfuse.com/)** | Observability | Open-source LLM tracing, prompt management, datasets, and eval metrics | `Open Source` |
| **[Arize Phoenix](https://github.com/Arize-ai/phoenix)** | Observability | Self-hosted OpenTelemetry AI observability, tracing, and evaluation platform | `Open Source` |

---

## Vibe Coding & Agentic Coding Tools

| Tool | Mode | Best For | Open Source | MCP |
| :--- | :--- | :--- | :--- | :--- |
| **[Claude Code](https://www.anthropic.com/claude-code)** | `CLI` | Terminal-first agentic coding across large repos, tests, and git workflows | No | Yes |
| **[Cursor](https://cursor.com)** | `IDE` | AI-native IDE with multi-file editing, codebase indexing, and agent mode | No | Yes |
| **[Windsurf](https://windsurf.com)** | `IDE` | Agentic AI code editor with deep workspace context | No | Yes |
| **[Aider](https://aider.chat)** | `CLI` | Terminal pair-programmer that edits local git repositories cleanly | `Open Source` | — |
| **[Gemini CLI](https://github.com/google-gemini/gemini-cli)** | `CLI` | Google terminal coding agent with workspace, tool, and MCP support | `Open Source` | Yes |
| **[GitHub Copilot](https://github.com/features/copilot)** | `IDE` | Widely adopted autocomplete, chat, and coding agent integrated with GitHub | No | Yes |
| **[OpenAI Codex CLI](https://github.com/openai/codex)** | `CLI` | Local terminal coding agent by OpenAI with sandboxed execution | `Open Source` | Yes |
| **[Cline](https://github.com/cline/cline)** | `IDE` | VS Code coding agent with plan/act modes, terminal control, and MCP | `Open Source` | Yes |
| **[OpenCode](https://opencode.ai/)** | `CLI` | Provider-agnostic terminal coding agent built for multi-model workflows | `Open Source` | Yes |
| **[Replit Agent](https://replit.com)** | `Web` | Browser-based end-to-end app generation and one-click hosting | No | — |
| **[v0](https://v0.dev)** | `Web` | Rapid UI component and full-stack Next.js prototyping from prompts | No | — |
| **[Bolt.new](https://bolt.new)** | `Web` | Instant in-browser full-stack web app prototyping and deployment | No | — |
| **[Lovable](https://lovable.dev/)** | `Web` | Prompt-to-web-app builder with GitHub sync and hosted backend workflows | No | — |

---

## Classical ML, Deep Learning & Data Stack (Python)

| Library | Category | Best For |
| :--- | :--- | :--- |
| **[PyTorch](https://pytorch.org/)** | `Deep Learning` | Dominant deep learning framework for research and production |
| **[PyTorch Lightning](https://lightning.ai/docs/pytorch/stable/)** | `Deep Learning` | Clean boilerplate-free trainer and multi-GPU scaling wrapper for PyTorch |
| **[JAX](https://jax.readthedocs.io)** | `Deep Learning` | Composable array transformations and XLA compilation for high-performance research |
| **[Keras](https://keras.io/)** | `Deep Learning` | High-level multi-backend deep learning API (JAX, PyTorch, TensorFlow) |
| **[TensorFlow](https://www.tensorflow.org/)** | `Deep Learning` | End-to-end production ML and mobile/edge deployment platform |
| **[ONNX Runtime](https://onnxruntime.ai/)** | `Serving` | Cross-platform inference accelerator for CPU, GPU, mobile, and WebGPU |
| **[scikit-learn](https://scikit-learn.org/stable/)** | `Tabular` | Classic, unified Python toolkit for tabular ML and preprocessing |
| **[XGBoost](https://xgboost.ai)** | `Tabular` | Battle-tested gradient-boosted decision trees for tabular competitions and production |
| **[LightGBM](https://lightgbm.readthedocs.io)** | `Tabular` | Fast, histogram-based gradient boosting designed for large datasets |
| **[CatBoost](https://catboost.ai)** | `Tabular` | Gradient boosting with strong native handling of categorical features |
| **[Optuna](https://optuna.org)** | `Tabular` | Automated hyperparameter optimization with pruning and parallel workers |
| **[SHAP](https://shap.readthedocs.io/)** | `Tabular` | Game-theoretic local and global feature attribution and explainability |
| **[sktime](https://github.com/sktime/sktime)** | `Tabular` | Unified Python framework for forecasting, classification, and time-series ML |
| **[Polars](https://pola.rs)** | `Data` | Blazing-fast Rust-powered DataFrame library with lazy execution |
| **[DuckDB](https://duckdb.org)** | `Data` | In-process analytical SQL database ideal for local Parquet and ML pipelines |
| **[Ray](https://ray.io)** | `Data` | Distributed compute framework for scaling training, tuning, and serving |
| **[uv](https://docs.astral.sh/uv/)** | `Data` | Ultra-fast Rust-based Python package, virtual environment, and tool manager |
| **[marimo](https://marimo.io/)** | `Data` | Reactive Python notebook stored as pure, git-friendly `.py` scripts |
| **[JupyterLab](https://jupyter.org/)** | `Data` | Standard interactive notebook workspace for exploration and analysis |
| **[MLflow](https://mlflow.org/docs/latest/index.html)** | `Observability` | Open-source experiment tracking, model registry, and lifecycle management |
| **[Weights & Biases](https://wandb.ai)** | `Observability` | Experiment tracking, artifact versioning, and LLM/agent evaluation platform |
| **[Gradio](https://www.gradio.app/)** | `Web` | Rapid interactive Python demos for ML models and multimodal apps |
| **[Streamlit](https://streamlit.io/)** | `Web` | Pure-Python framework for building data apps and internal dashboards |
| **[OpenCV](https://opencv.org/)** | `Specialized` | Computer vision, video analytics, and image processing library |
| **[Librosa](https://github.com/librosa/librosa)** | `Specialized` | Audio and music signal analysis toolkit |
| **[Ludwig](https://github.com/ludwig-ai/ludwig)** | `Specialized` | Declarative, low-code deep learning and LLM fine-tuning framework |
| **[Magenta](https://magenta.tensorflow.org/)** | `Specialized` | Research tools exploring ML for music and art generation |
| **[Orange](https://orange.biolab.si/)** | `Specialized` | Open-source visual programming toolkit for data mining and ML |

---

## Multi-Language Libraries

=== ".NET / C#"

    - **[ML.NET](https://dotnet.microsoft.com/en-us/apps/machinelearning-ai/ml-dotnet)** — Official cross-platform open-source ML framework for .NET applications.
    - **[Accord.NET](http://accord-framework.net/)** — Scientific computing, computer vision, and ML framework for .NET.

=== "C++"

    - **[OpenNN](https://www.opennn.net/)** — Open-source C++ neural networks library.
    - **[Shogun](https://www.shogun-toolbox.org/)** — Long-running open-source C++ ML toolbox with multi-language bindings.
    - **[Tesseract OCR](https://github.com/tesseract-ocr/tesseract)** — Mature open-source optical character recognition engine.

=== "Java / JVM & Scala"

    - **[DeepLearning4j](https://deeplearning4j.org/)** — Deep learning suite for the JVM ecosystem.
    - **[Polynote](https://polynote.org/)** — IDE-inspired polyglot notebook supporting Scala and Python.
    - **[Stanford CoreNLP](https://stanfordnlp.github.io/CoreNLP/)** — Suite of natural language analysis tools written in Java.
    - **[tsml](https://github.com/uea-machine-learning/tsml)** — Java time-series machine learning toolkit.

=== "JavaScript / TS"

    - **[Transformers.js](https://huggingface.co/docs/transformers.js/)** — Run Hugging Face models directly in the browser or Node.js via ONNX/WebGPU.
    - **[Vercel AI SDK](https://sdk.vercel.ai/)** — Unified TypeScript toolkit for streaming LLMs, tool calling, and agents.
    - **[TensorFlow.js](https://www.tensorflow.org/js)** — Training and running ML models directly in the browser or Node.js.

=== "Julia"

    - **[Flux](https://fluxml.ai/)** — Pure-Julia differentiable deep learning library.
    - **[Knet](https://github.com/denizyuret/Knet.jl)** — Koç University deep learning framework for Julia.
    - **[TextAnalysis](https://github.com/JuliaText/TextAnalysis.jl)** — Julia toolkit for text processing and NLP.

=== "R"

    - **[tidymodels](https://www.tidymodels.org/)** — Modern, cohesive collection of R packages for modeling and machine learning.
    - **[caret](https://topepo.github.io/caret/index.html)** — Classic unified interface for classification and regression training.
    - **[e1071](https://cran.r-project.org/web/packages/e1071/index.html)** — SVMs, naive Bayes, and statistical utilities in R.
    - **[randomForest](https://cran.r-project.org/web/packages/randomForest/index.html)** — R implementation of Breiman's random forest algorithm.
    - **[Tidyverse](https://www.tidyverse.org/)** — Cohesive collection of R packages for data science workflows.

=== "Rust"

    - **[Candle](https://github.com/huggingface/candle)** — Minimalist ML framework for Rust focused on serverless performance and WASM.
    - **[Burn](https://burn.dev/)** — Flexible deep learning framework in Rust supporting GPU, CPU, and WebGPU backends.

=== "Swift / Apple"

    - **[MLX](https://github.com/ml-explore/mlx)** — Apple's array framework for fast ML training and inference on Apple Silicon.
    - **[Apple Core ML](https://developer.apple.com/documentation/coreml)** — On-device ML inference framework for iOS, macOS, and visionOS.

---

## Free GPU Compute, Notebooks, Cloud & Visual Platforms

| Platform | Category | Free Offering & Best For |
| :--- | :--- | :--- |
| **[Google Colab](https://colab.research.google.com/)** | `Free GPU` | Hosted Jupyter notebooks with free GPU/TPU access tiers for quick experiments |
| **[Kaggle Notebooks](https://www.kaggle.com/code)** | `Free GPU` | Generous weekly free GPU/TPU quota paired with public datasets and competitions |
| **[Hugging Face Spaces](https://huggingface.co/spaces)** | `Free GPU` | Free CPU hosting (and ZeroGPU demos) for Gradio, Streamlit, and static AI apps |
| **[Google AI Studio](https://aistudio.google.com/)** | `Free GPU` | Fast Gemini prototyping playground with free API tier and long-context testing |
| **[Lightning AI](https://lightning.ai/)** | `Free GPU` | Cloud Studios with starter free GPU credits for persistent PyTorch dev environments |
| **[Modal](https://modal.com/)** | `Free GPU` | Serverless Python GPUs and autoscaling inference with monthly free compute credits |
| **[AWS Free Tier](https://aws.amazon.com/free/)** | `Cloud` | Free-tier compute, storage, and managed ML experimentation |
| **AWS Managed AI** | `Cloud` | [SageMaker](https://aws.amazon.com/en/sagemaker/) · [Rekognition](https://aws.amazon.com/rekognition/) · [Amazon Lex](https://aws.amazon.com/lex/) — managed AWS ML and AI API services |
| **[Azure Free Account](https://azure.microsoft.com/en-us/free/)** | `Cloud` | Free services and starter credits for Azure AI and data tooling |
| **[GCP Free Tier](https://cloud.google.com/free#free-tier-products)** | `Cloud` | Always-free tiers plus starter credits for BigQuery and Vertex AI |
| **[Oracle Cloud Free Tier](https://www.oracle.com/cloud/free/#always-free)** | `Cloud` | Generous always-free ARM and compute instances |
| **[IBM Cloud Free Tier](https://www.ibm.com/cloud/free)** | `Cloud` | Lite plans and starter credits for IBM Cloud services |
| **[Alibaba Cloud Free Trial](https://www.alibabacloud.com/campaign/free-trial)** | `Cloud` | Introductory cloud compute and AI credits |
| **[KNIME](https://www.knime.com/)** | `Visual` | Open-source visual workflow platform for data analytics and ML |
| **[RapidMiner](https://rapidminer.com/)** | `Visual` | Visual data science platform (now part of Altair) |
| **[Weka](https://www.cs.waikato.ac.nz/ml/weka/)** | `Visual` | Classic educational Java suite for data mining algorithms |

---

<details markdown="1">
<summary><strong>Historical / Archived Tools (2020–2021)</strong></summary>

These projects were part of the original 2020–2021 edition and are now archived, deprecated, or superseded:

- **Google Research BERT (TF1)** (`github.com/google-research/bert`) — Original 2018 TensorFlow 1 reference repository; archived in favor of Hugging Face Transformers and modern encoder architectures.
- **Theano** (`deeplearning.net/software/theano/`) — Pioneering symbolic deep learning library (retired; PyTorch/JAX are modern successors).
- **Apache MXNet** (`mxnet.apache.org`) — Moved to the Apache Attic (retired).
- **bert-as-service** (`github.com/hanxiao/bert-as-service`) — Archived; superseded by `sentence-transformers` and modern embedding APIs.
- **Detectron (v1)** (`github.com/facebookresearch/Detectron`) — Superseded by Detectron2 and newer vision frameworks.
- **SimpleCV** (`simplecv.org`) — Legacy computer vision wrapper; use OpenCV directly.
- **Azure ML Studio (Classic)** (`studio.azureml.net`) & **Azure Notebooks** (`notebooks.azure.com`) — Retired in favor of Azure Machine Learning workspace and GitHub Codespaces / VS Code.
- **AWS DeepComposer** (`aws.amazon.com/deepcomposer/`) — Retired/sunset promotional ML keyboard service.
- **NVIDIA GauGAN** (`nvidia-research-mingyuliu.com/gaugan/`) — Legacy research demo superseded by modern diffusion models.

</details>
