# 🛠️ Tools, Frameworks & Libraries

Modern ecosystem directory spanning LLMs, agents, MCP, evals, vibe/agentic coding tools, classical ML, multi-language libraries, and cloud free tiers. Retired 2020–2021 tools are preserved in the collapsed archive at the bottom.

---

## LLM, Agent, Inference & Eval Ecosystem

### Open-Source Model & Agent Libraries

- **[Hugging Face Transformers / Hub](https://huggingface.co/)** — Central ecosystem for open-weights models, datasets, `diffusers`, and `trl`.
- **[smolagents](https://github.com/huggingface/smolagents)** — Minimalist Hugging Face library for code-first agents with MCP support.
- **[LangGraph](https://github.com/langchain-ai/langgraph)** — Stateful, cyclic graph orchestration for reliable multi-step agents.
- **[PydanticAI](https://github.com/pydantic/pydantic-ai)** — Type-safe Python agent framework built around Pydantic validation.
- **[DSPy](https://github.com/stanfordnlp/dspy)** — Declarative framework for programming and algorithmically optimizing LLM pipelines.
- **[Model Context Protocol (MCP)](https://modelcontextprotocol.io/)** — Open standard connecting LLMs and coding agents securely to external tools and data.

### Inference & Local Serving

- **[vLLM](https://github.com/vllm-project/vllm)** — High-throughput, memory-efficient LLM serving engine (PagedAttention).
- **[Ollama](https://github.com/ollama/ollama)** — Simple local runtime for downloading and serving open-weights LLMs.
- **[llama.cpp](https://github.com/ggml-org/llama.cpp)** — Fast, portable C/C++ inference engine for quantized models on CPU and consumer GPUs.

### Evaluation & Testing

- **[Promptfoo](https://github.com/promptfoo/promptfoo)** — CLI and framework for testing prompts, RAG pipelines, red-teaming, and evals in CI.
- **[Inspect AI](https://github.com/UKGovernmentBEIS/inspect_ai)** — Open-source framework for reproducible LLM and agent capability evaluations.

---

## Vibe Coding & Agentic Coding Tools

| Tool | Best For | Website |
| :--- | :--- | :--- |
| **Claude Code** | Terminal-first agentic coding across large repos, tests, and git workflows | [claude.com/product/claude-code](https://www.anthropic.com/claude-code) |
| **Cursor** | AI-native IDE with multi-file editing, codebase indexing, and agent mode | [cursor.com](https://cursor.com) |
| **Windsurf** | Agentic AI code editor with deep workspace context | [windsurf.com](https://windsurf.com) |
| **Aider** | Open-source terminal pair-programmer that edits local git repositories | [aider.chat](https://aider.chat) |
| **Gemini CLI** | Open-source Google terminal coding agent with workspace, tool, and MCP support | [github.com/google-gemini/gemini-cli](https://github.com/google-gemini/gemini-cli) |
| **GitHub Copilot** | Widely adopted IDE autocomplete, chat, and coding agent integrated with GitHub | [github.com/features/copilot](https://github.com/features/copilot) |
| **OpenAI Codex CLI** | Open-source local terminal coding agent by OpenAI | [github.com/openai/codex](https://github.com/openai/codex) |
| **Replit Agent** | Browser-based end-to-end app generation and one-click hosting (great for vibe coding) | [replit.com](https://replit.com) |
| **v0** | Rapid UI component and full-stack Next.js prototyping from prompts | [v0.dev](https://v0.dev) |
| **Bolt.new** | Instant in-browser full-stack web app prototyping and deployment | [bolt.new](https://bolt.new) |

---

## Classical ML, Deep Learning & Data Engineering (Python)

### Core Modern Stack

- **[PyTorch](https://pytorch.org/)** — Dominant deep learning framework for research and production.
- **[JAX](https://jax.readthedocs.io)** — Composable array transformations and XLA compilation for high-performance ML research.
- **[scikit-learn](https://scikit-learn.org/stable/)** — Classic, unified Python toolkit for tabular ML and preprocessing.
- **[XGBoost](https://xgboost.ai)** · **[LightGBM](https://lightgbm.readthedocs.io)** · **[CatBoost](https://catboost.ai)** — Industry-standard gradient-boosted decision trees for tabular data.
- **[Optuna](https://optuna.org)** — Automated hyperparameter optimization framework.
- **[Polars](https://pola.rs)** — Blazing-fast Rust-powered DataFrame library with lazy execution.
- **[DuckDB](https://duckdb.org)** — In-process analytical SQL database ideal for local ML data pipelines.
- **[Ray](https://ray.io)** — Distributed compute framework for scaling training, tuning, and serving.
- **[MLflow](https://mlflow.org/docs/latest/index.html)** — Open-source experiment tracking, model registry, and lifecycle management.
- **[Weights & Biases](https://wandb.ai)** — Experiment tracking, artifact versioning, and LLM/agent evaluation platform.

### Specialized & Preserved Python Libraries

- **[BERT](https://github.com/google-research/bert)** — Original Google Research BERT reference repository.
- **[Keras](https://keras.io/)** — High-level multi-backend deep learning API (JAX, PyTorch, TensorFlow).
- **[Librosa](https://github.com/librosa/librosa)** — Audio and music signal analysis toolkit.
- **[Ludwig](https://github.com/ludwig-ai/ludwig)** — Declarative, low-code deep learning framework.
- **[Magenta](https://magenta.tensorflow.org/)** — Research tools exploring ML for music and art generation.
- **[OpenCV](https://opencv.org/)** — Computer vision and image processing library.
- **[Orange](https://orange.biolab.si/)** — Open-source visual programming toolkit for data mining and ML.
- **[sktime](https://github.com/sktime/sktime)** — Unified Python framework for machine learning with time series.
- **[TensorFlow](https://www.tensorflow.org/)** — End-to-end production ML and mobile deployment platform.

---

## Multi-Language Libraries

=== ".NET / C#"

    - **[Accord.NET](http://accord-framework.net/)** — Scientific computing, computer vision, and ML framework for .NET.

=== "C++"

    - **[OpenNN](https://www.opennn.net/)** — Open-source C++ neural networks library.
    - **[Tesseract OCR](https://github.com/tesseract-ocr/tesseract)** — Mature open-source optical character recognition engine.

=== "Java / JVM & Scala"

    - **[DeepLearning4j](https://deeplearning4j.org/)** — Deep learning suite for the JVM ecosystem.
    - **[Polynote](https://polynote.org/)** — IDE-inspired polyglot notebook supporting Scala and Python.
    - **[Stanford CoreNLP](https://stanfordnlp.github.io/CoreNLP/)** — Suite of natural language analysis tools written in Java.
    - **[tsml](https://github.com/uea-machine-learning/tsml)** — Java time-series machine learning toolkit.

=== "JavaScript"

    - **[TensorFlow.js](https://www.tensorflow.org/js)** — Training and running ML models directly in the browser or Node.js.

=== "Julia"

    - **[Flux](https://fluxml.ai/)** — Pure-Julia differentiable deep learning library.
    - **[Knet](https://github.com/denizyuret/Knet.jl)** — Koç University deep learning framework for Julia.
    - **[TextAnalysis](https://github.com/JuliaText/TextAnalysis.jl)** — Julia toolkit for text processing and NLP.

=== "R"

    - **[caret](https://topepo.github.io/caret/index.html)** — Classic unified interface for classification and regression training.
    - **[e1071](https://cran.r-project.org/web/packages/e1071/index.html)** — SVMs, naive Bayes, and statistical utilities in R.
    - **[randomForest](https://cran.r-project.org/web/packages/randomForest/index.html)** — R implementation of Breiman's random forest algorithm.
    - **[Tidyverse](https://www.tidyverse.org/)** — Cohesive collection of R packages for data science workflows.

=== "Swift / Apple"

    - **[Apple Core ML](https://developer.apple.com/documentation/coreml)** — On-device ML inference framework for iOS, macOS, and visionOS.

---

## Cloud Free Tiers

- **[Alibaba Cloud Free Trial](https://www.alibabacloud.com/campaign/free-trial)** — Introductory cloud compute and AI credits.
- **[AWS Free Tier](https://aws.amazon.com/free/)** — Free-tier compute, storage, and managed ML experimentation.
- **[Azure Free Account](https://azure.microsoft.com/en-us/free/)** — Free services and credits for Azure AI and data tooling.
- **[GCP Free Tier](https://cloud.google.com/free#free-tier-products)** — Always-free tiers plus starter credits for BigQuery and Vertex AI.
- **[IBM Cloud Free Tier](https://www.ibm.com/cloud/free)** — Lite plans and starter credits for IBM Cloud services.
- **[Oracle Cloud Free Tier](https://www.oracle.com/cloud/free/#always-free)** — Generous always-free ARM/compute instances.

---

## Notebooks & Visual AI Platforms

- **[AWS SageMaker](https://aws.amazon.com/en/sagemaker/)** · **[AWS Rekognition](https://aws.amazon.com/rekognition/)** · **[Amazon Lex](https://aws.amazon.com/lex/)** — Managed AWS ML and AI API services.
- **[Google Colab](https://colab.research.google.com/)** — Hosted Jupyter notebooks with free GPU/TPU access tiers.
- **[KNIME](https://www.knime.com/)** — Open-source visual workflow platform for data analytics and ML.
- **[RapidMiner](https://rapidminer.com/)** — Visual data science platform (now part of Altair).
- **[Shogun](https://www.shogun-toolbox.org/)** — Long-running open-source C++ ML toolbox with multi-language bindings.
- **[Weka](https://www.cs.waikato.ac.nz/ml/weka/)** — Classic educational Java suite for data mining algorithms.

---

<details markdown="1">
<summary><strong>Historical / Archived Tools (2020–2021)</strong></summary>

These projects were part of the original 2020–2021 edition and are now archived, deprecated, or superseded:

- **Theano** (`deeplearning.net/software/theano/`) — Pioneering symbolic deep learning library (retired; PyTorch/JAX are modern successors).
- **Apache MXNet** (`mxnet.apache.org`) — Moved to the Apache Attic (retired).
- **bert-as-service** (`github.com/hanxiao/bert-as-service`) — Archived; superseded by `sentence-transformers` and modern embedding APIs.
- **Detectron (v1)** (`github.com/facebookresearch/Detectron`) — Superseded by Detectron2 and newer vision frameworks.
- **SimpleCV** (`simplecv.org`) — Legacy computer vision wrapper; use OpenCV directly.
- **Azure ML Studio (Classic)** (`studio.azureml.net`) & **Azure Notebooks** (`notebooks.azure.com`) — Retired in favor of Azure Machine Learning workspace and GitHub Codespaces / VS Code.
- **AWS DeepComposer** (`aws.amazon.com/deepcomposer/`) — Retired/sunset promotional ML keyboard service.
- **NVIDIA GauGAN** (`nvidia-research-mingyuliu.com/gaugan/`) — Legacy research demo superseded by modern diffusion models.

</details>
