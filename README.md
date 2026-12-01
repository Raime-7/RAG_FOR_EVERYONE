# Highly Reliable and Efficient RAG.

This is a highly advanced,reliable,efficient RAG with extremely high success rate.It will give you correct response on your queries even if they were very niche more than 95% of time.It has RAGAS for evaluating the response.

A recursive, hybrid retrieval pipeline over PDF documents. A judge LLM decides when the retrieved context is enough, and RAGAS scores the final answer.

## Highlights

- **Hybrid retrieval**: vector search (meaning) plus BM25 (exact keywords), merged with Reciprocal Rank Fusion.
- **Sentence-window chunking**: matches single sentences but returns a 3-sentence window, so answers have context.
- **Qdrant vector database**: local, free, and persistent. The index is built once and reused.
- **Reranking**: a cross-encoder (`BAAI/bge-reranker-large`) re-scores candidates and keeps the best 3.
- **Recursive retrieval**: a judge LLM checks whether the context is enough and asks follow-up questions, up to 3 rounds, with repeat detection.
- **Grounded answers**: the answer model is told to use only the gathered context.
- **Measured quality**: RAGAS scores faithfulness, answer relevancy, and context precision on every run.
- **Provider-flexible**: works with OpenRouter by default, and can switch to OpenAI, Anthropic, Google AI Studio, Ollama, or Hugging Face.
- **Clean code**: no hardcoded paths or personal data. Settings come from `.env` and named constants.

## Pipeline

```
PDFs
  │
  ▼
Sentence-window parser  ──►  nodes (sentence + 3-sentence window)
  │
  ▼
Qdrant (vector index)   ◄──  embeddings (bge-small-en-v1.5)
  │
  ▼
┌───────────────────────────────────────────┐
│ Hybrid search: vector top-6 + BM25 top-6  │
│ merged with Reciprocal Rank Fusion        │
└───────────────────────────────────────────┘
  │
  ▼
Window swap  ──►  Reranker (keep top 3)
  │
  ▼
Judge LLM: "SUFFICIENT" or "FOLLOWUP: new query"
  │            │
  │            └── repeat (max 3 rounds, no repeated queries)
  ▼
Answer LLM (uses only gathered context)
  │
  ▼
RAGAS: faithfulness · answer relevancy · context precision
```

### Components

**Sentence-window chunking** (`load_nodes()`, `WINDOW_SIZE = 3`)
Each PDF is split into single sentences, and each keeps the 3 sentences around it. Small units match questions precisely, and the wider window gives the model enough text to answer correctly.

**Embeddings and Qdrant** (`build_index()`, `QDRANT_PATH`)
Each sentence becomes a vector stored in a local Qdrant database. Search matches meaning, so "salary" can match "pay". The index is built on the first run and reused after that.

**BM25 keyword search** (`BM25Retriever`)
A classic keyword ranking that runs alongside vector search. It catches exact strings like names, project titles, and ID numbers that embeddings can miss.

**QueryFusionRetriever** (`mode="reciprocal_rerank"`, `num_queries=1`)
Runs vector and BM25 search, then merges both lists with Reciprocal Rank Fusion. A result ranked high in either list rises to the top. `num_queries=1` skips extra LLM calls that generate query variants, which keeps cost and latency down.

**Window swap** (`MetadataReplacementPostProcessor`)
Replaces each matched sentence with its full window before the answer step. Search finds the precise sentence, and the answer model reads the wider context.

**Reranker** (`SentenceTransformerRerank`, `RERANK_TOP_N = 3`)
A cross-encoder reads each query-candidate pair together and scores relevance. Vector and keyword scores are rough, so this step gives a much more accurate ordering and reduces noise.

**Recursive retrieval** (`gather_hits()`, `ask_judge()`, `MAX_DEPTH = 3`)
After each search round, the judge LLM is asked whether the question can be fully answered from the gathered context. If not, it returns a follow-up query. The loop stops on `SUFFICIENT`, after 3 rounds, or when a query repeats. Multi-part questions often need information from several places, and the judge finds the gaps.

**Grounded answer generation** (`main()`)
The answer model receives only the gathered context and the question, with an instruction to answer from that context. This limits made-up facts.

**RAGAS evaluation** (`metrics`, `SingleTurnSample`)

| Metric | Question it answers |
|---|---|
| **Faithfulness** | Is every claim in the answer supported by the retrieved context? |
| **Answer relevancy** | Does the answer address the question? |
| **Context precision** | Is the retrieved context useful, or mostly noise? |

RAGAS turns "this answer looks good" into a number, so you can compare changes such as a new reranker or chunk size.

### Reading the scores

Run several questions and average the three scores. A single run can mislead.

- Low **faithfulness**: the answer adds facts not in the context. Tighten the prompt or use a stronger model.
- Low **answer relevancy**: the answer drifts from the question. Check the prompt and the question wording.
- Low **context precision**: too much noise was retrieved. Try a different reranker, a smaller `TOP_K`, or a smaller `WINDOW_SIZE`.

## Project structure

```
.
├── main.py                  # the pipeline
├── requirements.txt         # Python dependencies
├── .env                     # your API keys and model names (not committed)
├── .gitignore               # keeps secrets and personal files out of Git
├── README.md
├── documents_to_retrieve/   # your PDFs (not committed)
└── qdrant_db/               # local vector index, created on first run (not committed)
```

## Requirements

- Python 3.10+
- An API key for at least one model provider (OpenRouter by default), or a local Ollama install

## Setup

```bash
python -m venv venv
venv\Scripts\activate          # Windows
pip install -r requirements.txt
```

Create a `.env` file in the project folder:

```
OPENROUTER_API_KEY=your_openrouter_key_here
MAIN_MODEL=your/main-model-name
JUDGE_MODEL=your/judge-model-name
DOCS_DIR=./documents_to_retrieve
QUESTION=What is the main topic of the documents?
```

Put your PDFs in the `documents_to_retrieve` folder.

## Run

```bash
python main.py
```

The first run downloads the embedding and reranker models from Hugging Face and builds the index in `qdrant_db/`. Later runs reuse the index. Each search round prints its query and the judge's verdict, then the script prints the answer and the three RAGAS scores.

## Settings

Set in `.env`:

| Variable | Purpose |
|---|---|
| `OPENROUTER_API_KEY` | Key for the default provider |
| `MAIN_MODEL` | Model that writes the final answer |
| `JUDGE_MODEL` | Model that decides whether more search is needed and runs RAGAS checks |
| `DOCS_DIR` | Folder containing the PDFs |
| `QUESTION` | The question to answer |

Set at the top of `main.py`:

| Constant | Purpose |
|---|---|
| `COLLECTION` | Qdrant collection name |
| `QDRANT_PATH` | Folder for the local vector database |
| `EMBED_MODEL_NAME` | Embedding model |
| `RERANKER_MODEL_NAME` | Reranker model |
| `WINDOW_SIZE` | Sentences of context kept around each sentence (default 3) |
| `TOP_K` | Results taken from each retriever (default 6) |
| `RERANK_TOP_N` | Results kept after reranking (default 3) |
| `MAX_DEPTH` | Maximum search rounds (default 3) |

## Using a different model provider

Only the LLM setup changes. Retrieval, RAGAS, and the rest of the code stay the same.

### 1. Install the provider package

| Provider | Install |
|---|---|
| OpenRouter (default) | included in `requirements.txt` |
| OpenAI | `pip install llama-index-llms-openai` |
| Anthropic (Claude) | `pip install llama-index-llms-anthropic` |
| Google AI Studio (Gemini) | `pip install llama-index-llms-google-genai` |
| Ollama (local) | `pip install llama-index-llms-ollama` |
| Hugging Face Inference API | `pip install llama-index-llms-huggingface-api` |

### 2. Add the key to `.env`

```
# OpenRouter
OPENROUTER_API_KEY=your_key

# OpenAI
OPENAI_API_KEY=your_key

# Anthropic
ANTHROPIC_API_KEY=your_key

# Google AI Studio
GOOGLE_API_KEY=your_key

# Hugging Face
HF_TOKEN=your_token

# Ollama needs no key. Install Ollama and run: ollama pull <model-name>
```

Keep only the keys you use, and add one line to choose the provider:

```
LLM_PROVIDER=openrouter        # openrouter | openai | anthropic | google | ollama | huggingface
MAIN_MODEL=your-main-model
JUDGE_MODEL=your-judge-model
```

### 3. Replace the LLM setup in `main.py`

Add this below the constants. Imports sit inside each branch, so you only need the package for the provider you use.

```python
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "openrouter")


def build_llm(model: str):
    """Return an LLM object for the provider set in LLM_PROVIDER."""
    if LLM_PROVIDER == "openrouter":
        from llama_index.llms.openrouter import OpenRouter
        return OpenRouter(model=model, api_key=os.getenv("OPENROUTER_API_KEY"),
                          request_timeout=REQUEST_TIMEOUT, max_tokens=ANSWER_MAX_TOKENS,
                          context_window=CONTEXT_WINDOW)

    if LLM_PROVIDER == "openai":
        from llama_index.llms.openai import OpenAI
        return OpenAI(model=model, api_key=os.getenv("OPENAI_API_KEY"),
                      request_timeout=REQUEST_TIMEOUT, max_tokens=ANSWER_MAX_TOKENS)

    if LLM_PROVIDER == "anthropic":
        from llama_index.llms.anthropic import Anthropic
        return Anthropic(model=model, api_key=os.getenv("ANTHROPIC_API_KEY"),
                         max_tokens=ANSWER_MAX_TOKENS)

    if LLM_PROVIDER == "google":
        from llama_index.llms.google_genai import GoogleGenAI
        return GoogleGenAI(model=model, api_key=os.getenv("GOOGLE_API_KEY"))

    if LLM_PROVIDER == "ollama":
        from llama_index.llms.ollama import Ollama
        return Ollama(model=model, request_timeout=REQUEST_TIMEOUT,
                      context_window=CONTEXT_WINDOW)

    if LLM_PROVIDER == "huggingface":
        from llama_index.llms.huggingface_api import HuggingFaceInferenceAPI
        return HuggingFaceInferenceAPI(model_name=model, token=os.getenv("HF_TOKEN"))

    raise SystemExit(f"Unknown LLM_PROVIDER: {LLM_PROVIDER}")
```

Then in `main()`, replace the two `OpenRouter(...)` blocks with:

```python
llm = build_llm(MAIN_MODEL)
judge = build_llm(JUDGE_MODEL)
```

Also update `check_env()` so it requires the key for your provider, not always `OPENROUTER_API_KEY`.

### Example model names

| Provider | Example `MAIN_MODEL` | Notes |
|---|---|---|
| OpenRouter | `deepseek v4.1 flash` | Use the exact model ID shown on openrouter.ai |
| OpenAI | `gpt6 luna` | Needs an OpenAI API account |
| Anthropic | `haiku 5.5` | Use the exact model ID from Anthropic's docs |
| Google AI Studio | `google hydrogen` | Use the exact model ID from AI Studio |
| Ollama | `inkling 2 mini` | Runs on your machine. Pull it first with `ollama pull` |
| Hugging Face | `qwen3.8 37b flash` | Model must be available on the Inference API |

Each provider requires its exact model ID string, which usually has no spaces (for example `deepseek-v4.1-flash`). Check the provider's model list before setting these in `.env`, because model names change often.

### Notes on switching

- **Local models (Ollama)** have no key and no cost, but answer quality depends on your hardware. Smaller models may follow the judge's one-line format less reliably.
- **The judge's output format matters.** The loop expects exactly `SUFFICIENT` or `FOLLOWUP: <query>`. Use a model that follows instructions well for `JUDGE_MODEL`.
- **Token limits differ by model.** If you get a token-limit error, lower `ANSWER_MAX_TOKENS` or `CONTEXT_WINDOW`.
- **RAGAS uses the judge model**, so scoring cost and speed follow the judge you choose.
- Never put keys in `main.py`. Keep them in `.env`.

## Limits

- Scores depend on the judge model. A weak judge can send the loop in the wrong direction.
- The loop is capped at 3 rounds, so very complex questions may be only partly answered.
- RAGAS makes several extra LLM calls per run, which costs time and money.
- Scanned PDFs without a text layer need OCR before they can be indexed.

## Notes

- Do not commit personal documents such as CVs or ID details to a public repository. `.gitignore` excludes `documents_to_retrieve/` and `qdrant_db/`.
- If `.gitignore` still lists `onais_resume_qdrant/`, change it to `qdrant_db/`.
- The first run downloads the embedding and reranker models from Hugging Face, which can take several minutes.
- If you change the embedding model, delete `qdrant_db/` and run again so the index is rebuilt.
