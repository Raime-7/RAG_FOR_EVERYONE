# RAG Evaluation with RAGAS

A recursive, hybrid retrieval pipeline over PDF documents. A judge LLM decides when the retrieved context is enough, and RAGAS scores the final answer.

## How it works

1. **Load** PDFs from a folder with LlamaIndex.
2. **Split** each PDF into sentences, keeping a 3-sentence window around each one.
3. **Index** the sentences in a local Qdrant vector database (embeddings: `BAAI/bge-small-en-v1.5`).
4. **Retrieve** with hybrid search: vector search plus BM25 keyword search, merged with Reciprocal Rank Fusion.
5. **Refine** results: swap each sentence for its surrounding window, then rerank with `BAAI/bge-reranker-large`.
6. **Recurse**: a judge LLM checks whether the context answers the question. If not, it writes a follow-up query. Up to 3 rounds.
7. **Answer** with the main LLM, using only the gathered context.
8. **Score** the answer with RAGAS: faithfulness, answer relevancy, and context precision.

## Project structure

```
.
├── main.py              # the pipeline
├── requirements.txt     # Python dependencies
├── .env                 # your API keys and model names (not committed)
├── .gitignore           # keeps secrets and personal files out of Git
├── README.md
├── documents_to_retrieve/   # your PDFs (not committed)
└── qdrant_db/           # local vector index, created on first run (not committed)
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

The first run downloads the embedding and reranker models from Hugging Face and builds the index in `qdrant_db/`. Later runs reuse the index.

Each search round prints its query and the judge's verdict. The script then prints the answer and the three RAGAS scores.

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

The script uses LlamaIndex, so you can switch the main and judge models to other providers. Only the LLM setup changes. Retrieval, RAGAS, and the rest of the code stay the same.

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

# Ollama needs no key. Install Ollama and run: ollama pull llama3.1
```

Keep only the keys you use. Add one `LLM_PROVIDER` line to choose the provider:

```
LLM_PROVIDER=openrouter        # openrouter | openai | anthropic | google | ollama | huggingface
MAIN_MODEL=your-main-model
JUDGE_MODEL=your-judge-model
```

### 3. Replace the LLM setup in `main.py`

Add this function near the top of `main.py`, below the constants. It returns an LLM for the chosen provider. Add the imports inside the function so you only need the package for the provider you use.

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

Also update the check at the top of `check_env()` so it requires the key for your provider, not always `OPENROUTER_API_KEY`.

### Example model names

Model names change often. Check each provider's current list before you set them.

| Provider | Example `MAIN_MODEL` | Notes |
|---|---|---|
| OpenRouter | `openai/gpt-4o-mini` | Any model listed on openrouter.ai |
| OpenAI | `gpt-4o-mini` | Needs an OpenAI API account |
| Anthropic | `claude-3-5-haiku-latest` | Any current Claude model |
| Google AI Studio | `gemini-2.0-flash` | Free tier available in AI Studio |
| Ollama | `llama3.1` | Runs on your machine. Pull it first with `ollama pull` |
| Hugging Face | `meta-llama/Llama-3.1-8B-Instruct` | Model must be available on the Inference API |

### Notes on switching

- **Local models (Ollama)** have no key and no cost, but answers depend on your hardware. Smaller models may follow the judge's one-line format less reliably. If the judge output is wrong, try a larger model.
- **The judge's output format matters.** The loop expects exactly `SUFFICIENT` or `FOLLOWUP: <query>`. Use a model that follows instructions well for `JUDGE_MODEL`.
- **Context window and output limits** differ between models. If you get a token-limit error, lower `ANSWER_MAX_TOKENS` or `CONTEXT_WINDOW`.
- **RAGAS** uses the judge model, so scoring cost and speed follow the judge you choose.
- Do not put keys in `main.py`. Keep them in `.env`.

## Notes

- Do not commit personal documents such as CVs or ID details to a public repository. `.gitignore` excludes `documents_to_retrieve/` and `qdrant_db/`.
- If `.gitignore` still lists `onais_resume_qdrant/`, change it to `qdrant_db/`.
- The first run downloads the embedding and reranker models from Hugging Face, which can take several minutes.
- If you change the embedding model, delete `qdrant_db/` and run again so the index is rebuilt.
