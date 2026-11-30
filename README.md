# RAG Evaluation with RAGAS

A recursive, hybrid retrieval pipeline over PDF documents, with LLM-judged multi-hop search and RAGAS scoring of the final answer.

## How it works

1. **Load** PDFs from a folder with LlamaIndex.
2. **Split** each PDF into sentences, keeping a 3-sentence window around each one.
3. **Index** the sentences in a local Qdrant vector database (embeddings: `BAAI/bge-small-en-v1.5`).
4. **Retrieve** with hybrid search: vector search + BM25 keyword search, merged with Reciprocal Rank Fusion.
5. **Refine** results: swap each sentence for its surrounding window, then rerank with `BAAI/bge-reranker-large`.
6. **Recurse**: a judge LLM checks whether the context answers the question. If not, it writes a follow-up query. Up to 3 rounds.
7. **Answer** with the main LLM, using only the gathered context.
8. **Score** the answer with RAGAS: faithfulness, answer relevancy, and context precision.

## Requirements

- Python 3.10+
- An [OpenRouter](https://openrouter.ai) API key

## Setup

```bash
python -m venv venv
venv\Scripts\activate        # Windows
pip install -r requirements.txt
```

Copy the `.env` template and add your key:

```
OPENROUTER_API_KEY=your_key_here
MAIN_MODEL=your/main-model
JUDGE_MODEL=your/judge-model
```

Put your PDFs in the `documents_to_retrieve` folder. The first run creates the Qdrant index in `onais_resume_qdrant/`.

## Run

```bash
python main.py
```

Each hop prints its query and verdict. The script then prints the answer and the three RAGAS scores.

## Configuration

| Setting | Where | Purpose |
|---|---|---|
| `MAX_DEPTH` | script | Maximum search rounds (default 3) |
| `COLLECTION` | script | Qdrant collection name |
| `window_size` | script | Sentences of context per chunk (default 3) |
| `top_n` | reranker | Results kept after reranking (default 3) |

## Notes

- The `input_dir` path in the script is a local Windows path. Change it to a relative path (for example `./documents_to_retrieve`) before sharing.
- Do not commit personal documents, such as CVs or ID details, to a public repository. The `.gitignore` excludes the `documents_to_retrieve/` folder and the local Qdrant database.
- The first run downloads the embedding and reranker models from Hugging Face.
