import os  # standard library: lets us read environment variables (like API keys)

from dotenv import load_dotenv  # loads variables from the .env file into the environment

load_dotenv()  # reads .env now so the keys below are available

from llama_index.core import SimpleDirectoryReader, VectorStoreIndex  # load files; build a vector index
from llama_index.core.ingestion import IngestionPipeline  # runs a list of processing steps on documents
from llama_index.core.node_parser import SentenceWindowNodeParser  # splits text into small sentence chunks
from llama_index.core.postprocessor import (  # tools that change retrieved results after search
    MetadataReplacementPostProcessor,  # swaps a small sentence for its bigger surrounding window
    SentenceTransformerRerank,  # re-scores results with a reranker model for better order
)
from llama_index.core.retrievers import QueryFusionRetriever  # runs several retrievers and merges them
from llama_index.embeddings.huggingface import HuggingFaceEmbedding  # turns text into number vectors
from llama_index.llms.openrouter import OpenRouter  # connects to LLMs through OpenRouter
from llama_index.retrievers.bm25 import BM25Retriever  # keyword search (BM25) over the nodes
from llama_index.vector_stores.qdrant import QdrantVectorStore  # connects the index to Qdrant
from qdrant_client import QdrantClient  # client to talk to the Qdrant vector database
from ragas import SingleTurnSample  # a test case: question, answer, and contexts for scoring
from ragas.embeddings import LlamaIndexEmbeddingsWrapper  # lets RAGAS use our embedding model
from ragas.llms import LlamaIndexLLMWrapper  # lets RAGAS use our LLM
from ragas.metrics import Faithfulness, LLMContextPrecisionWithoutReference, ResponseRelevancy  # scoring metrics

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")  # read the OpenRouter key from .env
MAIN_MODEL = os.getenv("MAIN_MODEL")  # name of the model that writes the final answer
JUDGE_MODEL = os.getenv("JUDGE_MODEL")  # name of the cheap model that checks if context is enough
COLLECTION = "onais_resume"  # name of the collection in Qdrant
MAX_DEPTH = 3  # hard cap on search rounds: the loop runs at most 3 times, and stops earlier if the judge says the context is enough or a query repeats

# Vector store + embeddings
client = QdrantClient(path="onais_resume_qdrant")  # open a local Qdrant database folder
vector_store = QdrantVectorStore(client=client, collection_name=COLLECTION)  # point the store at our collection
embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5")  # small model that makes embeddings

# Nodes parsed every run: BM25 lives in memory and needs them
documents = SimpleDirectoryReader(
    input_dir=r"C:\Users\hp\Downloads\Onais Enterprise\AI Engineering\Onais AI Engineering\AI Evals\2 RAG Eval with RAGAS Framework\RAG Eval with RAGAS Practical\documents_to_retrieve",
    required_exts=[".pdf"],
    filename_as_id=True,  # stable IDs per file, useful for debugging
).load_data()  # read the PDFs into documents

node_parser = SentenceWindowNodeParser.from_defaults(  # create the sentence splitter
    window_size=3,  # keep 3 sentences of context around each sentence
    window_metadata_key="window",  # store that bigger window under this name
    original_text_metadata_key="original_text",  # store the original sentence under this name
)
nodes = IngestionPipeline(transformations=[node_parser]).run(documents=documents)  # split the PDF into nodes

# Build vector index once, reuse after
if client.collection_exists(COLLECTION):  # if the collection is already in Qdrant...
    index = VectorStoreIndex.from_vector_store(vector_store, embed_model=embed_model)  # ...load the existing index
else:  # otherwise (first run)...
    index = VectorStoreIndex(nodes, vector_store=vector_store, embed_model=embed_model)  # ...embed nodes and save them

llm = OpenRouter(  # the main answer model
    model=MAIN_MODEL,  # which model to use
    api_key=OPENROUTER_API_KEY,  # the key to access it
    request_timeout=120.0,  # wait up to 120 seconds for a reply
    max_tokens=1024,  # longest answer allowed, in tokens
    context_window=32768,  # how much text the model can read at once
)
judge = OpenRouter(model=JUDGE_MODEL, api_key=OPENROUTER_API_KEY, request_timeout=120.0, max_tokens=2048, context_window=32768)  # the cheap judge model

# Hybrid: vector + BM25, merged with RRF (num_queries=1 = no extra query generation)
fusion = QueryFusionRetriever(  # combines several search methods into one
    [
        index.as_retriever(similarity_top_k=6),  # vector search, top 6 results
        BM25Retriever.from_defaults(nodes=nodes, similarity_top_k=6),  # keyword search, top 6 results
    ],
    llm=judge,
    similarity_top_k=6,  # return the top 6 after merging
    num_queries=1,  # do not generate extra query variants
    mode="reciprocal_rerank",  # merge the two lists using RRF
    use_async=False,  # run searches one after another
)

window_swap = MetadataReplacementPostProcessor(target_metadata_key="window")  # replace each sentence with its window
reranker = SentenceTransformerRerank(model="BAAI/bge-reranker-large", top_n=3)  # reranker keeps the best 3

# RAGAS judge + metrics
judge_llm = LlamaIndexLLMWrapper(judge)  # wrap the judge model so RAGAS can use it
judge_embeddings = LlamaIndexEmbeddingsWrapper(embed_model)  # wrap the embedding model for RAGAS
metrics = {  # dictionary of scoring metrics
    "faithfulness": Faithfulness(llm=judge_llm),  # is the answer supported by the context?
    "answer_relevancy": ResponseRelevancy(llm=judge_llm, embeddings=judge_embeddings),  # does the answer fit the question?
    "context_precision": LLMContextPrecisionWithoutReference(llm=judge_llm),  # is the context useful, not noise?
}

# Recursive retrieval loop
question = "What is CNIC number of Unais Amanullah and explain what was his final assessment project about"  # the user's question
query = question  # the search query starts as the question
seen_queries = set()  # remember queries already searched, to avoid repeats
seen_ids = set()  # remember chunk IDs already collected, to avoid duplicates
gathered = []  # list of all useful results found so far

for depth in range(MAX_DEPTH):  # run at most MAX_DEPTH rounds
    if query in seen_queries:  # if we already searched this exact query...
        break  # ...stop the loop
    seen_queries.add(query)  # mark this query as searched

    hits = fusion.retrieve(query)  # BM25 + vector + RRF search
    hits = window_swap.postprocess_nodes(hits)  # swap sentences for their windows
    hits = reranker.postprocess_nodes(hits, query_str=query)  # re-sort and keep the best 3

    for h in hits:  # go through each result
        if h.node.node_id not in seen_ids:  # if it is new...
            seen_ids.add(h.node.node_id)  # ...mark it as seen
            gathered.append(h)  # ...and save it

    context = "\n---\n".join(h.node.get_content() for h in gathered)  # join all text into one block
    verdict = judge.complete(  # ask the judge model
        f"Question: {question}\n\nContext:\n{context}\n\n"  # give it the question and context
        "Can the question be fully answered from this context? "  # ask if the context is enough
        'Reply with exactly one line: "SUFFICIENT" or "FOLLOWUP: <new search query>".'  # required answer format
    ).text.strip()  # get the reply text and remove extra spaces

    if not verdict:  # judge returned nothing
        print("Judge returned empty output, stopping")  # explain why the loop ended
        break  # stop the loop

    print(f"hop {depth + 1} | query: {query} | verdict: {verdict}")  # print what happened this round

    if verdict.startswith("FOLLOWUP:"):  # if the judge needs more info...
        query = verdict.removeprefix("FOLLOWUP:").strip()  # ...use its new query next round
    else:  # otherwise the context is enough
        break  # stop the loop

# Answer once, after loop
context = "\n---\n".join(h.node.get_content() for h in gathered)  # join all gathered text
answer = llm.complete(  # ask the main model for the answer
    f"Answer using only this context.\n\nContext:\n{context}\n\nQuestion: {question}"  # prompt with context and question
).text.strip()  # get the answer text without extra spaces
print("ANSWER:", answer)  # print the answer

if not answer:  # if the model returned nothing...
    raise SystemExit("Main model returned nothing. Raise max_tokens or change MAIN_MODEL.")  # stop with a message

# Score
sample = SingleTurnSample(  # package question, answer, and contexts for scoring
    user_input=question,  # the original question
    response=answer,  # the model's answer
    retrieved_contexts=[h.node.get_content() for h in gathered],  # the text that was used
)
for name, metric in metrics.items():  # go through each metric
    print(f"{name}: {metric.single_turn_score(sample)}")  # compute and print its score