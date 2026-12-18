from langchain_qdrant import QdrantVectorStore
import re
from rank_bm25 import BM25Okapi



# Open the saved index (no loading, splitting or re-embedding)
def open_vectorstore(embeddings):
    return QdrantVectorStore.from_existing_collection(
        embedding=embeddings,
        path="vectorstore/halden_ridge",
        collection_name="halden_ridge"
    )

# Split text into lowercase words; keeps codes like "hr-99103-02" whole
def tokenize(text):
    return re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", text.lower())


# Build the BM25 keyword index from the same chunks as the vector store
def build_bm25(chunks):
    return BM25Okapi([tokenize(c.page_content) for c in chunks])


# Keyword search: rank chunks by BM25 score
def bm25_search(bm25, chunks, question, k):
    scores = bm25.get_scores(tokenize(question))
    ranked = sorted(range(len(chunks)), key=lambda i: scores[i], reverse=True)
    return [chunks[i] for i in ranked[:k]]


# Reciprocal Rank Fusion: combine ranked lists using ranks only
def rrf(result_lists, k=60):
    scores, docs = {}, {}
    for results in result_lists:
        for rank, doc in enumerate(results, start=1):
            key = doc.page_content
            scores[key] = scores.get(key, 0) + 1 / (k + rank)
            docs[key] = doc
    ranked = sorted(scores, key=scores.get, reverse=True)
    return [docs[key] for key in ranked]


# Hybrid: vector + BM25, fused with RRF
def hybrid_search(vectorstore, bm25, chunks, question, k=4, fetch_k=20):
    vector_results = vectorstore.similarity_search(question, k=fetch_k)
    keyword_results = bm25_search(bm25, chunks, question, fetch_k)
    return rrf([vector_results, keyword_results])[:k]  