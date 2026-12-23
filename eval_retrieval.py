import json
from langchain_huggingface import HuggingFaceEmbeddings
from src import retrieval
from src import ingestion
from src import reranking
from src import config

K = 4

# Old: model name typed in each file
# embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
# New: one shared setting

embeddings = HuggingFaceEmbeddings(model_name=config.EMBED_MODEL)
vectorstore = retrieval.open_vectorstore(embeddings)

# BM25 needs the chunk text itself
# ---------- Version 1: re-split without metadata or headers ----------
# chunks = ingestion.split_documents(ingestion.load_folder("data/halden_ridge"))
# ---------- Version 2: re-split with metadata + headers ----------
# docs = ingestion.add_metadata(ingestion.load_folder("data/halden_ridge"), "data/halden_ridge/catalog.json")
# chunks = ingestion.add_chunk_context(ingestion.split_documents(docs))
# ---------- Version 3: load the exact chunks build_index.py saved ----------
chunks = ingestion.load_chunks()
parents = ingestion.load_chunks("vectorstore/parents.json")
bm25 = retrieval.build_bm25(chunks)

reranker = reranking.load_reranker()


with open("eval/questions.json", encoding="utf-8") as f:
    questions = json.load(f)

# ---------- Version 1: Hit Rate only (baseline 60%, commit 9e31df6) ----------
# hits = 0
# for q in questions:
#     results = vectorstore.similarity_search(q["question"], k=K)
#     found = any(q["evidence"] in doc.page_content for doc in results)
#     if found:
#         hits += 1
#     print("HIT " if found else "MISS", "|", q["question"])
#
# print(f"Hit Rate@{K}: {hits}/{len(questions)} = {hits / len(questions):.0%}")


# ---------- Version 2: Hit Rate + MRR (ranks every chunk) ----------
hits = 0
rr_total = 0

for q in questions:
# Version 2 (vector only, Hit@4 85%, MRR 0.66):
    # results = vectorstore.similarity_search(q["question"], k=24)

# Version 3 (hybrid, Hit@4 95%, MRR 0.76):
    # results = retrieval.hybrid_search(vectorstore, bm25, chunks, q["question"], k=24, fetch_k=24)

# Version 4 (hybrid top 20 -> cross-encoder rerank, relevance only):
    # results = reranking.rerank(reranker, q["question"], candidates, k=20)

# Version 5 (rerank + authority bonus for SOPs):
    candidates = retrieval.hybrid_search(vectorstore, bm25, chunks, q["question"], k=20, fetch_k=24)
    results = reranking.rerank(reranker, q["question"], candidates, k=20, boosts=config.SOURCE_BOOSTS)
    results = ingestion.to_parents(results, parents)    # swap each child for its parent
    rank = None
    for rank_no, doc in enumerate(results, start=1):
        if q["evidence"] in doc.page_content:
            rank = rank_no 
            break
    if rank is not None and rank <= K:
        hits += 1
    if rank is not None:
        rr_total += 1 / rank
    print(f"rank {rank} |", q["question"])

n = len(questions)
print(f"Hit Rate@{K}: {hits}/{n} = {hits / n:.0%}")
print(f"MRR: {rr_total / n:.2f}")