import json
from langchain_huggingface import HuggingFaceEmbeddings
from src import retrieval
from src import ingestion
from src import reranking

K = 4

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vectorstore = retrieval.open_vectorstore(embeddings)

# BM25 needs the chunk text itself, so rebuild the same 24 chunks (fast, no embedding)
chunks = ingestion.split_documents(ingestion.load_folder("data/halden_ridge"))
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
# Version 4 (hybrid top 20 -> cross-encoder rerank):
    candidates = retrieval.hybrid_search(vectorstore, bm25, chunks, q["question"], k=20, fetch_k=24)
    results = reranking.rerank(reranker, q["question"], candidates, k=20)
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