import json
from langchain_huggingface import HuggingFaceEmbeddings
from src import config, ingestion, retrieval, reranking

K = 4
embeddings = HuggingFaceEmbeddings(model_name=config.EMBED_MODEL)
reranker = reranking.load_reranker()
docs = ingestion.add_metadata(ingestion.load_folder("data/halden_ridge"), "data/halden_ridge/catalog.json")
with open("eval/questions.json", encoding="utf-8") as f:
    questions = json.load(f)


# # Run all questions against one set of chunks
# def evaluate(name, chunks):
#     chunks = ingestion.add_chunk_context(chunks)
#     vectorstore = ingestion.build_vectorstore(chunks, embeddings)   # in memory, saved index untouched
#     bm25 = retrieval.build_bm25(chunks)
#     ranks, context_chars = [], 0
#     for q in questions:
#         candidates = retrieval.hybrid_search(vectorstore, bm25, chunks, q["question"], k=20, fetch_k=24)
#         results = reranking.rerank(reranker, q["question"], candidates, k=20, boosts=config.SOURCE_BOOSTS)
#         ranks.append(next((n for n, d in enumerate(results, 1) if q["evidence"] in d.page_content), None))
#         context_chars += sum(len(d.page_content) for d in results[:K])
#     n = len(questions)
#     hit = sum(r is not None and r <= K for r in ranks) / n
#     mrr = sum(1 / r for r in ranks if r) / n
#     print(f"{name:<12} chunks {len(chunks):>3} | Hit@4 {hit:.0%} | MRR {mrr:.2f} | "
#           f"11°C rank {ranks[0]} | text sent to LLM {context_chars // n} chars")


# Run all questions against one set of chunks (v2: can swap children for parents)
def evaluate(name, chunks, parents=None):
    chunks = ingestion.add_chunk_context(chunks)
    vectorstore = ingestion.build_vectorstore(chunks, embeddings)   # in memory, saved index untouched
    bm25 = retrieval.build_bm25(chunks)
    ranks, context_chars = [], 0
    for q in questions:
        candidates = retrieval.hybrid_search(vectorstore, bm25, chunks, q["question"], k=20, fetch_k=24)
        results = reranking.rerank(reranker, q["question"], candidates, k=20, boosts=config.SOURCE_BOOSTS)
        if parents:                                                 # new
            results = ingestion.to_parents(results, parents)        # new
        ranks.append(next((n for n, d in enumerate(results, 1) if q["evidence"] in d.page_content), None))
        context_chars += sum(len(d.page_content) for d in results[:K])
    n = len(questions)
    hit = sum(r is not None and r <= K for r in ranks) / n
    mrr = sum(1 / r for r in ranks if r) / n
    print(f"{name:<12} chunks {len(chunks):>3} | Hit@4 {hit:.0%} | MRR {mrr:.2f} | "
          f"11°C rank {ranks[0]} | text sent to LLM {context_chars // n} chars")

# ---------- Step 1: size test (800/120 best: 97%, 0.90) ----------
# for size, overlap in [(300, 45), (500, 75), (800, 120), (1200, 180), (1600, 240)]:
#     evaluate(f"{size}/{overlap}", ingestion.split_documents(docs, size, overlap))

# ---------- Step 2: semantic chunking vs the 800/120 baseline ----------
# evaluate("800/120", ingestion.split_documents(docs))
# for cut_share in [10, 20, 30]:
#     evaluate(f"semantic {cut_share}", ingestion.split_semantic(docs, embeddings, cut_share))

# ---------- Step 2: semantic chunking (rejected: best 88%, 0.76) ----------
# for cut_share in [10, 20, 30]:
#     evaluate(f"semantic {cut_share}", ingestion.split_semantic(docs, embeddings, cut_share))

# ---------- Step 3: parent-child vs the 800/120 baseline ----------
for parent_size in [800, 1200, 1600]:
    parents, children = ingestion.split_parent_child(docs, parent_size, 300)
    evaluate(f"parent {parent_size}", children, parents)


