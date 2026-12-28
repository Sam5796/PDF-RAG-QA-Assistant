from sentence_transformers import CrossEncoder

# Load the cross-encoder model (downloads about 90 MB the first time)
def load_reranker():
    return CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

# ---------- Old rerank (relevance only) ----------
# def rerank(reranker, question, docs, k=4):
#     pairs = [(question, d.page_content) for d in docs]
#     scores = reranker.predict(pairs)
#     ranked = sorted(zip(docs, scores), key=lambda x: x[1], reverse=True)
#     return [d for d, s in ranked[:k]]

# Rerank by relevance, plus an optional authority bonus by doc_type
def rerank(reranker, question, docs, k=4, boosts=None):
    pairs = [(question, d.page_content) for d in docs]
    scores = reranker.predict(pairs)
    if boosts:
        scores = [s + boosts.get(d.metadata.get("doc_type"), 0) for s, d in zip(scores, docs)]
    ranked = sorted(zip(docs, scores), key=lambda x: x[1], reverse=True)
        # Keep the score with each result, so we can use it later
    results = []
    for doc, score in ranked[:k]:
        doc.metadata["score"] = float(score)
        results.append(doc)
    return results