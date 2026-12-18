from sentence_transformers import CrossEncoder

# Load the cross-encoder model (downloads about 90 MB the first time)
def load_reranker():
    return CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

# Rescore candidates by reading the question and each chunk together
def rerank(reranker, question, docs, k=4):
    pairs = [(question, d.page_content) for d in docs]
    scores = reranker.predict(pairs)
    ranked = sorted(zip(docs, scores), key=lambda x: x[1], reverse=True)
    return [d for d, s in ranked[:k]]


