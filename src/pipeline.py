from langchain_huggingface import HuggingFaceEmbeddings
from src import config, ingestion, retrieval, reranking


# The complete search: one place, used by the eval, the tests and the app
class SearchPipeline:
    def __init__(self):
        embeddings = HuggingFaceEmbeddings(model_name=config.EMBED_MODEL)
        self.vectorstore = retrieval.open_vectorstore(embeddings)
        self.children = ingestion.load_chunks()
        self.parents = ingestion.load_chunks("vectorstore/parents.json")
        self.bm25 = retrieval.build_bm25(self.children)
        self.reranker = reranking.load_reranker()

    def search(self, question, allowed=None, k=4):
        candidates = retrieval.hybrid_search(self.vectorstore, self.bm25, self.children,
                                             question, k=20, fetch_k=24, allowed=allowed)
        ranked = reranking.rerank(self.reranker, question, candidates, k=20, boosts=config.SOURCE_BOOSTS)
        return ingestion.to_parents(ranked, self.parents)[:k]

        # Search with several versions of a question; each chunk keeps its best score
    def search_multi(self, questions, allowed=None, k=4):
        best_score = {}
        best_doc = {}
        for question in questions:
            candidates = retrieval.hybrid_search(self.vectorstore, self.bm25, self.children,
                                                 question, k=20, fetch_k=24, allowed=allowed)
            scores = self.reranker.predict([(question, d.page_content) for d in candidates])
            for doc, score in zip(candidates, scores):
                score = score + config.SOURCE_BOOSTS.get(doc.metadata.get("doc_type"), 0)
                key = doc.page_content
                if key not in best_score or score > best_score[key]:
                    best_score[key] = score
                    best_doc[key] = doc

        ranked = sorted(best_score, key=best_score.get, reverse=True)
        children = [best_doc[key] for key in ranked]
        return ingestion.to_parents(children, self.parents)[:k]