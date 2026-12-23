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