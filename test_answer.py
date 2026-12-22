import os
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from src import config, ingestion, retrieval, reranking, generation

load_dotenv(os.path.expanduser("~/.env"), override=True)   # GROQ_API_KEY

# Same pipeline as eval_retrieval.py: saved index + saved chunks + shared settings
embeddings = HuggingFaceEmbeddings(model_name=config.EMBED_MODEL)
vectorstore = retrieval.open_vectorstore(embeddings)
chunks = ingestion.load_chunks()
bm25 = retrieval.build_bm25(chunks)
reranker = reranking.load_reranker()
llm = generation.load_llm()
chain = generation.build_chain(llm)
checker = generation.build_checker(llm)

questions = [
    "A refrigerated shipment arrived at 11°C. What level of excursion is this and how fast must we notify QA?",
    "What did we change after the repeated warm insulin deliveries in Columbus?",
]
role, allowed = "warehouse", retrieval.ROLE_ACCESS["warehouse"]

for question in questions:
    candidates = retrieval.hybrid_search(vectorstore, bm25, chunks, question, k=20, allowed=allowed)
    top = reranking.rerank(reranker, question, candidates, k=4, boosts=config.SOURCE_BOOSTS)
    answer_text = generation.answer(chain, question, top)
    print(f"\n===== {question} =====")
    print("Sources:", [d.metadata.get("ticket_id", d.metadata["doc_id"]) for d in top])
    print(answer_text)
    print("\n--- Groundedness check ---")
    print(generation.check_groundedness(checker, answer_text, top))