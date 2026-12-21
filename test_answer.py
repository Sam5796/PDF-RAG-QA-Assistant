from dotenv import load_dotenv
import os
from langchain_huggingface import HuggingFaceEmbeddings
from src import ingestion, retrieval, reranking, generation
from src import config

load_dotenv(os.path.expanduser("~/.env"), override=True)   # loads GROQ_API_KEY

# Old: model name typed in each file
# embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
# New: one shared setting

embeddings = HuggingFaceEmbeddings(model_name=config.EMBED_MODEL)
vectorstore = retrieval.open_vectorstore(embeddings)
docs = ingestion.add_metadata(ingestion.load_folder("data/halden_ridge"), "data/halden_ridge/catalog.json")
# Old: chunks without document headers
# chunks = ingestion.split_documents(docs)
# New: same chunks as build_index.py, with the document ID + title on top
chunks = ingestion.add_chunk_context(ingestion.split_documents(docs))
bm25 = retrieval.build_bm25(chunks)
reranker = reranking.load_reranker()
chain = generation.build_chain(generation.load_llm())
checker = generation.build_checker(generation.load_llm())

# question = "We think some Oxavane tablets were stolen. What needs to be done?"
# question = "A customer wants to return a product that expires in 4 months. How long do they have, how much credit, and can we restock it?"
question = "A refrigerated shipment arrived at 11°C. What level of excursion is this and how fast must we notify QA?"
for role, allowed in retrieval.ROLE_ACCESS.items():
    candidates = retrieval.hybrid_search(vectorstore, bm25, chunks, question, k=20, allowed=allowed)
    top = reranking.rerank(reranker, question, candidates, k=4)
    print(f"\n===== {role} =====")
    # ---------- Old: answer only ----------
    # print(generation.answer(chain, question, top))
    # ---------- New: answer + groundedness check ----------
    answer_text = generation.answer(chain, question, top)
    print(answer_text)
    print("\n--- Groundedness check ---")
    print(generation.check_groundedness(checker, answer_text, top))


