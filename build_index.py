import os
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from src import ingestion, generation
from src import config

load_dotenv(os.path.expanduser("~/.env"), override=True)   # GROQ_API_KEY, for the context LLM

# Old: model name typed in each file
# embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
# New: one shared setting
embeddings = HuggingFaceEmbeddings(model_name=config.EMBED_MODEL)
llm = generation.load_llm()

docs = ingestion.load_folder("data/halden_ridge")
docs = ingestion.add_metadata(docs, "data/halden_ridge/catalog.json")
# ---------- Old: recursive 800/120 (97%, MRR 0.90, missed the 11°C question) ----------
# chunks = ingestion.split_documents(docs)
# ---------- New: search small children, read large parents (100%, MRR 0.89) ----------
parents, chunks = ingestion.split_parent_child(docs, 1600, 300)
# chunks = ingestion.add_llm_context(chunks, docs, llm)    # new: chunk-specific sentence
chunks = ingestion.add_chunk_context(chunks)             # document header on top
vectorstore = ingestion.save_vectorstore(chunks, embeddings)
ingestion.save_chunks(chunks)
ingestion.save_chunks(parents, "vectorstore/parents.json")

print(len(docs), "documents,", len(chunks), "chunks saved")