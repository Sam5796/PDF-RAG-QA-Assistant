from langchain_huggingface import HuggingFaceEmbeddings
from src import ingestion

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

docs = ingestion.load_folder("data/halden_ridge")
docs = ingestion.add_metadata(docs, "data/halden_ridge/catalog.json")
chunks = ingestion.split_documents(docs)
chunks = ingestion.add_chunk_context(chunks)          # new
vectorstore = ingestion.save_vectorstore(chunks, embeddings)
ingestion.save_chunks(chunks)

print(len(docs), "documents,", len(chunks), "chunks saved")