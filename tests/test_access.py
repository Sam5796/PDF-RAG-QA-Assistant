from langchain_huggingface import HuggingFaceEmbeddings
from src import ingestion, retrieval
from src import config

# 1. Open the saved vector index (same embedding model it was built with)
# Old: model name typed in each file
# embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
# New: one shared setting

embeddings = HuggingFaceEmbeddings(model_name=config.EMBED_MODEL)
vectorstore = retrieval.open_vectorstore(embeddings)

# 2. Rebuild the chunks WITH metadata, so BM25 can check each chunk's access label
docs = ingestion.add_metadata(ingestion.load_folder("data/halden_ridge"), "data/halden_ridge/catalog.json")
# Old: chunks without document headers
# chunks = ingestion.split_documents(docs)
# New: same chunks as build_index.py, with the document ID + title on top
chunks = ingestion.add_chunk_context(ingestion.split_documents(docs))
bm25 = retrieval.build_bm25(chunks)

# 3. Ask the same question once per role, and show which documents come back
question = "We think some Oxavane tablets were stolen. What needs to be done?"
for role, allowed in retrieval.ROLE_ACCESS.items():
    results = retrieval.hybrid_search(vectorstore, bm25, chunks, question, k=4, allowed=allowed)
    print(role, "->", [d.metadata["doc_id"] for d in results])
    