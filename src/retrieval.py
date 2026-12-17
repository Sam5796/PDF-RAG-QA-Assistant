from langchain_qdrant import QdrantVectorStore


# Open the saved index (no loading, splitting or re-embedding)
def open_vectorstore(embeddings):
    return QdrantVectorStore.from_existing_collection(
        embedding=embeddings,
        path="vectorstore/halden_ridge",
        collection_name="halden_ridge"
    )